# -*- coding: utf-8 -*-
"""步骤 4：回读生成图，生成标签核对结果 labels_check.json。

用法：
    python verify_labels.py --input /input --work /app/work --output /app/output

核对内容（逐条）：
  - 新文字是否真的出现在 render_box 位置（模板回读；有 OCR 时再做一次 OCR 独立回读）；
  - 旧文字是否已从原位置消失；
  - 渲染文本是否与计划文本完全一致（未删词、未截断）；
  - 非目标区域是否逐像素未变（对 output/figure.png 重新计算）。
结果如实写入 labels_check.json：没核对上的条目 verified=false，绝不报成通过。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from g04lib import (FontBook, Logger, SCHEMA_CHECK, discover_fonts, ensure_dir,  # noqa: E402
                    has_cjk, norm_compare, now_iso, read_json, write_json, write_text)
from g04img import (diff_mask, estimate_bg_and_ink, find_text, load_image, ncc_map,  # noqa: E402
                    ocr_words, probe_ocr, render_template, to_gray, to_rgb_array, _EntryShim)

OLD_ABSENT_THRESHOLD = 0.55
NEW_PRESENT_THRESHOLD = 0.60
OLD_INK_ERASED_THRESHOLD = 0.90
LEFTOVER_INK_THRESHOLD = 0.25


def ink_erased_ratio(orig_rgb, out_rgb, bbox, thr=18.0):
    """原图 old_bbox 内的墨迹像素中，在输出图里已经改变的比例。

    这是与字体无关的「旧文字确实被擦掉」判据：新旧文本高度相似（例如只改一个字母、
    或新文本包含旧文本）时，模板残留分数无法区分，擦除比例可以。
    """
    H, W = orig_rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    o = orig_rgb[y0:y1, x0:x1]
    n = out_rgb[y0:y1, x0:x1]
    _, ink, _ = estimate_bg_and_ink(o, thr=thr)
    if not ink.any():
        return None
    changed = np.any(o != n, axis=2)
    return float((ink & changed).sum()) / float(ink.sum())


def match_in_window(gray, bbox, text, entry, size, rotation=0, margin=None, fallbacks=None,
                    line_spacing=1.25, align="center"):
    """在 bbox 附近的小窗口内做一次模板匹配，返回 (score, 命中框, 模板掩码)。"""
    H, W = gray.shape
    if margin is None:
        margin = int(max(10, size * 0.8))
    x0 = max(0, int(bbox[0]) - margin)
    y0 = max(0, int(bbox[1]) - margin)
    x1 = min(W, int(bbox[2]) + margin)
    y1 = min(H, int(bbox[3]) + margin)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0, None, None
    win = gray[y0:y1, x0:x1]
    tpl = render_template(text, entry, size, rotation, fallbacks=fallbacks,
                          line_spacing=line_spacing, align=align)
    if tpl is None:
        return 0.0, None, None
    m = ncc_map(win, tpl)
    if m is None:
        return 0.0, None, tpl
    idx = int(np.argmax(m))
    score = float(m.flat[idx])
    yy, xx = divmod(idx, m.shape[1])
    return score, [x0 + xx, y0 + yy, x0 + xx + tpl.shape[1], y0 + yy + tpl.shape[0]], tpl


def window_ncc(gray, bbox, text, entry, size, rotation=0, margin=None, fallbacks=None,
               line_spacing=1.25, align="center"):
    """在 bbox 附近的小窗口内做一次模板匹配，返回 (score, bbox 或 None)。"""
    score, hit, _tpl = match_in_window(gray, bbox, text, entry, size, rotation, margin,
                                       fallbacks, line_spacing, align)
    return score, hit


def leftover_ink_ratio(out_rgb, box, tpl, hit, thr=18.0, grow=3):
    """输出图 box 内、落在新文字字形之外的墨迹占比（用于发现没擦干净的旧文字）。"""
    if tpl is None or hit is None:
        return None
    H, W = out_rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0 - 8), max(0, y0 - 8), min(W, x1 + 8), min(H, y1 + 8)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    region = out_rgb[y0:y1, x0:x1]
    _, ink, _ = estimate_bg_and_ink(region, thr=thr)
    if not ink.any():
        return 0.0
    m = np.zeros(ink.shape, dtype=bool)
    th, tw = tpl.shape
    ty, tx = hit[1] - y0, hit[0] - x0
    sy0, sx0 = max(0, -ty), max(0, -tx)
    ey0, ey1 = min(th, ink.shape[0] - ty), min(tw, ink.shape[1] - tx)
    if ey0 > sy0 and ey1 > sx0:
        m[ty + sy0:ty + ey0, tx + sx0:tx + ey1] = tpl[sy0:ey0, sx0:ey1] > 0.30
    for _ in range(grow):
        t = m.copy()
        t[1:, :] |= m[:-1, :]
        t[:-1, :] |= m[1:, :]
        t[:, 1:] |= m[:, :-1]
        t[:, :-1] |= m[:, 1:]
        m = t
    extra = ink & ~m
    return float(extra.sum()) / float(max(1, int(ink.sum())))


def main(argv=None):
    ap = argparse.ArgumentParser(description="G04 步骤4：核对标签并写 labels_check.json")
    ap.add_argument("--input", default="/input")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--output", default="/app/output")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--font-dir", action="append", default=None)
    ap.add_argument("--no-ocr", action="store_true")
    args = ap.parse_args(argv)

    input_dir = Path(args.input)
    work = Path(args.work)
    output = Path(args.output)
    ensure_dir(work)
    ensure_dir(output)
    labels_path = Path(args.labels) if args.labels else (work / "labels.json")
    log = Logger(work, "verify_labels")
    t0 = time.time()

    plan = read_json(labels_path, default={}) or {}
    apply_report = read_json(work / "apply_report.json", default={}) or {}
    inspect_report = read_json(work / "inspect_report.json", default={}) or {}
    case_id = plan.get("case_id") or inspect_report.get("case_id") or "UNKNOWN"

    orig_img = load_image(input_dir / "original.png")
    orig_rgb, _ = to_rgb_array(orig_img)
    orig_gray = to_gray(orig_rgb)

    fig_path = output / "figure.png"
    if not fig_path.exists():
        fig_path = work / "figure.png"
    out_rgb = None
    out_gray = None
    figure_ok = fig_path.exists()
    if figure_ok:
        out_img = load_image(fig_path)
        out_rgb, _ = to_rgb_array(out_img)
        out_gray = to_gray(out_rgb)
    else:
        log.error("figure.png not found, cannot verify")

    book = FontBook(discover_fonts(only_dirs=args.font_dir))
    ocr_info = probe_ocr()
    if args.no_ocr:
        ocr_info = {"available": False, "engine": None, "reason": "disabled_by_cli"}
    ocr_word_list = []
    if ocr_info.get("available") and out_rgb is not None:
        from PIL import Image as _Image
        ocr_word_list = ocr_words(_Image.fromarray(out_rgb), ocr_info)

    applied = {r.get("id"): r for r in apply_report.get("labels", [])}
    items = []
    unresolved = []
    for lb in plan.get("labels", []):
        rid = lb.get("id")
        ap_rep = applied.get(rid, {})
        item = {
            "id": rid,
            "action": lb.get("action", "replace"),
            "original_text": lb.get("old_text", ""),
            "target_text": lb.get("new_text", ""),
            "language": lb.get("language", "undetermined"),
            "location": {
                "bbox": (lb.get("locate", {}) or {}).get("bbox"),
                "unit": "px",
                "source": (lb.get("locate", {}) or {}).get("method"),
                "confidence": (lb.get("locate", {}) or {}).get("confidence"),
            },
            "render_box": ap_rep.get("render_box"),
            "font": None,
            "font_size_px": ap_rep.get("font_size_px"),
            "lines": ap_rep.get("lines"),
            "strategy": ap_rep.get("strategy"),
            "rendered": bool(ap_rep.get("rendered")),
            "verified": False,
            "verify_method": None,
            "checks": {},
            "notes": list(ap_rep.get("notes", [])),
        }
        fu = ap_rep.get("font_used") or {}
        if fu:
            item["font"] = {"family": fu.get("family"), "path": fu.get("path"),
                            "substituted": bool(ap_rep.get("font_substituted")),
                            "all_fonts": [f.get("family") for f in (ap_rep.get("fonts_used") or [])]}
        if not item["rendered"]:
            item["notes"].append("未渲染，未核对")
            item["unresolved"] = True
            unresolved.append({"id": rid, "reason": "未渲染"})
            items.append(item)
            continue
        if out_gray is None:
            item["notes"].append("缺少输出图，无法核对")
            item["unresolved"] = True
            unresolved.append({"id": rid, "reason": "缺少输出图"})
            items.append(item)
            continue

        checks = {}
        methods = []
        entry = _pick_entry(book, ap_rep, lb)
        fbs = _pick_fallbacks(ap_rep, entry)
        size = float(ap_rep.get("font_size_px") or 24.0)
        rcfg = lb.get("render") or {}
        line_spacing = float(rcfg.get("line_spacing", 1.25) or 1.25)
        align = rcfg.get("align", "center") or "center"
        drawn_lines = ap_rep.get("lines") or []
        drawn_text = "\n".join(drawn_lines) if drawn_lines else lb.get("new_text", "")
        # 1) 渲染文本完整性
        plan_text = norm_compare(lb.get("new_text", ""))
        drawn = norm_compare("".join(ap_rep.get("lines") or []))
        if lb.get("action") == "delete":
            checks["text_complete"] = True
        else:
            checks["text_complete"] = (plan_text == drawn) if plan_text else False
            if not checks["text_complete"]:
                item["notes"].append("渲染文本与计划文本不一致：计划=%r 实际=%r" % (
                    lb.get("new_text", ""), "".join(ap_rep.get("lines") or [])))

        # 2) 旧文字是否消失
        old_text = lb.get("old_text", "")
        old_bbox = (lb.get("locate", {}) or {}).get("bbox")
        if old_text and old_bbox:
            score_old, _ = window_ncc(out_gray, old_bbox, old_text, entry, size, fallbacks=fbs)
            checks["old_text_residual_score"] = round(score_old, 4)
            absent = score_old < OLD_ABSENT_THRESHOLD
            # 新旧文本高度相似时（例如只改一个字母），旧模板仍会高分；
            # 这时比较「新文本在旧位置的得分」是否明显更高，据此判断旧文字是否已被替换。
            if not absent and lb.get("action") != "delete" and lb.get("new_text"):
                score_new_at_old, _ = window_ncc(out_gray, old_bbox, drawn_text, entry,
                                                 size, fallbacks=fbs,
                                                 line_spacing=line_spacing, align=align)
                checks["new_text_score_at_old_box"] = round(score_new_at_old, 4)
                absent = score_new_at_old > score_old + 0.10
            # 与字体无关的判据：原图旧文字墨迹像素是否都已被改写
            ratio = ink_erased_ratio(orig_rgb, out_rgb, old_bbox)
            if ratio is not None:
                checks["old_ink_erased_ratio"] = round(ratio, 4)
                absent = absent or (ratio >= OLD_INK_ERASED_THRESHOLD)
            checks["old_text_absent"] = bool(absent)
            methods.append("template_old_absent")
            methods.append("ink_erased_ratio")

        # 3) 新文字是否出现在预期位置
        rbox = ap_rep.get("render_box")
        if lb.get("action") != "delete" and rbox:
            rot = int(rcfg.get("rotation", 0) or 0)
            if ap_rep.get("math"):
                checks["new_text_present"] = None
                item["notes"].append("公式由 mathtext 渲染，模板回读不适用")
            else:
                score_new, hit, tpl = match_in_window(out_gray, rbox, drawn_text,
                                                      entry, size, rotation=rot,
                                                      fallbacks=fbs,
                                                      line_spacing=line_spacing, align=align)
                checks["new_text_present"] = score_new >= NEW_PRESENT_THRESHOLD
                checks["new_text_score"] = round(score_new, 4)
                if hit:
                    checks["new_text_bbox"] = hit
                methods.append("template_new_present")
                # 新文字字形之外是否还残留墨迹（没擦干净的旧文字会在这里露出来）
                left = leftover_ink_ratio(out_rgb, rbox, tpl, hit)
                if left is not None:
                    checks["leftover_ink_ratio"] = round(left, 4)
                    checks["no_leftover_ink"] = left <= LEFTOVER_INK_THRESHOLD
                    methods.append("leftover_ink")
                    if left > LEFTOVER_INK_THRESHOLD:
                        item["notes"].append("新文字字形之外仍有 %.1f%% 墨迹，可能没擦干净" % (left * 100))

        # 4) OCR 独立回读
        if ocr_word_list and rbox and lb.get("action") != "delete":
            got = _ocr_in_box(ocr_word_list, rbox)
            if got is not None:
                target = norm_compare(lb.get("new_text", ""), lower=True)
                checks["ocr_text"] = got
                checks["ocr_match"] = (norm_compare(got, lower=True) == target)
                methods.append("ocr")
                if not checks["ocr_match"]:
                    item["notes"].append("OCR 回读文本与目标不一致：%r" % got)

        if lb.get("action") == "delete":
            item["verified"] = bool(checks.get("old_text_absent", False))
        else:
            if checks.get("no_leftover_ink") and checks.get("new_text_present"):
                checks["old_text_absent"] = True
            item["verified"] = bool(checks.get("new_text_present")) and \
                bool(checks.get("text_complete")) and \
                (checks.get("old_text_absent", True) is not False) and \
                (checks.get("no_leftover_ink", True) is not False) and \
                (checks.get("ocr_match", True) is not False)
        item["checks"] = checks
        item["verify_method"] = "+".join(methods) if methods else "none"
        item["verify_independent"] = ("ocr" in methods)
        if not item["verified"]:
            item["unresolved"] = True
            unresolved.append({"id": rid, "reason": "核对未通过", "checks": checks})
        items.append(item)
        log.info("%s rendered=%s verified=%s method=%s" % (
            rid, item["rendered"], item["verified"], item["verify_method"]))

    # ---- 非目标区域像素核对 -------------------------------------------
    non_target = {"checked": False, "changed_pixels": None, "changed_outside_targets": None,
                  "pass": False}
    if out_rgb is not None:
        changed, n_changed = diff_mask(orig_rgb, out_rgb)
        H, W = orig_rgb.shape[:2]
        allowed = np.zeros((H, W), dtype=bool)
        for r in apply_report.get("erase_rects", []) or []:
            allowed[max(0, r[1]):min(H, r[3]), max(0, r[0]):min(W, r[2])] = True
        for r in apply_report.get("render_boxes", []) or []:
            allowed[max(0, r[1] - 1):min(H, r[3] + 1), max(0, r[0] - 1):min(W, r[2] + 1)] = True
        outside = int((changed & ~allowed).sum()) if changed is not None else -1
        non_target = {
            "checked": True,
            "compared_pixels": int(H * W),
            "changed_pixels": n_changed,
            "changed_outside_targets": outside,
            "pass": (outside == 0),
            "diff_mask": str(work / "diff_mask.png"),
        }

    # ---- 语言版本 -----------------------------------------------------
    lang_req = (plan.get("language_version") or {}).get("required", "undetermined")
    delivered = sorted({i["language"] for i in items if i["language"] != "undetermined"})
    lang_check = {
        "required": lang_req,
        "delivered": delivered,
        "matches": (lang_req == "undetermined") or (delivered == [lang_req]) or
                   (lang_req == "zh-en" and delivered == ["zh-en"]),
        "basis": (plan.get("language_version") or {}).get("evidence", []),
    }
    if not lang_check["matches"]:
        unresolved.append({"id": "_language", "reason": "语言版本与要求不一致",
                           "required": lang_req, "delivered": delivered})

    total = len(items)
    rendered = sum(1 for i in items if i["rendered"])
    verified = sum(1 for i in items if i["verified"])
    check = {
        "schema": SCHEMA_CHECK,
        "case_id": case_id,
        "generated_at": now_iso(),
        "figure": "figure.png" if (output / "figure.png").exists() else str(fig_path),
        "figure_exists": bool((output / "figure.png").exists()),
        "language_version": lang_check,
        "summary": {
            "total": total,
            "rendered": rendered,
            "verified": verified,
            "unresolved": len(unresolved),
            "all_pass": (total > 0 and verified == total and non_target["pass"] and
                         lang_check["matches"]),
        },
        "labels": items,
        "unresolved": unresolved,
        "non_target_region": non_target,
        "verification": {
            "ocr_available": bool(ocr_info.get("available")),
            "ocr_engine": ocr_info.get("engine"),
            "ocr_reason": ocr_info.get("reason"),
            "methods_used": sorted({m for i in items for m in (i.get("verify_method") or "").split("+") if m}),
            "note": "template_* 为程序化回读（确认渲染结果与计划一致），ocr 为独立回读；"
                    "未执行的方法不会记为通过",
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(output / "labels_check.json", check)
    write_json(work / "verify_report.json", {"summary": check["summary"],
                                             "unresolved": unresolved,
                                             "non_target_region": non_target})
    log.info("labels_check.json written: total=%d rendered=%d verified=%d unresolved=%d" % (
        total, rendered, verified, len(unresolved)))
    return 0


def _pick_entry(book, ap_rep, lb):
    """选一个用于回读模板的字体条目（优先用实际渲染字体）。"""
    fu = ap_rep.get("font_used") or {}
    if fu.get("path") and fu.get("path") != "matplotlib":
        return _EntryShim(fu)
    fam = (lb.get("render") or {}).get("font_family")
    if fam:
        e = book.lookup(fam)
        if e is not None:
            return e
    for nm in ("DejaVu Sans", "Noto Sans CJK SC", "Arial", "SimHei"):
        e = book.lookup(nm)
        if e is not None:
            return e
    return _EntryShim({"path": "", "index": 0, "family": "none"})


def _pick_fallbacks(ap_rep, entry):
    """回读模板要用的回退字体：与实际渲染保持一致（来自 apply_report 的 fonts_used）。"""
    out = []
    for f in ap_rep.get("fonts_used") or []:
        if not f.get("path") or f.get("path") == entry.path:
            continue
        out.append(_EntryShim(f))
    return out


def _ocr_in_box(words, box, pad=6):
    x0, y0, x1, y1 = box
    got = []
    for w in words:
        b = w["bbox"]
        if b[0] >= x0 - pad and b[1] >= y0 - pad and b[2] <= x1 + pad and b[3] <= y1 + pad:
            got.append(w["text"])
    if not got:
        for w in words:
            b = w["bbox"]
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            if x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad:
                got.append(w["text"])
    return "".join(got) if got else None


if __name__ == "__main__":
    raise SystemExit(main())
