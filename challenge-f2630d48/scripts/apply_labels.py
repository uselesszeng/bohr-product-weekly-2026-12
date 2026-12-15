# -*- coding: utf-8 -*-
"""步骤 3：按 labels.json 擦除旧文字、渲染新文字、合成输出图，并做「非目标区域像素不变」自检。

用法：
    python apply_labels.py --input /input --work /app/work --output /app/output \
        --labels /app/work/labels.json

产物：
    <work>/figure.png            合成结果（自检通过后才复制到 output）
    <work>/apply_report.json     每个标签实际使用的字体、字号、行数、框、策略与擦除情况
    <work>/diff_mask.png         变化像素蒙版（白=变化）
    <output>/figure.png          最终图片

排版降级顺序（与 references/typography_rules.md 一致）：
    字号降一级（1.00 → 0.92 → 0.85，单行）→ 允许换行（2 行、3 行）→ 扩大文本框
    → 仍放不下则标记 unresolved（不删词、不截断、不擦除原文字）。
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from g04lib import (FontBook, Logger, bbox_iou, clamp_bbox, composite_rgba,  # noqa: E402
                    discover_fonts, ensure_dir, has_cjk, layout_text, norm_compare,
                    now_iso, open_font, read_json, read_text, render_text_mask,
                    rotate_layer, write_json)
from g04img import (diff_mask, dominant_ink_color, erase_region, estimate_bg_and_ink,  # noqa: E402
                    load_image, save_png, to_rgb_array)

# (字号比例, 最大行数, 文本框宽度放大倍数, 阶段名)
LADDER = [
    (1.00, 1, 1.10, "size_1.00_1line"),
    (0.92, 1, 1.10, "size_0.92_1line"),
    (0.85, 1, 1.10, "size_0.85_1line"),
    (1.00, 2, 1.10, "wrap_2lines"),
    (0.92, 2, 1.10, "wrap_2lines_0.92"),
    (0.85, 2, 1.10, "wrap_2lines_0.85"),
    (1.00, 3, 1.10, "wrap_3lines"),
    (0.85, 3, 1.10, "wrap_3lines_0.85"),
    (1.00, 1, 1.80, "expand_box_1line"),
    (0.92, 1, 1.80, "expand_box_1line_0.92"),
    (1.00, 2, 1.80, "expand_box_2lines"),
    (0.85, 3, 1.80, "expand_box_3lines_0.85"),
]

SUP_SUB_PLAIN = re.compile(r"([\^_])\{([^{}]*)\}")


def plain_markup_to_unicode(text):
    """把 ^{2} / _{2} 这类标记转成 Unicode 上下标字符（仅当对应字符存在时）。"""
    from g04lib import SUP_MAP
    inv = {}
    for k, v in SUP_MAP.items():
        inv.setdefault(v, k)

    def repl(m):
        kind, body = m.group(1), m.group(2)
        out = ""
        for ch in body:
            cand = inv.get(ch)
            if cand is None:
                return m.group(0)
            out += cand
        if kind == "^":
            return "".join(c for c in out if c in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
        return "".join(c for c in out if c in "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")

    return SUP_SUB_PLAIN.sub(repl, text)


def needs_math(text):
    return ("$" in text) or bool(re.search(r"\\[a-zA-Z]+", text)) or \
        bool(re.search(r"[\^_]\{", text))


def render_math_layer(text, size_px, color, dpi=200):
    """用 matplotlib mathtext 渲染公式，返回 RGBA 数组或 None。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import io
        from matplotlib import pyplot as plt
        fig = plt.figure(figsize=(0.05, 0.05), dpi=dpi)
        fig.patch.set_alpha(0.0)
        fontsize_pt = size_px * 72.0 / dpi
        col = tuple(c / 255.0 for c in color)
        fig.text(0.0, 0.0, text, fontsize=fontsize_pt, color=col)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, transparent=True,
                    bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        buf.seek(0)
        arr = np.asarray(Image.open(buf).convert("RGBA")).copy()
        return arr
    except Exception:
        return None


def size_from_ink_height(book, families, ink_h, bold=False, italic=False):
    """按旧文字墨迹高度反推字号。"""
    if not ink_h or ink_h <= 0:
        return None
    res = book.resolve(families, "国Hg", bold=bold, italic=italic)
    if res["primary"] is None:
        return None
    f = open_font(res["primary"], 100)
    mask, _ = render_text_mask("国Hg", f)
    if mask is None:
        return None
    ratio = mask.shape[0] / 100.0
    if ratio <= 0:
        return None
    return float(ink_h) / ratio


def protected_ink_ratio(base_rgb, box, ignore_rects, thr=18.0):
    """box 内、且不在 ignore_rects 内的「非背景」像素占比。"""
    H, W = base_rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 1.0, 0
    region = base_rgb[y0:y1, x0:x1]
    _, ink, _ = estimate_bg_and_ink(region, thr=thr)
    for r in ignore_rects:
        rx0, ry0, rx1, ry1 = r
        ix0, iy0 = max(x0, rx0), max(y0, ry0)
        ix1, iy1 = min(x1, rx1), min(y1, ry1)
        if ix1 > ix0 and iy1 > iy0:
            ink[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = False
    n = int(ink.sum())
    area = max(1, (x1 - x0) * (y1 - y0))
    return n / float(area), n


def place_layer(layer_ink, box, anchor, img_w, img_h):
    """把图层墨迹框放到 box 内，返回图层左上角坐标。"""
    bw, bh = box[2] - box[0], box[3] - box[1]
    lw, lh = layer_ink[2] - layer_ink[0], layer_ink[3] - layer_ink[1]
    ax = anchor if anchor in ("left", "right", "center") else "center"
    ay = "center"
    if ax == "left":
        x = box[0] - layer_ink[0]
    elif ax == "right":
        x = box[2] - lw - layer_ink[0]
    else:
        x = box[0] + (bw - lw) / 2.0 - layer_ink[0]
    y = box[1] + (bh - lh) / 2.0 - layer_ink[1]
    x = int(round(x))
    y = int(round(y))
    # 限制在图像内
    x = max(-layer_ink[0], min(img_w - (layer_ink[2]), x))
    y = max(-layer_ink[1], min(img_h - (layer_ink[3]), y))
    return x, y


def _dedupe(seq):
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _provenance(new_text, task_text, terms_pairs):
    """复核替换文本来源：每一行都应能在 task.md 或 terms.json 中找到原文。"""
    if not new_text:
        return {"verified": True, "source": "empty", "unverified_lines": []}
    task_n = norm_compare(task_text)
    term_n = [norm_compare(p.get("zh", "")) for p in terms_pairs] + \
             [norm_compare(p.get("en", "")) for p in terms_pairs]
    bad = []
    src = None
    for line in str(new_text).split("\n"):
        ln = norm_compare(line)
        if not ln:
            continue
        if ln in task_n:
            src = src or "task.md"
        elif any(ln in tn or tn in ln for tn in term_n if tn):
            src = src or "terms.json"
        else:
            bad.append(line)
    return {"verified": not bad, "source": src or "unknown", "unverified_lines": bad}


def main(argv=None):
    ap = argparse.ArgumentParser(description="G04 步骤3：擦除并渲染标签")
    ap.add_argument("--input", default="/input")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--output", default="/app/output")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--font-dir", action="append", default=None)
    ap.add_argument("--fill-mode", default="diffuse", choices=["diffuse", "inpaint"])
    ap.add_argument("--overlap-tolerance", type=float, default=0.01)
    ap.add_argument("--force", action="store_true", help="忽略 status=needs_manual 强制渲染")
    ap.add_argument("--strict-provenance", action="store_true",
                    help="替换文本在 task.md / terms.json 中找不到原文时拒绝渲染")
    args = ap.parse_args(argv)

    input_dir = Path(args.input)
    work = Path(args.work)
    output = Path(args.output)
    ensure_dir(work)
    ensure_dir(output)
    labels_path = Path(args.labels) if args.labels else (work / "labels.json")
    log = Logger(work, "apply_labels")
    t0 = time.time()

    plan = read_json(labels_path, default=None)
    if not plan:
        log.error("labels.json not readable: %s" % labels_path)
        return 2
    font_rules = read_json(work / "font_rules.normalized.json", default={}) or {}
    rec = font_rules.get("recognized", {}) if isinstance(font_rules, dict) else {}
    task_text = read_text(input_dir / "task.md", "") or read_text(work / "task.md", "")
    terms_norm = read_json(work / "terms.normalized.json", default=None)
    terms_pairs = (terms_norm or {}).get("pairs", []) if isinstance(terms_norm, dict) else []

    img = load_image(input_dir / "original.png")
    orig_rgb, note = to_rgb_array(img)
    H, W = orig_rgb.shape[:2]
    base = orig_rgb.copy()
    book = FontBook(discover_fonts(only_dirs=args.font_dir))

    families = []
    cjk_families = []
    latin_families = []
    for nm in rec.get("cjk_families", []) or []:
        if nm not in cjk_families:
            cjk_families.append(nm)
    for nm in rec.get("latin_families", []) or []:
        if nm not in latin_families:
            latin_families.append(nm)
    for nm in rec.get("families", []) or []:
        if nm not in families:
            families.append(nm)
    rule_color = rec.get("color")
    rule_min_pt = rec.get("min_size_pt")
    rule_min_px = rec.get("min_size_px")
    dpi = None
    try:
        dpi = float(img.info.get("dpi", (300, 300))[0])
    except Exception:
        dpi = 300.0
    min_size_px = None
    if rule_min_px:
        min_size_px = float(rule_min_px)
    elif rule_min_pt:
        min_size_px = float(rule_min_pt) * dpi / 72.0

    labels = plan.get("labels", [])
    reports = []
    erase_rects = []
    erase_info = {}

    # ---- 第一遍：擦除旧文字 -------------------------------------------
    for lb in labels:
        rid = lb.get("id")
        action = lb.get("action", "replace")
        loc = lb.get("locate", {}) or {}
        bbox = loc.get("bbox")
        if action == "add":
            erase_info[rid] = {"skipped": "action=add"}
            continue
        if not bbox:
            erase_info[rid] = {"skipped": "no_bbox"}
            continue
        pad = int(max(4, round((bbox[3] - bbox[1]) * 0.15)))
        new_base, mask, rep = erase_region(base, bbox, pad=pad, fill_mode=args.fill_mode)
        erase_info[rid] = rep
        if rep.get("error"):
            log.warn("%s erase failed: %s" % (rid, rep.get("error")))
            continue
        base = new_base
        erase_rects.append(rep["rect"])

    # ---- 第二遍：排版与合成 -------------------------------------------
    render_boxes = []
    for lb in labels:
        rid = lb.get("id")
        action = lb.get("action", "replace")
        status = lb.get("status", "planned")
        rep = {"id": rid, "action": action, "status": status,
               "old_text": lb.get("old_text", ""), "new_text": lb.get("new_text", ""),
               "rendered": False, "strategy": None, "notes": []}
        reports.append(rep)
        if status == "needs_manual" and not args.force:
            rep["notes"].append("status=needs_manual，未渲染")
            rep["unresolved"] = True
            continue
        loc = lb.get("locate", {}) or {}
        bbox = loc.get("bbox")
        render_cfg = lb.get("render", {}) or {}

        if action == "delete":
            if not bbox or erase_info.get(rid, {}).get("error"):
                rep["notes"].append("删除失败：缺少可用包围盒或擦除失败")
                rep["unresolved"] = True
            else:
                rep["rendered"] = True
                rep["strategy"] = "delete_only"
                rep["erase"] = erase_info.get(rid)
            continue

        new_text = lb.get("new_text", "")
        if not new_text:
            rep["notes"].append("缺少 new_text")
            rep["unresolved"] = True
            continue

        # 替换文本来源复核：每一行都应能在 task.md / terms.json 中找到
        prov = _provenance(new_text, task_text, terms_pairs)
        rep["provenance_check"] = prov
        if not prov["verified"]:
            msg = "替换文本未在 task.md / terms.json 中找到原文：%s" % prov["unverified_lines"]
            if args.strict_provenance:
                rep["notes"].append(msg + "（--strict-provenance 已启用，拒绝渲染）")
                rep["unresolved"] = True
                continue
            rep["notes"].append(msg + "（已按计划渲染，请 Agent 复核来源）")

        # 目标框
        if action == "add":
            box = render_cfg.get("box") or bbox
            if not box:
                rep["notes"].append("action=add 需要 render.box 或 locate.bbox")
                rep["unresolved"] = True
                continue
            anchor_box = list(box)
        else:
            if not bbox:
                rep["notes"].append("缺少旧文本包围盒")
                rep["unresolved"] = True
                continue
            anchor_box = list(bbox)

        # 颜色
        color = render_cfg.get("color") or rule_color
        if not color and bbox:
            color = dominant_ink_color(orig_rgb, bbox)
        if not color:
            color = [0, 0, 0]
        rep["color"] = [int(c) for c in color]

        # 字号
        base_size = render_cfg.get("font_size_px")
        if not base_size:
            base_size = loc.get("matched_size_px")
        if not base_size and bbox:
            base_size = size_from_ink_height(book, families, bbox[3] - bbox[1],
                                             bool(render_cfg.get("bold")),
                                             bool(render_cfg.get("italic")))
        if not base_size:
            base_size = max(12.0, (bbox[3] - bbox[1]) * 0.8 if bbox else 24.0)
        base_size = float(base_size)
        rep["base_size_px"] = round(base_size, 2)

        text_to_draw = str(new_text)
        if not render_cfg.get("math") and needs_math(text_to_draw) and "$" not in text_to_draw:
            text_to_draw = plain_markup_to_unicode(text_to_draw)
        use_math = bool(render_cfg.get("math")) or ("$" in text_to_draw)

        fam = render_cfg.get("font_family")
        if fam:
            fam_list = [fam]
        elif has_cjk(text_to_draw):
            fam_list = _dedupe(cjk_families + families + latin_families)
        else:
            fam_list = _dedupe(latin_families + families + cjk_families)
        rep["font_family_candidates"] = fam_list
        align = render_cfg.get("align", "center")
        anchor = render_cfg.get("anchor", "center")
        line_spacing = float(render_cfg.get("line_spacing", 1.25) or 1.25)
        bold = bool(render_cfg.get("bold")) if render_cfg.get("bold") is not None else bool(rec.get("bold"))
        italic = bool(render_cfg.get("italic")) if render_cfg.get("italic") is not None else bool(rec.get("italic"))
        rotation = int(render_cfg.get("rotation", 0) or 0)

        base_w = anchor_box[2] - anchor_box[0]
        base_h = anchor_box[3] - anchor_box[1]
        explicit_max_w = render_cfg.get("max_width")

        chosen = None
        attempts = []
        for scale, max_lines, grow, stage in LADDER:
            size = base_size * scale
            if min_size_px and size < min_size_px and scale < 1.0:
                attempts.append({"stage": stage, "size": round(size, 2),
                                 "rejected": "below_min_size"})
                continue
            max_w = explicit_max_w if explicit_max_w else max(8.0, base_w * grow)
            layer = None
            info = {}
            if use_math:
                arr = render_math_layer(text_to_draw, size, color)
                if arr is not None:
                    alpha = arr[:, :, 3]
                    ys, xs = np.nonzero(alpha > 8)
                    if len(xs):
                        ink = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                        from g04lib import TextLayer
                        layer = TextLayer(arr, ink, [text_to_draw], [], size,
                                          arr.shape[1], arr.shape[0])
                        info = {"lines": [text_to_draw], "math": True,
                                "fonts_used": [{"family": "matplotlib-mathtext",
                                                "path": "matplotlib", "index": 0}]}
                else:
                    rep["notes"].append("mathtext 渲染失败，回退为普通文本渲染")
                    use_math = False
            if layer is None:
                layer, info = layout_text(text_to_draw, book, fam_list, size,
                                          max_width=max_w, max_lines=max_lines,
                                          bold=bold, italic=italic, align=align,
                                          line_spacing=line_spacing, color=tuple(color))
            if layer is None:
                attempts.append({"stage": stage, "size": round(size, 2),
                                 "rejected": info.get("error", "layout_failed")})
                continue
            if info.get("missing_glyphs_final"):
                attempts.append({"stage": stage, "size": round(size, 2),
                                 "rejected": "missing_glyphs",
                                 "chars": info["missing_glyphs_final"]})
                rep["notes"].append("字体缺少字形：%s（不渲染，避免出现豆腐块）" %
                                    "".join(info["missing_glyphs_final"]))
                continue
            ink = layer.ink_bbox
            lw, lh = ink[2] - ink[0], ink[3] - ink[1]
            box = [anchor_box[0], anchor_box[1], anchor_box[2], anchor_box[3]]
            if anchor == "center":
                cx = (anchor_box[0] + anchor_box[2]) / 2.0
                cy = (anchor_box[1] + anchor_box[3]) / 2.0
                box = [cx - lw / 2.0, cy - lh / 2.0, cx + lw / 2.0, cy + lh / 2.0]
            elif anchor == "left":
                cy = (anchor_box[1] + anchor_box[3]) / 2.0
                box = [anchor_box[0], cy - lh / 2.0, anchor_box[0] + lw, cy + lh / 2.0]
            elif anchor == "right":
                cy = (anchor_box[1] + anchor_box[3]) / 2.0
                box = [anchor_box[2] - lw, cy - lh / 2.0, anchor_box[2], cy + lh / 2.0]
            if box[0] < 0 or box[1] < 0 or box[2] > W or box[3] > H:
                attempts.append({"stage": stage, "size": round(size, 2),
                                 "rejected": "out_of_image"})
                continue
            ratio, n_ink = protected_ink_ratio(base, box, erase_rects)
            tol = max(12, args.overlap_tolerance * max(1, lw * lh))
            if n_ink > tol:
                attempts.append({"stage": stage, "size": round(size, 2),
                                 "rejected": "would_overlap_graphics",
                                 "overlap_px": n_ink, "overlap_ratio": round(ratio, 4)})
                continue
            chosen = {"stage": stage, "size": size, "layer": layer, "info": info,
                      "box": [int(round(v)) for v in box], "lines": info.get("lines"),
                      "overlap_px": n_ink, "overlap_ratio": round(ratio, 4)}
            break

        rep["attempts"] = attempts
        if chosen is None:
            rep["notes"].append("所有排版方案都放不下或会遮挡图形，标记为 unresolved（不删词、不擦除原文字）")
            rep["unresolved"] = True
            # 还原该标签的擦除
            einfo = erase_info.get(rid, {})
            rect = einfo.get("rect") if isinstance(einfo, dict) else None
            if rect:
                base[rect[1]:rect[3], rect[0]:rect[2]] = orig_rgb[rect[1]:rect[3], rect[0]:rect[2]]
                if rect in erase_rects:
                    erase_rects.remove(rect)
                rep["notes"].append("已还原该标签的原文字区域")
            continue

        layer = chosen["layer"]
        arr = layer.rgba
        if rotation:
            arr = rotate_layer(arr, rotation)
            alpha = arr[:, :, 3]
            ys, xs = np.nonzero(alpha > 8)
            if len(xs) == 0:
                rep["notes"].append("旋转后图层为空")
                rep["unresolved"] = True
                continue
            ink = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        else:
            ink = layer.ink_bbox
        box = chosen["box"]
        x, y = place_layer(ink, box, anchor, W, H)
        composite_rgba(base, arr, x, y)
        render_box = [x + ink[0], y + ink[1], x + ink[2], y + ink[3]]
        render_boxes.append(render_box)
        rep.update({
            "rendered": True,
            "strategy": chosen["stage"],
            "font_size_px": round(chosen["size"], 2),
            "font_size_ratio": round(chosen["size"] / base_size, 3),
            "lines": chosen["lines"],
            "line_count": len(chosen["lines"] or []),
            "font_used": chosen["info"].get("font_used"),
            "fonts_used": chosen["info"].get("fonts_used"),
            "font_substituted": chosen["info"].get("font_substituted"),
            "missing_glyphs": chosen["info"].get("missing_glyphs_final") or
                              chosen["info"].get("missing_glyphs"),
            "sub_sup_fallback_chars": chosen["info"].get("sub_sup_fallback_chars"),
            "fallback_chars": chosen["info"].get("fallback_chars"),
            "math": bool(chosen["info"].get("math")),
            "render_box": render_box,
            "overlap_px": chosen["overlap_px"],
            "overlap_ratio": chosen["overlap_ratio"],
            "erase": erase_info.get(rid),
        })
        log.info("%s rendered stage=%s size=%.1f lines=%d box=%s" % (
            rid, chosen["stage"], chosen["size"], len(chosen["lines"] or []), render_box))

    # ---- 标签之间是否互相重叠 -----------------------------------------
    overlaps = []
    for i in range(len(render_boxes)):
        for j in range(i + 1, len(render_boxes)):
            if bbox_iou(render_boxes[i], render_boxes[j]) > 0.02:
                overlaps.append([i, j])
    if overlaps:
        log.warn("rendered labels overlap: %s" % overlaps)

    # ---- 输出与自检 ---------------------------------------------------
    changed, n_changed = diff_mask(orig_rgb, base)
    allowed = np.zeros((H, W), dtype=bool)
    for r in erase_rects:
        allowed[max(0, r[1]):min(H, r[3]), max(0, r[0]):min(W, r[2])] = True
    for r in render_boxes:
        allowed[max(0, r[1] - 1):min(H, r[3] + 1), max(0, r[0] - 1):min(W, r[2] + 1)] = True
    outside = changed & ~allowed if changed is not None else None
    n_outside = int(outside.sum()) if outside is not None else -1

    out_img = _to_output_image(base, img)
    work_fig = work / "figure.png"
    save_png(out_img, work_fig, dpi=img.info.get("dpi"), icc=img.info.get("icc_profile"))

    # 回读校验：重新打开输出图，确认与内存结果一致、非目标区域未变
    reloaded = load_image(work_fig)
    re_rgb, _ = to_rgb_array(reloaded)
    re_changed, re_n = diff_mask(orig_rgb, re_rgb)
    re_outside = int((re_changed & ~allowed).sum()) if re_changed is not None else -1

    self_check = {
        "changed_pixels": n_changed,
        "changed_pixels_outside_targets": n_outside,
        "reloaded_changed_pixels": re_n,
        "reloaded_outside_targets": re_outside,
        "non_target_unchanged": (n_outside == 0 and re_outside == 0),
        "size": [W, H],
        "mode": img.mode,
        "convert_note": note,
    }
    if changed is not None:
        mask_img = Image.fromarray((changed.astype(np.uint8) * 255))
        save_png(mask_img, work / "diff_mask.png")

    report = {
        "generated_at": now_iso(),
        "labels_path": str(labels_path),
        "figure_work": str(work_fig),
        "font_rules_recognized": rec,
        "dpi_used": dpi,
        "min_size_px": min_size_px,
        "labels": reports,
        "render_boxes": render_boxes,
        "label_overlaps": overlaps,
        "erase_rects": erase_rects,
        "self_check": self_check,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(work / "apply_report.json", report)

    if self_check["non_target_unchanged"]:
        save_png(out_img, output / "figure.png", dpi=img.info.get("dpi"),
                 icc=img.info.get("icc_profile"))
        log.info("figure.png written; changed=%d outside=%d" % (n_changed, n_outside))
    else:
        log.error("self-check failed: %d pixels changed outside target regions; "
                  "figure.png not copied to output" % max(n_outside, re_outside))
    return 0 if self_check["non_target_unchanged"] else 3


def _to_output_image(base_rgb, orig_img):
    """把 RGB 结果写回原图模式，保证非目标区域与原图逐像素一致。"""
    mode = orig_img.mode
    if mode == "RGB":
        return Image.fromarray(base_rgb, mode="RGB")
    if mode == "RGBA":
        orig = np.asarray(orig_img).copy()
        orig[:, :, :3] = base_rgb
        return Image.fromarray(orig, mode="RGBA")
    if mode == "L":
        gray = (0.299 * base_rgb[:, :, 0] + 0.587 * base_rgb[:, :, 1] +
                0.114 * base_rgb[:, :, 2])
        return Image.fromarray(np.clip(np.rint(gray), 0, 255).astype(np.uint8), mode="L")
    if mode == "LA":
        orig = np.asarray(orig_img).copy()
        gray = (0.299 * base_rgb[:, :, 0] + 0.587 * base_rgb[:, :, 1] +
                0.114 * base_rgb[:, :, 2])
        orig[:, :, 0] = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
        return Image.fromarray(orig, mode="LA")
    return Image.fromarray(base_rgb, mode="RGB")


if __name__ == "__main__":
    raise SystemExit(main())
