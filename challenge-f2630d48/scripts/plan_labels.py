# -*- coding: utf-8 -*-
"""步骤 2：生成标签计划 labels.json（含旧标签定位与替换文本来源校验）。

用法：
    python plan_labels.py --input /input --work /app/work --labels /app/work/labels.json

做的事：
  1. 读 task.md / terms.json / font_rules.json / capability_scope.json / env.json；
  2. 从 task.md 抽取「旧文本 → 新文本」候选与位置线索（保守抽取，宁缺勿滥）；
  3. 按优先级定位旧标签：任务给坐标 → OCR → 多尺度模板匹配 → 标记 needs_manual；
  4. 校验替换文本来源：new_text 的每一行都必须能在 task.md 或 terms.json 中找到原文；
  5. 写出 labels.json 与 plan_report.md（后者列出需要 Agent 人工确认的条目）。

本脚本不翻译、不改写任何文本；抽不到就留空并标 needs_manual，由 Agent 依据输入文件补全。
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from g04lib import (FontBook, Logger, SCHEMA_LABELS, bbox_iou, discover_fonts,  # noqa: E402
                    ensure_dir, has_cjk, norm_compare, now_iso, read_json, read_text,
                    squash_ws, write_json, write_text)
from g04img import (MatchLevel, build_pyramid, estimate_size_prior, find_text,  # noqa: E402
                    load_image, measure_ink_bbox, ocr_words, probe_ocr, to_gray,
                    to_rgb_array)

# ---------------------------------------------------------------- task.md 解析

QUOTE_PAIRS = [("「", "」"), ("『", "』"), ("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'"),
               ("`", "`"), ("《", "》")]
CHANGE_VERBS = ["改为", "改成", "修改为", "换成", "替换为", "修正为", "更正为", "应改为",
                "应写成", "应为", "应改", "更新为", "替换成", "修改成", "→", "->", "=>", "➜"]
DELETE_VERBS = ["删除", "去掉", "移除", "去除", "清除", "删掉", "擦除", "抹掉"]
ADD_VERBS = ["添加", "新增", "加上", "补充", "增加", "加入"]
POSITION_WORDS = ["左上", "右上", "左下", "右下", "上方", "下方", "左侧", "右侧", "顶部",
                  "底部", "中间", "居中", "中心", "标题", "图例", "坐标轴", "横轴", "纵轴",
                  "第一个", "第二个", "第三个", "节点", "方框", "框内", "箭头", "阈值",
                  "标注", "注释", "角标", "副标题", "主标题"]

COORD_PATTERNS = [
    re.compile(r"(?:像素)?坐标\s*[（(]?\s*(\d+)\s*[,，]\s*(\d+)\s*[)）]?"),
    re.compile(r"[（(]\s*(\d+)\s*[,，]\s*(\d+)\s*[)）]\s*(?:像素|px)"),
    re.compile(r"x\s*[=:：]\s*(\d+)\s*[,，;；、\s]\s*y\s*[=:：]\s*(\d+)", re.I),
]
BBOX_PATTERN = re.compile(
    r"(?:bbox|包围盒|区域|矩形)\s*[=:：]?\s*[\[（(]\s*(\d+)\s*[,，]\s*(\d+)\s*[,，]\s*(\d+)\s*[,，]\s*(\d+)\s*[\])）]?",
    re.I)


def extract_quoted(line):
    """按出现顺序抽取一行里的引号片段。返回 [(text, start, end)]。"""
    out = []
    i = 0
    n = len(line)
    while i < n:
        for op, cl in QUOTE_PAIRS:
            if line.startswith(op, i):
                if op == cl:
                    j = line.find(cl, i + len(op))
                else:
                    j = line.find(cl, i + len(op))
                if j > i:
                    seg = line[i + len(op):j]
                    if seg.strip():
                        out.append((seg, i, j + len(cl)))
                    i = j + len(cl)
                    break
        else:
            i += 1
    return out


def parse_table(lines):
    """解析 markdown 表格，返回 (rows, consumed_line_indexes)。"""
    rows = []
    consumed = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and \
                re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            consumed.extend([i, i + 1])
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                rows.append({"header": header, "cells": cells, "line": j})
                consumed.append(j)
                j += 1
            i = j
        else:
            i += 1
    return rows, set(consumed)


def _find_coords(text):
    """返回 (bbox 或 None, point 或 None)。"""
    m = BBOX_PATTERN.search(text)
    if m:
        return [int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))], None
    for pat in COORD_PATTERNS:
        m = pat.search(text)
        if m:
            return None, [int(m.group(1)), int(m.group(2))]
    return None, None


def parse_task_md(task_text):
    """从 task.md 保守抽取修改条目。返回 (entries, language_info, warnings)。"""
    lines = task_text.splitlines()
    entries = []
    warnings = []
    lang_info = detect_language(task_text)

    table_rows, consumed = parse_table(lines)
    for row in table_rows:
        header = [h.lower() for h in row["header"]]
        cells = row["cells"]
        if not cells:
            continue

        def col(keys):
            for idx, h in enumerate(header):
                if any(k in h for k in keys) and idx < len(cells):
                    return cells[idx]
            return None

        old = col(["原文", "旧", "原标签", "当前", "old", "before", "from"])
        new = col(["目标", "新", "替换", "修改后", "new", "after", "to"])
        pos = col(["位置", "坐标", "区域", "position", "location"])
        act = col(["动作", "操作", "类型", "action", "type"])
        if old is None and new is None:
            continue
        entry = {"old_text": old or "", "new_text": new or "", "hint": pos or "",
                 "action": "replace", "source": "task.md#table", "line": row["line"] + 1,
                 "bbox": None, "point": None}
        if act and any(v in act for v in DELETE_VERBS):
            entry["action"] = "delete"
        if act and any(v in act for v in ADD_VERBS):
            entry["action"] = "add"
        if pos:
            b, p = _find_coords(pos)
            entry["bbox"], entry["point"] = b, p
        entries.append(entry)

    for idx, raw in enumerate(lines):
        if idx in consumed:
            continue
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        quoted = extract_quoted(line)
        bbox, point = _find_coords(line)
        hint = ""
        for w in POSITION_WORDS:
            if w in line:
                hint = squash_ws(line)
                break
        if any(v in line for v in DELETE_VERBS):
            if quoted:
                entries.append({"old_text": quoted[0][0], "new_text": "", "hint": hint or squash_ws(line),
                                "action": "delete", "source": "task.md#L%d" % (idx + 1),
                                "line": idx + 1, "bbox": bbox, "point": point})
            continue
        if any(v in line for v in ADD_VERBS):
            if quoted:
                entries.append({"old_text": "", "new_text": quoted[0][0], "hint": hint or squash_ws(line),
                                "action": "add", "source": "task.md#L%d" % (idx + 1),
                                "line": idx + 1, "bbox": bbox, "point": point})
            continue
        if len(quoted) >= 2 and any(v in line for v in CHANGE_VERBS):
            entries.append({"old_text": quoted[0][0], "new_text": quoted[1][0],
                            "hint": hint or squash_ws(line), "action": "replace",
                            "source": "task.md#L%d" % (idx + 1), "line": idx + 1,
                            "bbox": bbox, "point": point})
            continue
        if len(quoted) >= 2 and not any(v in line for v in CHANGE_VERBS):
            warnings.append("L%d 有两处引号但没有改动动词，未自动成对：%s" % (idx + 1, squash_ws(line)))
            continue
        if len(quoted) == 1 and any(v in line for v in CHANGE_VERBS):
            warnings.append("L%d 只有一处引号，未自动成对：%s" % (idx + 1, squash_ws(line)))
    return entries, lang_info, warnings


NEGATIONS = ["不要", "不得", "不能", "不可", "禁止", "避免", "无需", "不用", "不必",
             "严禁", "勿", "并非", "不是"]


def _find_keywords(text, words, window=10):
    """返回 text 中出现的关键词；出现在否定词之后的（如「不要翻译成中文」）不算。"""
    hits = []
    for w in words:
        start = 0
        while True:
            i = text.find(w, start)
            if i < 0:
                break
            before = text[max(0, i - window):i]
            if not any(neg in before for neg in NEGATIONS):
                hits.append(w)
                break
            start = i + 1
    return hits


def detect_language(task_text):
    """判断目标语言版本。只依据 task.md 的明确要求，不依据提示词语言。"""
    info = {"required": "undetermined", "evidence": [], "source": "task.md"}
    t = task_text
    bilingual = _find_keywords(t, ["双语", "中英对照", "中英双语", "中英文对照", "bilingual",
                                   "Chinese and English", "中英并排"])
    zh = _find_keywords(t, ["改成中文", "改为中文", "转成中文", "翻译成中文", "中文版",
                            "中文标签", "使用中文", "全中文", "Chinese"])
    en = _find_keywords(t, ["保持英文", "维持英文", "英文版", "英文标签", "使用英文",
                            "全英文", "保持英文不变", "English"])
    if bilingual:
        info["required"] = "zh-en"
        info["evidence"] = bilingual
    elif zh and not en:
        info["required"] = "zh"
        info["evidence"] = zh
    elif en and not zh:
        info["required"] = "en"
        info["evidence"] = en
    elif zh and en:
        info["required"] = "undetermined"
        info["evidence"] = zh + en
        info["note"] = "中英文要求同时出现，需 Agent 依据 task.md 原文裁决"
    return info


def verify_provenance(new_text, task_text, terms_pairs):
    """校验替换文本来源：每一行都必须能在 task.md 或 terms.json 里找到。"""
    if not new_text:
        return {"verified": True, "source": "empty", "evidence": ""}
    task_n = norm_compare(task_text)
    term_n = [norm_compare(p["zh"]) for p in terms_pairs] + [norm_compare(p["en"]) for p in terms_pairs]
    lines = [l for l in str(new_text).split("\n") if l.strip()]
    bad = []
    src = None
    for line in lines:
        ln = norm_compare(line)
        if not ln:
            continue
        if ln in task_n:
            src = src or "task.md"
            continue
        if any(ln in tn or tn in ln for tn in term_n if tn):
            src = src or "terms.json"
            continue
        bad.append(line)
    return {"verified": not bad, "source": src or "unknown",
            "unverified_lines": bad,
            "evidence": "new_text 各行均出现在输入文件中" if not bad else "以下行未在输入文件中找到：%s" % bad}


# ---------------------------------------------------------------- 定位

def candidate_fonts(book, font_rules, text="", limit=6):
    """模板匹配用的候选字体：按文字语言排序（中文先 CJK 字体，英文先拉丁字体），再补通用字体。"""
    rec = (font_rules or {}).get("recognized", {}) if isinstance(font_rules, dict) else {}
    cjk_first = has_cjk(text)
    keys = ("cjk_families", "families", "latin_families") if cjk_first else \
           ("latin_families", "families", "cjk_families")
    names = []
    for key in keys:
        for nm in rec.get(key, []) or []:
            if nm not in names:
                names.append(nm)
    out = []
    for nm in names:
        e = book.lookup(nm)
        if e is not None and all(e.key() != x.key() for x in out):
            out.append(e)
    defaults = ["DejaVu Sans", "Liberation Sans", "Noto Sans CJK SC", "Source Han Sans SC",
                "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei", "SimSun", "DejaVu Serif",
                "Liberation Serif", "Noto Serif CJK SC", "Arial", "Times New Roman"]
    if not cjk_first:
        defaults = ["Arial", "DejaVu Sans", "Liberation Sans", "Times New Roman",
                    "DejaVu Serif", "Noto Sans CJK SC", "SimHei", "Microsoft YaHei"]
    for nm in defaults:
        if len(out) >= limit:
            break
        e = book.lookup(nm)
        if e is not None and all(e.key() != x.key() for x in out):
            out.append(e)
    return out[:limit]


def locate_by_ocr(words, old_text):
    """在 OCR 结果里找 old_text，返回 bbox 或 None。"""
    if not words or not old_text:
        return None
    target = norm_compare(old_text, lower=True)
    if not target:
        return None
    best = None
    for w in words:
        if norm_compare(w["text"], lower=True) == target:
            if best is None or w.get("conf", 0) > best.get("conf", 0):
                best = w
    if best:
        return {"bbox": best["bbox"], "confidence": 0.9, "method": "ocr_exact"}
    # 逐词拼接：OCR 常把一个标签拆成多个词
    for i in range(len(words)):
        acc = ""
        box = None
        for j in range(i, min(i + 6, len(words))):
            acc += norm_compare(words[j]["text"], lower=True)
            b = words[j]["bbox"]
            box = b if box is None else [min(box[0], b[0]), min(box[1], b[1]),
                                         max(box[2], b[2]), max(box[3], b[3])]
            if acc == target:
                return {"bbox": box, "confidence": 0.8, "method": "ocr_joined"}
            if len(acc) > len(target):
                break
    return None


def search_in_region(gray, box, text, fonts, size_min, size_max, max_candidates=3,
                     time_budget=40.0, margin_ratio=0.6):
    """只在给定区域（外扩 margin）内做模板匹配，返回全图坐标的候选。"""
    H, W = gray.shape
    m = int(max(20, max(box[2] - box[0], box[3] - box[1]) * margin_ratio))
    x0, y0 = max(0, int(box[0]) - m), max(0, int(box[1]) - m)
    x1, y1 = min(W, int(box[2]) + m), min(H, int(box[3]) + m)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return []
    crop = gray[y0:y1, x0:x1]
    levels = build_pyramid(crop)
    cands = find_text(levels, text, fonts, full_gray=crop, size_min=size_min,
                      size_max=size_max, max_candidates=max_candidates,
                      time_budget=time_budget)
    for c in cands:
        b = c["bbox"]
        c["bbox"] = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
    return cands


def locate_label(entry, ctx, log):
    """按优先级定位一个条目的旧文本。返回 locate dict。

    优先级：(a) task.md 给了坐标/区域 → (b) OCR → (c) 多尺度模板匹配 → (d) needs_manual
    """
    old = entry.get("old_text") or ""
    loc = {"method": "failed", "bbox": None, "confidence": 0.0, "candidates": []}
    if entry.get("action") == "add":
        loc["method"] = "not_needed"
        return loc
    if not old:
        if entry.get("bbox"):
            loc.update({"method": "task_bbox", "bbox": entry["bbox"], "confidence": 0.6,
                        "note": "没有 old_text，按任务给定区域处理"})
            return loc
        loc["method"] = "needs_manual"
        loc["reason"] = "缺少 old_text"
        return loc

    fonts = ctx.get("fonts_cjk") if has_cjk(old) else ctx.get("fonts_latin")
    if not fonts:
        fonts = ctx.get("fonts") or []
    gray = ctx["gray"]
    H, W = gray.shape

    # (a1) 任务直接给了包围盒：先在盒内验证并细化
    if entry.get("bbox"):
        box = entry["bbox"]
        if fonts:
            h = max(4, box[3] - box[1])
            cands = search_in_region(gray, box, old, fonts, max(6.0, h * 0.5),
                                     max(12.0, h * 2.2), max_candidates=3,
                                     time_budget=min(40.0, ctx["per_label_budget"]))
            if cands and cands[0]["score"] >= 0.55:
                loc.update({"method": "task_bbox+template", "bbox": cands[0]["bbox"],
                            "confidence": float(cands[0]["score"]), "candidates": cands,
                            "matched_size_px": cands[0].get("size"),
                            "task_bbox": box})
                return loc
        loc.update({"method": "task_bbox", "bbox": box, "confidence": 0.5,
                    "bbox_unverified": True,
                    "note": "任务给定区域内未匹配到旧文本，仍按给定区域处理"})
        return loc

    # (b) OCR
    if ctx["ocr"].get("available") and ctx["ocr_words"]:
        hit = locate_by_ocr(ctx["ocr_words"], old)
        if hit:
            loc.update(hit)
            loc["method"] = hit["method"]
            return loc

    # (c) 模板匹配（任务给了点坐标时优先取离该点最近的候选）
    if fonts:
        cands = find_text(ctx["levels"], old, fonts, full_gray=gray,
                          size_min=ctx["size_min"], size_max=ctx["size_max"],
                          max_candidates=max(ctx["max_candidates"], 4),
                          time_budget=ctx["per_label_budget"],
                          size_prior=ctx["size_prior"],
                          rotations=ctx["rotations"], log=log,
                          matchers=ctx.get("matchers"))
        point = entry.get("point")
        if point and cands:
            tol = 0.12 * max(H, W)
            near = sorted(cands, key=lambda c: _dist_center(c["bbox"], point))
            if _dist_center(near[0]["bbox"], point) <= tol:
                cands = [near[0]] + [c for c in cands if c is not near[0]]
        if not cands and point:
            r = int(0.15 * max(H, W))
            box = [point[0] - r, point[1] - r, point[0] + r, point[1] + r]
            cands = search_in_region(gray, box, old, fonts, ctx["size_min"], ctx["size_max"],
                                     max_candidates=3, time_budget=ctx["per_label_budget"])
        if cands:
            top = cands[0]
            top_score = float(top["score"])
            others = [c for c in cands[1:] if bbox_iou(c["bbox"], top["bbox"]) < 0.3]
            margin = top_score - float(others[0]["score"]) if others else 1.0
            accept = top_score >= max(ctx["accept_score"], 0.75) or \
                (top_score >= ctx["accept_score"] and margin >= 0.05)
            if accept:
                method = "template" if not point else "task_point+template"
                loc.update({"method": method, "bbox": top["bbox"],
                            "confidence": top_score, "candidates": cands,
                            "matched_size_px": top.get("size"),
                            "matched_font": top.get("font"),
                            "score_margin": round(margin, 4)})
                return loc
            loc["method"] = "needs_manual"
            loc["reason"] = ("模板匹配最高分 %.3f（与次优差 %.3f）未达到接受条件，疑似误匹配；"
                             "候选已列出，需 Agent 确认" % (top_score, margin))
            loc["candidates"] = cands
            return loc
    loc["method"] = "needs_manual"
    loc["reason"] = "坐标、OCR、模板匹配均未定位到旧文本"
    return loc


def _dist_center(bbox, point):
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    return ((cx - point[0]) ** 2 + (cy - point[1]) ** 2) ** 0.5


# ---------------------------------------------------------------- 主流程


def main(argv=None):
    ap = argparse.ArgumentParser(description="G04 步骤2：生成 labels.json")
    ap.add_argument("--input", default="/input")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--output", default="/app/output")
    ap.add_argument("--labels", default=None, help="labels.json 输出路径，默认 <work>/labels.json")
    ap.add_argument("--time-budget", type=float, default=420.0, help="定位阶段总时间上限（秒）")
    ap.add_argument("--per-label-budget", type=float, default=60.0)
    ap.add_argument("--max-candidates", type=int, default=4)
    ap.add_argument("--accept-score", type=float, default=0.55,
                    help="模板匹配接受阈值：最高分低于该值（或与次优差距过小）时判为疑似误匹配，标 needs_manual")
    ap.add_argument("--size-min", type=float, default=10.0)
    ap.add_argument("--size-max", type=float, default=200.0)
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--rotations", default="0", help="逗号分隔的旋转角，例如 0,90,270")
    ap.add_argument("--font-dir", action="append", default=None)
    args = ap.parse_args(argv)

    input_dir = Path(args.input)
    work = Path(args.work)
    ensure_dir(work)
    labels_path = Path(args.labels) if args.labels else (work / "labels.json")
    log = Logger(work, "plan_labels")
    t_start = time.time()

    task_text = read_text(input_dir / "task.md", "")
    if not task_text:
        task_text = read_text(work / "task.md", "")
    font_rules = read_json(work / "font_rules.normalized.json", default={}) or {}
    cap = read_json(work / "capability_scope.normalized.json", default={}) or {}
    terms = read_json(work / "terms.normalized.json", default=None)
    env = read_json(work / "env.json", default={}) or {}
    inspect_report = read_json(work / "inspect_report.json", default={}) or {}
    case_id = inspect_report.get("case_id", "UNKNOWN")

    # 图像
    img = load_image(input_dir / "original.png")
    rgb, note = to_rgb_array(img)
    gray = to_gray(rgb)
    levels = build_pyramid(gray)
    size_prior = estimate_size_prior(gray)
    log.info("image=%dx%d levels=%s size_prior=%s" % (rgb.shape[1], rgb.shape[0],
                                                     [round(s, 3) for _, s in levels],
                                                     None if size_prior is None else round(size_prior, 1)))

    entries, lang_info, warnings = parse_task_md(task_text)
    log.info("task.md parsed: %d entries, %d warnings" % (len(entries), len(warnings)))

    terms_pairs = (terms or {}).get("pairs", []) if isinstance(terms, dict) else []
    use_terms = bool(terms_pairs) and _terms_mode(task_text)
    if use_terms:
        log.info("terms mode: %d pairs" % len(terms_pairs))
        known = {norm_compare(e.get("old_text", "")) for e in entries}
        for p in terms_pairs:
            if norm_compare(p["en"]) in known:
                continue
            entries.append({"old_text": p["en"], "new_text": p["zh"], "hint": "terms.json 词表",
                            "action": "replace", "source": "terms.json", "line": None,
                            "bbox": None, "point": None})

    ocr_info = env.get("ocr") or probe_ocr()
    if args.no_ocr:
        ocr_info = {"available": False, "engine": None, "reason": "disabled_by_cli"}
    ocr_word_list = []
    if ocr_info.get("available"):
        t0 = time.time()
        ocr_word_list = ocr_words(img, ocr_info)
        log.info("ocr words=%d in %.1fs" % (len(ocr_word_list), time.time() - t0))

    book = FontBook(discover_fonts(only_dirs=args.font_dir))
    fonts_cjk = candidate_fonts(book, font_rules, text="中文")
    fonts_latin = candidate_fonts(book, font_rules, text="abc")
    if not fonts_cjk and not fonts_latin:
        log.warn("no font available for template matching")
    log.info("template fonts cjk=%s latin=%s" % ([f.family for f in fonts_cjk],
                                                  [f.family for f in fonts_latin]))

    ctx = {
        "ocr": ocr_info, "ocr_words": ocr_word_list, "fonts": fonts_latin,
        "fonts_cjk": fonts_cjk, "fonts_latin": fonts_latin,
        "levels": levels, "gray": gray, "size_prior": size_prior,
        "matchers": [MatchLevel(lvl) for lvl, _sc in levels],
        "size_min": args.size_min, "size_max": args.size_max,
        "max_candidates": args.max_candidates,
        "per_label_budget": args.per_label_budget,
        "accept_score": args.accept_score,
        "rotations": tuple(int(x) for x in args.rotations.split(",") if x.strip()),
    }

    labels = []
    unresolved = []
    for i, entry in enumerate(entries):
        if time.time() - t_start > args.time_budget:
            log.warn("time budget exhausted, remaining entries marked needs_manual")
            entry_loc = {"method": "needs_manual", "bbox": None, "confidence": 0.0,
                         "reason": "定位阶段超出时间预算"}
        else:
            entry_loc = locate_label(entry, ctx, log)
        new_text = entry.get("new_text") or ""
        prov = verify_provenance(new_text, task_text, terms_pairs)
        lang = _label_language(new_text, lang_info)
        status = "planned"
        if entry_loc["method"] in ("needs_manual", "failed"):
            status = "needs_manual"
        if entry.get("action") in ("replace", "add") and not new_text:
            status = "needs_manual"
        if entry.get("action") == "replace" and not prov["verified"]:
            status = "needs_manual"
        item = {
            "id": "L%02d" % (i + 1),
            "action": entry.get("action", "replace"),
            "old_text": entry.get("old_text", ""),
            "new_text": new_text,
            "language": lang,
            "hint": entry.get("hint", ""),
            "source": entry.get("source", ""),
            "locate": entry_loc,
            "provenance": prov,
            "status": status,
            "render": {"font_family": None, "font_size_px": None, "color": None,
                       "align": "center", "max_width": None, "bold": None, "italic": None,
                       "rotation": 0, "anchor": "center", "line_spacing": 1.25},
            "notes": "",
        }
        labels.append(item)
        if status != "planned":
            unresolved.append(item["id"])
        log.info("%s action=%s old=%r new=%r locate=%s conf=%.2f status=%s" % (
            item["id"], item["action"], item["old_text"][:24], new_text[:24],
            entry_loc["method"], entry_loc.get("confidence", 0.0), status))

    plan = {
        "schema": SCHEMA_LABELS,
        "case_id": case_id,
        "generated_at": now_iso(),
        "language_version": lang_info,
        "image": {"path": str(input_dir / "original.png"), "width": int(rgb.shape[1]),
                  "height": int(rgb.shape[0]), "convert_note": note},
        "font_rules": font_rules.get("recognized", {}) if isinstance(font_rules, dict) else {},
        "capability_scope": cap.get("image_model", {}) if isinstance(cap, dict) else {},
        "terms_mode": use_terms,
        "labels": labels,
        "unresolved": unresolved,
        "warnings": warnings,
        "needs_agent_review": True,
    }
    write_json(labels_path, plan)

    report = ["# 标签计划报告", "",
              "- case_id：%s" % case_id,
              "- 生成时间：%s" % plan["generated_at"],
              "- 目标语言版本：%s（依据：%s）" % (lang_info.get("required"),
                                              "、".join(lang_info.get("evidence", [])) or "未在 task.md 中找到明确要求"),
              "- 抽取条目：%d；需人工确认：%d" % (len(labels), len(unresolved)),
              "- 定位方式统计：%s" % _count_methods(labels),
              ""]
    if warnings:
        report.append("## 解析告警")
        report.extend("- " + w for w in warnings)
        report.append("")
    report.append("## 逐条明细")
    report.append("")
    report.append("| id | 动作 | 旧文本 | 新文本 | 定位方式 | 置信度 | 来源校验 | 状态 |")
    report.append("|---|---|---|---|---|---|---|---|")
    for lb in labels:
        report.append("| %s | %s | %s | %s | %s | %.2f | %s | %s |" % (
            lb["id"], lb["action"], _cell(lb["old_text"]), _cell(lb["new_text"]),
            lb["locate"]["method"], lb["locate"].get("confidence", 0.0),
            "通过" if lb["provenance"].get("verified") else "未通过", lb["status"]))
    report.append("")
    report.append("## 必须由 Agent 处理的事项")
    report.append("")
    if unresolved:
        report.append("以下条目脚本无法独立完成，需 Agent 依据 task.md / terms.json / 原图补全或确认：")
        report.extend("- %s：%s" % (i, _why(labels, i)) for i in unresolved)
    else:
        report.append("- 无（仍需 Agent 逐条核对文本与位置是否与 task.md 一致）")
    report.append("")
    report.append("## 硬约束提醒")
    report.append("- 不得自行翻译术语；new_text 只能来自 task.md 或 terms.json。")
    report.append("- 不得为缩短文字删掉科学限定语。")
    report.append("- 不得因为提示词是中文就把要求保持英文的图稿改成中文。")
    write_text(work / "plan_report.md", "\n".join(report) + "\n")

    log.info("labels=%d unresolved=%d elapsed=%.1fs -> %s" % (
        len(labels), len(unresolved), time.time() - t_start, labels_path))
    return 0


def _cell(text):
    s = squash_ws(str(text or "")).replace("|", "\\|")
    return s if len(s) <= 40 else s[:37] + "..."


def _count_methods(labels):
    out = {}
    for lb in labels:
        m = lb["locate"]["method"]
        out[m] = out.get(m, 0) + 1
    return "、".join("%s=%d" % (k, v) for k, v in sorted(out.items()))


def _why(labels, label_id):
    for lb in labels:
        if lb["id"] == label_id:
            if not lb["provenance"].get("verified", True):
                return "替换文本未在输入文件中找到原文"
            if lb["locate"]["method"] in ("needs_manual", "failed"):
                return lb["locate"].get("reason", "旧文本未定位")
            if not lb["new_text"] and lb["action"] != "delete":
                return "缺少替换文本"
            return "需确认"
    return "未知"


def _label_language(new_text, lang_info):
    if lang_info.get("required") in ("zh", "en", "zh-en"):
        return lang_info["required"]
    if not new_text:
        return "undetermined"
    return "zh" if has_cjk(new_text) else "en"


def _terms_mode(task_text):
    """task.md 是否要求按词表整体转换。"""
    keys = ["词表", "术语表", "对照表", "terms", "按词表", "全部标签", "所有标签",
            "整图", "整张图", "全部改为", "全部改成", "所有英文"]
    return any(k in task_text for k in keys)


if __name__ == "__main__":
    raise SystemExit(main())
