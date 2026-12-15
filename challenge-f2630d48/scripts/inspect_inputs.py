# -*- coding: utf-8 -*-
"""步骤 1：检查输入、校验哈希、规范化规则文件、探测运行环境，并写出最小 result.json。

用法：
    python inspect_inputs.py --input /input --work /app/work --output /app/output

产物（全部在 work 目录）：
    inspect_report.json            输入清单与哈希校验结果
    task.md                        原样拷贝，便于 Agent 直接读取
    font_rules.normalized.json     字体要求规范化结果（含原始内容）
    capability_scope.normalized.json  能力范围规范化结果（含生图模型策略判断）
    terms.normalized.json          词表规范化结果（仅当输入存在 terms.json）
    env.json                       运行环境与可用库、字体、OCR 探测结果
    font_index.json                字体索引缓存
并在 output 目录写一份 status=partial 的最小 result.json。
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from g04lib import (Logger, SCHEMA_RESULT, discover_fonts, ensure_dir, env_flag,  # noqa: E402
                    has_cjk, norm_compare, now_iso, probe_environment, read_json,
                    read_text, sha256_file, squash_ws, write_json, write_text)
from g04img import probe_ocr  # noqa: E402

# ---------------------------------------------------------------- 通用展平


def flatten(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = "%s.%s" % (prefix, k) if prefix else str(k)
            out.extend(flatten(v, key))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(flatten(v, "%s[%d]" % (prefix, i)))
    else:
        out.append((prefix, obj))
    return out


COLOR_NAMES = {
    "black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0),
    "blue": (0, 0, 255), "green": (0, 128, 0), "gray": (128, 128, 128),
    "grey": (128, 128, 128), "darkgray": (64, 64, 64), "darkgrey": (64, 64, 64),
    "navy": (0, 0, 128), "darkblue": (0, 0, 139), "orange": (255, 165, 0),
    "黑": (0, 0, 0), "白": (255, 255, 255), "红": (255, 0, 0), "蓝": (0, 0, 255),
    "灰": (128, 128, 128),
}


def parse_color(value):
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return [int(v) for v in value[:3]]
        except Exception:
            return None
    if isinstance(value, int):
        return [(value >> 16) & 255, (value >> 8) & 255, value & 255]
    if not isinstance(value, str):
        return None
    s = value.strip().lower()
    m = re.match(r"^#?([0-9a-f]{6})$", s)
    if m:
        v = m.group(1)
        return [int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)]
    m = re.match(r"^#?([0-9a-f]{3})$", s)
    if m:
        v = m.group(1)
        return [int(v[0] * 2, 16), int(v[1] * 2, 16), int(v[2] * 2, 16)]
    m = re.match(r"^rgba?\(([^)]+)\)$", s)
    if m:
        parts = [p.strip() for p in m.group(1).split(",")][:3]
        try:
            return [int(float(p)) for p in parts]
        except Exception:
            return None
    for name, rgb in COLOR_NAMES.items():
        if s == name or name in s:
            return list(rgb)
    return None


def parse_size(value, key=""):
    """返回 (数值, 单位) 或 (None, None)。单位为 px / pt。"""
    if isinstance(value, bool):
        return None, None
    if isinstance(value, (int, float)):
        unit = "pt" if re.search(r"pt|point|字号|磅", key, re.I) else "px"
        return float(value), unit
    if not isinstance(value, str):
        return None, None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(px|pt|point|磅|像素)?", value, re.I)
    if not m:
        return None, None
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit in ("pt", "point", "磅"):
        return num, "pt"
    if unit == "像素":
        return num, "px"
    if re.search(r"pt|point|字号|磅", key, re.I):
        return num, "pt"
    return num, "px"


# ---------------------------------------------------------------- font_rules


def normalize_font_rules(raw):
    """把 font_rules.json 规范化为脚本可用的结构；无法识别的键原样保留在 raw。"""
    out = {
        "raw": raw,
        "recognized": {
            "families": [], "cjk_families": [], "latin_families": [],
            "size_px": None, "size_pt": None, "min_size_px": None, "min_size_pt": None,
            "color": None, "bold": None, "italic": None, "notes": [],
        },
        "matched_keys": {},
        "unrecognized": [],
    }
    if raw is None:
        out["error"] = "font_rules_missing"
        return out
    fam_re = re.compile(r"font|family|typeface|face|字体|字族|字形", re.I)
    neg_re = re.compile(r"size|color|colour|weight|style|bold|italic|字号|颜色|粗|斜", re.I)
    cjk_re = re.compile(r"cjk|chinese|zh|中文|汉字|asian|east|中文字", re.I)
    latin_re = re.compile(r"latin|english|英文|西文|\ben\b", re.I)
    size_re = re.compile(r"size|pt|px|字号|大小|point|磅|像素", re.I)
    color_re = re.compile(r"color|colour|颜色|色值|填充色", re.I)
    bold_re = re.compile(r"bold|weight|粗", re.I)
    italic_re = re.compile(r"italic|oblique|斜", re.I)
    min_re = re.compile(r"min|最小|不小于|不低|下限|>=|≥", re.I)

    for key, value in flatten(raw):
        ks = str(key)
        if isinstance(value, str) and len(value.strip()) > 12:
            out["recognized"]["notes"].append(squash_ws(value))
        if fam_re.search(ks) and not neg_re.search(ks):
            names = value if isinstance(value, list) else [value]
            for nm in names:
                if not isinstance(nm, str) or not nm.strip():
                    continue
                nm = nm.strip()
                if cjk_re.search(ks):
                    out["recognized"]["cjk_families"].append(nm)
                elif latin_re.search(ks):
                    out["recognized"]["latin_families"].append(nm)
                else:
                    out["recognized"]["families"].append(nm)
                out["matched_keys"].setdefault("family", []).append(ks)
            continue
        if size_re.search(ks):
            num, unit = parse_size(value, ks)
            if num is not None:
                rec = out["recognized"]
                if min_re.search(ks) or (isinstance(value, str) and
                                         re.search(r"不小于|不低|至少|min", value, re.I)):
                    rec["min_size_px" if unit == "px" else "min_size_pt"] = num
                else:
                    rec["size_px" if unit == "px" else "size_pt"] = num
                out["matched_keys"].setdefault("size", []).append(ks)
            continue
        if color_re.search(ks):
            c = parse_color(value)
            if c is not None:
                out["recognized"]["color"] = c
                out["matched_keys"].setdefault("color", []).append(ks)
            continue
        if bold_re.search(ks):
            v = value if isinstance(value, bool) else (
                str(value).strip().lower() in ("true", "yes", "bold", "粗", "1"))
            out["recognized"]["bold"] = bool(v)
            out["matched_keys"].setdefault("bold", []).append(ks)
            continue
        if italic_re.search(ks):
            v = value if isinstance(value, bool) else (
                str(value).strip().lower() in ("true", "yes", "italic", "斜", "1"))
            out["recognized"]["italic"] = bool(v)
            out["matched_keys"].setdefault("italic", []).append(ks)
            continue
        out["unrecognized"].append({"key": ks, "value": value})

    # 兜底：free text 里出现常见字体名时补进 families
    known = ["Arial", "Helvetica", "Times New Roman", "Calibri", "Verdana", "Tahoma",
             "SimSun", "SimHei", "Microsoft YaHei", "PingFang SC", "Songti SC",
             "Noto Sans CJK SC", "Noto Serif CJK SC", "Source Han Sans SC",
             "Source Han Serif SC", "WenQuanYi Zen Hei", "DejaVu Sans", "DejaVu Serif",
             "宋体", "黑体", "微软雅黑", "楷体", "仿宋"]
    text_all = " ".join(str(v) for _, v in flatten(raw) if isinstance(v, str))
    for nm in known:
        if nm.lower() in text_all.lower():
            target = "cjk_families" if has_cjk(nm) else "families"
            if nm not in out["recognized"][target]:
                out["recognized"][target].append(nm)
                out["matched_keys"].setdefault("family_from_text", []).append(nm)
    out["recognized"]["notes"] = sorted(set(out["recognized"]["notes"]))
    out["recognized"]["families"] = _dedupe(out["recognized"]["families"])
    out["recognized"]["cjk_families"] = _dedupe(out["recognized"]["cjk_families"])
    out["recognized"]["latin_families"] = _dedupe(out["recognized"]["latin_families"])
    out["empty"] = not any([out["recognized"]["families"], out["recognized"]["cjk_families"],
                            out["recognized"]["latin_families"], out["recognized"]["size_px"],
                            out["recognized"]["size_pt"], out["recognized"]["color"]])
    return out


def _dedupe(seq):
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------- capability_scope

IMG_KEYWORDS = ["image_generation", "image_gen", "text_to_image", "text2image", "generate",
                "generation", "生图", "生成图", "图像生成", "图片生成", "diffusion", "flux",
                "seedream", "imagen", "dall", "stable diffusion", "gpt-image", "nano banana",
                "图像编辑", "image_editing", "inpainting", "局部重绘"]
FORBID_MARKERS = ["禁止", "不得", "不允许", "不可", "不能", "forbidden", "not allowed",
                  "disallow", "disabled", "no image", "without image", "prohibit", "不可用"]
ALLOW_MARKERS = ["允许", "可以", "可用", "支持", "allowed", "enable", "available", "true",
                 "permitted", "yes"]


def normalize_capability_scope(raw):
    """判断是否允许使用生图模型；判断依据全部来自输入文件，不猜。"""
    out = {"raw": raw, "image_model": {"state": "unknown", "evidence": []},
           "other_capabilities": [], "notes": []}
    if raw is None:
        out["error"] = "capability_scope_missing"
        return out
    for key, value in flatten(raw):
        ks = str(key).lower()
        vs = str(value).lower() if not isinstance(value, bool) else ("true" if value else "false")
        blob = ks + " " + vs
        if any(k in blob for k in IMG_KEYWORDS):
            ev = {"key": str(key), "value": value}
            state = None
            if isinstance(value, bool):
                state = "allowed" if value else "forbidden"
            elif any(m in blob for m in FORBID_MARKERS):
                state = "forbidden"
            elif any(m in blob for m in ALLOW_MARKERS):
                state = "allowed"
            if state:
                out["image_model"]["evidence"].append(dict(ev, state=state))
        else:
            if isinstance(value, (str, int, float, bool)):
                out["other_capabilities"].append({"key": str(key), "value": value})
            if isinstance(value, str) and len(value.strip()) > 12:
                out["notes"].append(squash_ws(value))
    states = [e["state"] for e in out["image_model"]["evidence"]]
    if "forbidden" in states:
        out["image_model"]["state"] = "forbidden"
    elif "allowed" in states:
        out["image_model"]["state"] = "allowed"
    out["notes"] = sorted(set(out["notes"]))
    return out


# ---------------------------------------------------------------- terms

EN_KEYS = ["en", "english", "source", "src", "term", "original", "from", "old", "text",
           "英文", "原文", "源", "术语", "english_term"]
ZH_KEYS = ["zh", "chinese", "target", "dst", "translation", "to", "new", "中文", "译文",
           "翻译", "目标", "chinese_term"]


def _pick(d, keys):
    lower = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        if k in lower and isinstance(lower[k], str) and lower[k].strip():
            return lower[k].strip()
    for k in keys:
        for lk, v in lower.items():
            if k in lk and isinstance(v, str) and v.strip():
                return v.strip()
    return None


def normalize_terms(raw):
    """把词表统一成 [{en, zh, source}]，并记录无法解析的条目。"""
    out = {"raw": raw, "pairs": [], "unparsed": [], "count": 0}
    if raw is None:
        out["error"] = "terms_missing"
        return out

    def add_pair(en, zh, src):
        if not en or not zh:
            out["unparsed"].append({"en": en, "zh": zh, "source": src})
            return
        if has_cjk(en) and not has_cjk(zh):
            en, zh = zh, en
        out["pairs"].append({"en": en.strip(), "zh": zh.strip(), "source": src})

    def walk(node, src):
        if isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, "%s[%d]" % (src, i))
        elif isinstance(node, dict):
            en = _pick(node, EN_KEYS)
            zh = _pick(node, ZH_KEYS)
            if en and zh:
                add_pair(en, zh, src)
                return
            if all(isinstance(v, str) for v in node.values()) and len(node) == 2:
                vals = list(node.values())
                add_pair(vals[0], vals[1], src)
                return
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    walk(v, "%s.%s" % (src, k))
                elif isinstance(v, str):
                    if has_cjk(v):
                        out["unparsed"].append({"key": "%s.%s" % (src, k), "value": v})
        elif isinstance(node, str):
            out["unparsed"].append({"key": src, "value": node})

    walk(raw, "terms")
    out["count"] = len(out["pairs"])
    return out


# ---------------------------------------------------------------- 主流程


def verify_inputs(case, input_dir, log):
    """按 case.json 的 input_files 校验 sha256 与字节数。"""
    results = []
    ok_all = True
    for item in case.get("input_files", []) or []:
        raw_path = str(item.get("path", ""))
        rel = raw_path
        if rel.startswith("/input/"):
            rel = rel[len("/input/"):]
        elif rel.startswith("/"):
            rel = rel.lstrip("/")
        p = Path(input_dir) / rel
        rec = {"declared_path": raw_path, "resolved": str(p), "exists": p.exists()}
        if p.exists():
            try:
                digest = sha256_file(p)
                rec["sha256"] = digest
                rec["sha256_match"] = (digest == item.get("sha256")) if item.get("sha256") else None
                rec["bytes"] = p.stat().st_size
                rec["bytes_match"] = (rec["bytes"] == item.get("bytes")) if item.get("bytes") else None
                if rec["sha256_match"] is False or rec["bytes_match"] is False:
                    ok_all = False
                    log.warn("input mismatch: %s" % raw_path)
            except Exception as exc:
                rec["error"] = str(exc)
                ok_all = False
        else:
            ok_all = False
            log.warn("input missing: %s" % raw_path)
        results.append(rec)
    return results, ok_all


def main(argv=None):
    ap = argparse.ArgumentParser(description="G04 步骤1：检查输入并探测环境")
    ap.add_argument("--input", default="/input")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--output", default="/app/output")
    ap.add_argument("--case", default=None, help="case.json 路径，默认 <input>/case.json")
    ap.add_argument("--font-dir", action="append", default=None,
                    help="只扫描指定字体目录（本地测试用）")
    args = ap.parse_args(argv)

    input_dir = Path(args.input)
    work = Path(args.work)
    output = Path(args.output)
    ensure_dir(work)
    ensure_dir(output)
    log = Logger(work, "inspect_inputs")
    log.info("input=%s work=%s output=%s" % (input_dir, work, output))

    case_path = Path(args.case) if args.case else (input_dir / "case.json")
    case = read_json(case_path, default={}) or {}
    case_id = case.get("case_id", "UNKNOWN")
    log.info("case_id=%s" % case_id)

    inputs, inputs_ok = verify_inputs(case, input_dir, log)

    # task.md 原样拷贝
    task_src = input_dir / "task.md"
    task_text = read_text(task_src, "")
    if task_text:
        write_text(work / "task.md", task_text)
    else:
        log.warn("task.md not found")

    font_raw = read_json(input_dir / "font_rules.json", default=None)
    font_norm = normalize_font_rules(font_raw)
    write_json(work / "font_rules.normalized.json", font_norm)

    cap_raw = read_json(input_dir / "capability_scope.json", default=None)
    cap_norm = normalize_capability_scope(cap_raw)
    write_json(work / "capability_scope.normalized.json", cap_norm)

    terms_path = input_dir / "terms.json"
    terms_norm = None
    if terms_path.exists():
        terms_norm = normalize_terms(read_json(terms_path, default=None))
        write_json(work / "terms.normalized.json", terms_norm)
        log.info("terms pairs=%d" % terms_norm.get("count", 0))

    # 环境探测
    env = probe_environment()
    ocr = probe_ocr()
    env["ocr"] = ocr
    only_dirs = args.font_dir
    if env_flag("G04_RESTRICT_FONTS") and not only_dirs:
        only_dirs = [d for d in [os.environ.get("G04_FONT_DIR", "")] if d]
    entries = discover_fonts(only_dirs=only_dirs)
    from g04lib import FontBook
    book = FontBook(entries)
    env["fonts"] = book.summary()
    env["font_dirs_scanned"] = only_dirs if only_dirs else "system_default"
    env["image_generation"] = {
        "detected_by_script": False,
        "note": "脚本无法探测生图工具；是否使用生图模型由 Agent 依据 capability_scope.json 与实际可用工具决定",
    }
    write_json(work / "env.json", env)
    write_json(work / "font_index.json", [e.to_dict() for e in entries])
    log.info("fonts=%d cjk=%d ocr=%s" % (len(entries), env["fonts"]["cjk_capable_total"],
                                          ocr.get("engine")))

    # 原图信息
    img_path = input_dir / "original.png"
    image_meta = None
    if img_path.exists():
        try:
            from g04img import load_image, image_info
            img = load_image(img_path)
            image_meta = image_info(img, img_path)
            image_meta["sha256"] = sha256_file(img_path)
        except Exception as exc:
            log.error("cannot open original.png: %s" % exc)
            image_meta = {"error": str(exc)}

    report = {
        "case_id": case_id,
        "generated_at": now_iso(),
        "case_title": case.get("title"),
        "input_dir": str(input_dir),
        "inputs": inputs,
        "inputs_verified": inputs_ok,
        "output_contract": case.get("output_contract", {}),
        "output_root": case.get("output_root", str(output)),
        "image": image_meta,
        "task_md_bytes": len(task_text.encode("utf-8")),
        "has_terms": terms_norm is not None,
        "font_rules_recognized": not font_norm.get("empty", False),
        "image_model_policy": cap_norm.get("image_model", {}).get("state"),
    }
    write_json(work / "inspect_report.json", report)

    # 最小 result.json（status=partial）
    contract = case.get("output_contract", {}) or {}
    result = {
        "schema": SCHEMA_RESULT,
        "case_id": case_id,
        "status": "partial",
        "generated_at": now_iso(),
        "stage": "inspect_inputs",
        "note": "仅完成输入检查与环境探测，figure.png 与 labels_check.json 尚未生成",
        "output_contract": contract,
        "outputs_present": {k: False for k in contract.keys()},
    }
    for key, spec in contract.items():
        if isinstance(spec, dict) and spec.get("type") == "path":
            result[key] = spec.get("value")
    write_json(output / "result.json", result)
    log.info("inspect done; inputs_verified=%s" % inputs_ok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
