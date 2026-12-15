# -*- coding: utf-8 -*-
"""步骤 5：写最终 result.json，并逐字段核对 output_contract。

用法：
    python write_result.py --input /input --work /app/work --output /app/output

result.json 字段：
    case_id、output_contract 规定的全部字段（值与 case.json 声明完全一致）、
    status、sources、uncertainty、change_records、generation、outputs。
status 取值：
    completed —— 全部标签已渲染并核对通过，且非目标区域逐像素未变；
    partial   —— 有未解决项或未核对项，但 figure.png 已生成；
    failed    —— figure.png 未生成。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from g04lib import (Logger, SCHEMA_RESULT, ensure_dir, now_iso, read_json,  # noqa: E402
                    sha256_file, write_json)


def main(argv=None):
    ap = argparse.ArgumentParser(description="G04 步骤5：写 result.json")
    ap.add_argument("--input", default="/input")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--output", default="/app/output")
    ap.add_argument("--case", default=None)
    ap.add_argument("--image-model-used", default=None,
                    help="若确实调用了生图模型，填写实际调用方式；否则留空表示未使用")
    args = ap.parse_args(argv)

    input_dir = Path(args.input)
    work = Path(args.work)
    output = Path(args.output)
    ensure_dir(output)
    log = Logger(work, "write_result")

    case_path = Path(args.case) if args.case else (input_dir / "case.json")
    case = read_json(case_path, default={}) or {}
    case_id = case.get("case_id", "UNKNOWN")
    contract = case.get("output_contract", {}) or {}

    check = read_json(output / "labels_check.json", default={}) or {}
    apply_report = read_json(work / "apply_report.json", default={}) or {}
    plan = read_json(work / "labels.json", default={}) or {}
    env = read_json(work / "env.json", default={}) or {}
    cap = read_json(work / "capability_scope.normalized.json", default={}) or {}

    outputs = {}
    missing = []
    for key, spec in contract.items():
        if not isinstance(spec, dict) or spec.get("type") != "path":
            continue
        rel = spec.get("value")
        p = output / str(rel)
        rec = {"contract_value": rel, "path": str(p), "exists": p.exists()}
        if p.exists():
            rec["bytes"] = p.stat().st_size
            rec["sha256"] = sha256_file(p)
        else:
            missing.append(key)
        outputs[key] = rec

    summary = check.get("summary", {}) or {}
    non_target = check.get("non_target_region", {}) or {}
    figure_exists = (output / "figure.png").exists()

    status = "failed"
    if figure_exists:
        status = "partial"
        if summary.get("all_pass") and not missing:
            status = "completed"

    uncertainty = []
    for u in check.get("unresolved", []) or []:
        uncertainty.append("未解决：%s（%s）" % (u.get("id"), u.get("reason")))
    if not check:
        uncertainty.append("labels_check.json 缺失或不可读，标签核对未完成")
    if not non_target.get("checked"):
        uncertainty.append("非目标区域像素核对未执行")
    elif not non_target.get("pass"):
        uncertainty.append("非目标区域存在 %s 个变化像素" % non_target.get("changed_outside_targets"))
    ver = check.get("verification", {}) or {}
    if not ver.get("ocr_available"):
        uncertainty.append("运行环境没有可用 OCR，标签核对只做了程序化模板回读（未做独立 OCR 回读）")
    for lb in apply_report.get("labels", []) or []:
        if lb.get("font_substituted"):
            fu = lb.get("font_used") or {}
            uncertainty.append("%s 实际使用字体 %s 与 font_rules 要求的字体不一致（替代字体）" % (
                lb.get("id"), fu.get("family")))
        if lb.get("missing_glyphs"):
            uncertainty.append("%s 存在缺字形字符：%s" % (lb.get("id"), lb.get("missing_glyphs")))
    if env.get("fonts", {}).get("cjk_capable_total", 0) == 0:
        uncertainty.append("运行环境没有可用的中文字体")
    for key in missing:
        uncertainty.append("output_contract 要求的输出文件缺失：%s" % key)

    change_records = []
    for lb in apply_report.get("labels", []) or []:
        change_records.append({
            "element": "label:%s" % lb.get("id"),
            "location": lb.get("render_box") or (lb.get("erase") or {}).get("rect"),
            "before": lb.get("old_text", ""),
            "after": lb.get("new_text", "") if lb.get("action") != "delete" else "",
            "action": lb.get("action"),
            "basis": "task.md / terms.json 给定的准确文本",
            "applied": bool(lb.get("rendered")),
            "strategy": lb.get("strategy"),
            "font": (lb.get("font_used") or {}).get("family"),
            "font_size_px": lb.get("font_size_px"),
        })

    sources = [
        {"path": str(input_dir / "task.md"), "use": "任务要求、替换文本、位置线索、语言版本"},
        {"path": str(input_dir / "original.png"), "use": "原图（唯一底图）"},
        {"path": str(input_dir / "font_rules.json"), "use": "字体要求"},
        {"path": str(input_dir / "capability_scope.json"), "use": "能力范围与生图模型策略"},
    ]
    if (input_dir / "terms.json").exists():
        sources.append({"path": str(input_dir / "terms.json"), "use": "已确认的中英词表"})

    img_model_state = ((cap.get("image_model") or {}).get("state")) if isinstance(cap, dict) else None
    generation = {
        "method": "programmatic_text_rendering",
        "text_rendered_by": "Pillow ImageDraw（字体来自运行环境字体库）",
        "erase_method": "局部墨迹检测 + 背景扩散填充（仅在目标包围盒内）",
        "image_model_used": bool(args.image_model_used),
        "image_model_detail": args.image_model_used or "未调用生图模型：文字全部由程序渲染，"
                                                          "擦除与合成在本地完成",
        "capability_scope_image_model": img_model_state,
        "external_network": False,
    }

    result = {
        "schema": SCHEMA_RESULT,
        "case_id": case_id,
        "status": status,
        "generated_at": now_iso(),
        "output_contract": contract,
        "outputs": outputs,
        "summary": summary,
        "non_target_region": non_target,
        "language_version": check.get("language_version", {}),
        "sources": sources,
        "uncertainty": uncertainty,
        "change_records": change_records,
        "generation": generation,
        "environment": {
            "python": env.get("python"),
            "numpy": env.get("numpy"),
            "pillow": env.get("pillow"),
            "matplotlib": env.get("matplotlib"),
            "ocr": env.get("ocr"),
            "fonts_total": (env.get("fonts") or {}).get("count"),
            "cjk_fonts": (env.get("fonts") or {}).get("cjk_capable_total"),
        },
        "skill": {"name": "g04-text-fix-bilingual-typeset", "entry": "SKILL.md"},
    }
    for key, spec in contract.items():
        if isinstance(spec, dict) and spec.get("type") == "path":
            result[key] = spec.get("value")

    write_json(output / "result.json", result)
    log.info("result.json written: case_id=%s status=%s missing=%s" % (
        case_id, status, ",".join(missing) or "none"))
    return 0 if status != "failed" else 4


if __name__ == "__main__":
    raise SystemExit(main())
