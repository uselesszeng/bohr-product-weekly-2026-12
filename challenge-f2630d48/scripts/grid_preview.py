# -*- coding: utf-8 -*-
"""辅助工具：输出带坐标网格的预览图与局部放大图，供 Agent 在缺少 OCR/模板匹配失败时人工读坐标。

用法：
    python grid_preview.py --image /input/original.png --work /app/work \
        --grid 200 --crop 1200,300,1800,500

产物：
    <work>/preview_grid.png   整图缩小 + 坐标网格（网格线旁标注原始像素坐标）
    <work>/preview_crop_<n>.png  指定区域的 1:1 或放大图（同样带网格）
注意：只有当 Agent 确实能查看图片时才使用本工具；不能用它凭空猜坐标。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw  # noqa: E402

from g04lib import Logger, ensure_dir, write_json  # noqa: E402


def draw_grid(img, step, scale=1.0, origin=(0, 0)):
    """在图上画网格并标注原始坐标。img 为已缩放的 PIL 图。"""
    out = img.convert("RGB")
    draw = ImageDraw.Draw(out)
    w, h = out.size
    ox, oy = origin
    x = (int(ox // step) + 1) * step
    while x < ox + w / scale:
        px = int(round((x - ox) * scale))
        if 0 <= px < w:
            draw.line([(px, 0), (px, h)], fill=(255, 0, 0), width=1)
            draw.text((px + 2, 2), str(x), fill=(255, 0, 0))
        x += step
    y = (int(oy // step) + 1) * step
    while y < oy + h / scale:
        py = int(round((y - oy) * scale))
        if 0 <= py < h:
            draw.line([(0, py), (w, py)], fill=(0, 0, 255), width=1)
            draw.text((2, py + 2), str(y), fill=(0, 0, 255))
        y += step
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="G04 辅助：带坐标网格的预览图")
    ap.add_argument("--image", default="/input/original.png")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--grid", type=int, default=200, help="网格间距（原始像素）")
    ap.add_argument("--max-side", type=int, default=1600, help="预览图最长边")
    ap.add_argument("--crop", action="append", default=[],
                    help="x0,y0,x1,y1（原始像素），可重复")
    ap.add_argument("--crop-zoom", type=float, default=2.0)
    args = ap.parse_args(argv)

    work = Path(args.work)
    ensure_dir(work)
    log = Logger(work, "grid_preview")
    img = Image.open(args.image)
    img.load()
    W, H = img.size
    scale = min(1.0, args.max_side / float(max(W, H)))
    small = img.resize((max(1, int(W * scale)), max(1, int(H * scale))), Image.LANCZOS)
    grid_img = draw_grid(small, args.grid, scale=scale)
    out_path = work / "preview_grid.png"
    grid_img.save(out_path)
    log.info("preview_grid.png scale=%.3f grid=%d" % (scale, args.grid))

    crops = []
    for i, spec in enumerate(args.crop):
        try:
            x0, y0, x1, y1 = [int(v) for v in spec.split(",")]
        except Exception:
            log.warn("bad crop spec: %s" % spec)
            continue
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        sub = img.crop((x0, y0, x1, y1))
        if args.crop_zoom != 1.0:
            sub = sub.resize((int(sub.size[0] * args.crop_zoom), int(sub.size[1] * args.crop_zoom)),
                             Image.LANCZOS)
        g = draw_grid(sub, max(20, args.grid // 4), scale=args.crop_zoom, origin=(x0, y0))
        p = work / ("preview_crop_%d.png" % (i + 1))
        g.save(p)
        crops.append({"path": str(p), "box": [x0, y0, x1, y1], "zoom": args.crop_zoom})
        log.info("crop %s box=%s" % (p.name, [x0, y0, x1, y1]))

    write_json(work / "preview_index.json", {
        "image": str(args.image), "width": W, "height": H,
        "preview": str(out_path), "preview_scale": scale, "grid_step": args.grid,
        "crops": crops,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
