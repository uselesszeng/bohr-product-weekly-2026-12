# -*- coding: utf-8 -*-
"""G04 图像层工具：金字塔、归一化互相关模板匹配、OCR 探测、背景估计与擦除。

依赖：numpy + Pillow（OpenCV / scipy / pytesseract 均为可选，缺失时自动降级）。
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from shutil import which

import numpy as np
from PIL import Image

from g04lib import (Logger, env_flag, font_has_char, open_font, render_text_mask)

# ---------------------------------------------------------------- 图像读写


def load_image(path):
    img = Image.open(path)
    img.load()
    return img


def image_info(img, path=None):
    info = {
        "width": img.size[0], "height": img.size[1], "mode": img.mode,
        "format": img.format,
        "dpi": list(img.info.get("dpi")) if img.info.get("dpi") else None,
        "has_icc": bool(img.info.get("icc_profile")),
    }
    if path and Path(path).exists():
        info["bytes"] = Path(path).stat().st_size
    return info


def to_rgb_array(img):
    """转成 (H,W,3) uint8。返回 (数组, 转换说明)。"""
    note = None
    if img.mode == "RGB":
        return np.asarray(img).copy(), None
    if img.mode in ("RGBA", "LA", "P", "L", "I;16", "I", "F", "CMYK"):
        if img.mode == "P":
            note = "palette_image_converted_to_rgb"
        elif img.mode in ("I;16", "I", "F"):
            note = "high_bitdepth_image_converted_to_8bit"
        else:
            note = "mode_%s_converted_to_rgb" % img.mode
        return np.asarray(img.convert("RGB")).copy(), note
    return np.asarray(img.convert("RGB")).copy(), "mode_%s_converted_to_rgb" % img.mode


def to_gray(rgb):
    arr = rgb.astype(np.float32)
    return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)


def save_png(arr_or_img, path, dpi=None, icc=None):
    if isinstance(arr_or_img, np.ndarray):
        img = Image.fromarray(arr_or_img)
    else:
        img = arr_or_img
    params = {}
    if dpi:
        params["dpi"] = tuple(int(round(d)) for d in dpi)
    if icc:
        params["icc_profile"] = icc
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", **params)
    return str(path)


def diff_mask(orig_rgb, out_rgb):
    """逐像素比较，返回 (changed bool 掩码, 变化像素数)。"""
    if orig_rgb.shape != out_rgb.shape:
        return None, -1
    changed = np.any(orig_rgb != out_rgb, axis=2)
    return changed, int(changed.sum())


# ---------------------------------------------------------------- 金字塔与互相关


def downsample2(g):
    h, w = g.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    if h2 == 0 or w2 == 0:
        return g
    return g[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3)).astype(np.float32)


def build_pyramid(gray, max_area=2_500_000, min_levels=3):
    """返回 [(level_gray, scale), ...]，由细到粗；最细一层面积不超过 max_area。"""
    levels = [(gray, 1.0)]
    g, sc = gray, 1.0
    for _ in range(6):
        if min(g.shape) < 96:
            break
        g = downsample2(g)
        sc *= 0.5
        levels.append((g, sc))
    while len(levels) > min_levels and levels[0][0].shape[0] * levels[0][0].shape[1] > max_area:
        levels.pop(0)
    return levels


def next_fast_len(n):
    """返回 >= n 的最小 2^a*3^b*5^c。"""
    n = int(max(1, n))
    limit = 2 * n + 16
    best = None
    a = 1
    while a <= limit:
        b = a
        while b <= limit:
            c = b
            while c <= limit:
                if c >= n and (best is None or c < best):
                    best = c
                c *= 5
            b *= 3
        a *= 2
    return best if best else n


def box_sum(a, h, w):
    """所有 h×w 窗口的和，返回 (H-h+1, W-w+1)。"""
    H, W = a.shape
    c = np.zeros((H + 1, W + 1), dtype=np.float64)
    c[1:, 1:] = np.cumsum(np.cumsum(a.astype(np.float64), axis=0), axis=1)
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def _integral(a):
    c = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    c[1:, 1:] = np.cumsum(np.cumsum(a.astype(np.float64), axis=0), axis=1)
    return c


def _box_from_integral(c, h, w):
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


class MatchLevel:
    """某一层图像的匹配器：图像 FFT 与积分图只算一次，供所有模板复用。

    模板尺寸不同会导致 FFT 尺寸不同，这里统一按 max_tpl 预留，保证缓存命中。
    """

    def __init__(self, img, max_tpl=96):
        self.img = np.ascontiguousarray(img.astype(np.float32))
        self.H, self.W = self.img.shape
        self.max_tpl = int(max_tpl)
        self.FH = next_fast_len(self.H + self.max_tpl)
        self.FW = next_fast_len(self.W + self.max_tpl)
        self._fi = None
        self._c1 = None
        self._c2 = None
        self.gvar = float(np.var(self.img)) if self.img.size else 1.0

    def _prepare(self):
        if self._fi is None:
            self._fi = np.fft.rfft2(self.img, s=(self.FH, self.FW))
            self._c1 = _integral(self.img)
            self._c2 = _integral(self.img * self.img)

    def ncc(self, tpl):
        h, w = tpl.shape
        if h > self.H or w > self.W or h < 2 or w < 2:
            return None
        if h > self.max_tpl or w > self.max_tpl:
            return ncc_map(self.img, tpl)
        self._prepare()
        t = tpl.astype(np.float64)
        n = float(h * w)
        sum_t = t.sum()
        sum_t2 = float((t * t).sum())
        var_t = sum_t2 - sum_t * sum_t / n
        if var_t <= 1e-9:
            return None
        ft = np.fft.rfft2(tpl[::-1, ::-1].astype(np.float32), s=(self.FH, self.FW))
        conv = np.fft.irfft2(self._fi * ft, s=(self.FH, self.FW))
        corr = conv[h - 1:self.H, w - 1:self.W]
        s1 = _box_from_integral(self._c1, h, w)
        s2 = _box_from_integral(self._c2, h, w)
        num = corr - s1 * (sum_t / n)
        var_i = s2 - s1 * s1 / n
        floor = max(1e-6, 1e-4 * self.gvar)
        var_i = np.maximum(var_i, floor)
        den = np.sqrt(var_i * var_t)
        return np.clip(np.abs(num / den), 0.0, 1.0).astype(np.float32)


def ncc_map(img, tpl, absolute=True):
    """归一化互相关（valid 模式），返回 (H-h+1, W-w+1) 的得分图。

    absolute=True 时返回 |NCC|：模板是「墨迹=1、背景=0」，而原图可能是深色字浅底，
    也可能是浅色字深底，取绝对值才能同时覆盖两种极性。
    图像局部方差过小（纯色背景）时把方差下限抬高，避免 0/0 放大数值噪声。
    """
    H, W = img.shape
    h, w = tpl.shape
    if h > H or w > W or h < 2 or w < 2:
        return None
    FH = next_fast_len(H + h - 1)
    FW = next_fast_len(W + w - 1)
    t = tpl.astype(np.float64)
    n = float(h * w)
    sum_t = t.sum()
    sum_t2 = float((t * t).sum())
    var_t = sum_t2 - sum_t * sum_t / n
    if var_t <= 1e-9:
        return None
    fi = np.fft.rfft2(img.astype(np.float32), s=(FH, FW))
    ft = np.fft.rfft2(tpl[::-1, ::-1].astype(np.float32), s=(FH, FW))
    conv = np.fft.irfft2(fi * ft, s=(FH, FW))
    corr = conv[h - 1:H, w - 1:W]
    s1 = box_sum(img, h, w)
    s2 = box_sum(img * img, h, w)
    num = corr - s1 * (sum_t / n)
    var_i = s2 - s1 * s1 / n
    gvar = float(np.var(img)) if img.size else 1.0
    floor = max(1e-6, 1e-4 * gvar)
    var_i = np.maximum(var_i, floor)
    den = np.sqrt(var_i * var_t)
    out = np.clip(num / den, -1.0, 1.0).astype(np.float32)
    return np.abs(out) if absolute else out


def top_peaks(score_map, tpl_h, tpl_w, n=3, min_score=0.0):
    """取前 n 个互相不重叠的峰值。返回 [(score, y, x), ...]。"""
    out = []
    m = score_map.copy()
    for _ in range(n):
        if m.size == 0:
            break
        idx = int(np.argmax(m))
        score = float(m.flat[idx])
        if score < min_score:
            break
        y, x = divmod(idx, m.shape[1])
        out.append((score, y, x))
        y0, y1 = max(0, y - tpl_h // 2), min(m.shape[0], y + tpl_h // 2 + 1)
        x0, x1 = max(0, x - tpl_w // 2), min(m.shape[1], x + tpl_w // 2 + 1)
        m[y0:y1, x0:x1] = -1.0
    return out


def render_template(text, entry, size_px, rotation=0, fallbacks=None,
                    line_spacing=1.25, align="center"):
    """把文字渲染成灰度模板（0..1 float32，紧致墨迹）。

    fallbacks 非 None 时按「逐字回退 + 上下标回退」渲染，与 apply_labels 的实际渲染保持一致；
    fallbacks 为 None 时按普通方式渲染（用于在原图里定位旧文字）。
    支持多行文本（\\n），几何规则与 layout_text 一致。
    """
    mask = None
    try:
        from g04lib import render_text_block_mask
        mask = render_text_block_mask(text, entry, list(fallbacks or []), size_px,
                                      line_spacing=line_spacing, align=align,
                                      allow_sub_sup=(fallbacks is not None))
    except Exception:
        mask = None
    if mask is None:
        try:
            font = open_font(entry, size_px)
        except Exception:
            return None
        mask, _ = render_text_mask(str(text).split("\n")[0], font)
        if mask is None:
            return None
    arr = mask.astype(np.float32) / 255.0
    if rotation == 90:
        arr = np.rot90(arr, 1)
    elif rotation == 270:
        arr = np.rot90(arr, 3)
    elif rotation == 180:
        arr = np.rot90(arr, 2)
    elif rotation:
        img = Image.fromarray((arr * 255).astype(np.uint8))
        img = img.rotate(rotation, resample=Image.BICUBIC, expand=True)
        arr = np.asarray(img).astype(np.float32) / 255.0
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return None
    return np.ascontiguousarray(arr)


def estimate_size_prior(gray):
    """用笔画平均游程粗估字号（仅用于安排搜索顺序，不作为结论）。"""
    bg = float(np.median(gray))
    ink = np.abs(gray - bg) > 40.0
    total = float(ink.sum())
    if total < 50:
        return None
    d_h = np.diff(ink.astype(np.int8), axis=1)
    d_v = np.diff(ink.astype(np.int8), axis=0)
    starts_h = float((d_h == 1).sum())
    starts_v = float((d_v == 1).sum())
    runs = []
    if starts_h > 0:
        runs.append(total / starts_h)
    if starts_v > 0:
        runs.append(total / starts_v)
    if not runs:
        return None
    stroke = max(1.0, min(runs))
    return float(min(220.0, max(10.0, 11.0 * stroke)))


def pick_level(size_px, levels, max_tpl=40.0):
    """选最细的一层，使模板高度不超过 max_tpl（模板越大，匹配越稳）。"""
    for i, (_, sc) in enumerate(levels):
        if size_px * sc <= max_tpl:
            return i
    return len(levels) - 1


def find_text(levels, text, font_entries, full_gray=None, size_min=10.0, size_max=220.0,
              size_step=1.07, rotations=(0,), max_candidates=5, time_budget=150.0,
              min_score=0.45, size_prior=None, early_exit=0.99, log=None,
              refine=True, matchers=None, probe_width=48):
    """在图像金字塔上做多尺度模板匹配，返回候选列表。

    两段式：
      粗定位 —— 用「截断探针」（只取文字左侧 probe_width 像素）配合几何字号步长。
                长文本对字号极其敏感（1% 的字号误差会让末尾字形错位几个像素），
                截断后容差大得多，粗定位更稳。
      细化   —— 在候选位置附近用完整文字、逐像素字号扫描，得到精确字号与包围盒。
    每个候选：{bbox, score, size, font, rotation, level, refined}
    matchers 可传入预先构造好的 MatchLevel 列表（多次调用时复用 FFT 缓存）。
    """
    if not font_entries or not text:
        return []
    if matchers is None:
        matchers = [MatchLevel(lvl) for lvl, _sc in levels]
    sizes = []
    s = float(size_min)
    while s <= size_max + 1e-6:
        sizes.append(s)
        s *= size_step
    if size_prior and size_prior > 0:
        sizes.sort(key=lambda v: abs(math.log(v / size_prior)))

    cands = []
    t0 = time.time()
    stopped = False
    early_done = False
    usable_fonts = []
    for fe in font_entries:
        try:
            from g04lib import effective_missing
            if effective_missing(fe, text):
                continue  # 缺字形时模板是豆腐块，会产生假匹配，直接跳过
        except Exception:
            pass
        usable_fonts.append(fe)
    if not usable_fonts:
        return []
    for rot in rotations:
        for fe in usable_fonts:
            font_cands = []
            for size in sizes:
                if time.time() - t0 > time_budget:
                    stopped = True
                    break
                k = pick_level(size, levels)
                lvl, sc = levels[k]
                tpl = render_template(text, fe, size * sc, rot)
                if tpl is None:
                    continue
                probe = tpl
                if probe_width and tpl.shape[1] > probe_width:
                    probe = np.ascontiguousarray(tpl[:, :probe_width])
                m = matchers[k].ncc(probe)
                if m is None:
                    continue
                for score, y, x in top_peaks(m, probe.shape[0], probe.shape[1], n=3,
                                             min_score=min_score):
                    font_cands.append({
                        "bbox": [int(x / sc), int(y / sc),
                                 int((x + probe.shape[1]) / sc), int((y + probe.shape[0]) / sc)],
                        "score": round(float(score), 4),
                        "size": float(size),
                        "font": fe.to_dict(),
                        "rotation": int(rot),
                        "level": int(k),
                        "refined": False,
                        "probe": True,
                    })
            cands.extend(font_cands)
            # 该字体的最佳探针先细化一次：命中即可停止尝试其它字体
            if refine and full_gray is not None and font_cands:
                top = max(font_cands, key=lambda c: c["score"])
                r = refine_candidate(full_gray, text, top)
                if r is not None:
                    top.update(r)
                    if r["score"] >= 0.90:
                        early_done = True
                        break
            if stopped:
                break
        if stopped or early_done:
            break
    if log and stopped:
        log.warn("template search hit time budget: %.1fs" % time_budget)

    cands.sort(key=lambda c: -c["score"])
    kept = []
    for c in cands:
        if len(kept) >= max_candidates * 4:
            break
        if all(_iou(c["bbox"], k["bbox"]) < 0.35 for k in kept):
            kept.append(c)

    if refine and full_gray is not None:
        for c in kept:
            if c.get("refined"):
                continue
            r = refine_candidate(full_gray, text, c)
            if r is not None:
                c.update(r)
        kept.sort(key=lambda c: -c["score"])
    # 细化后同一位置可能留下多个候选，再按 IoU 去一次重
    final = []
    for c in kept:
        if all(_iou(c["bbox"], k["bbox"]) < 0.5 for k in final):
            final.append(c)
    return final[:max_candidates]


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(ua) if ua > 0 else 0.0


def refine_candidate(full_gray, text, cand, size_lo=0.82, size_hi=1.22, step_px=1.0):
    """在全分辨率窗口内用完整文字细化字号与位置。

    粗定位给的是探针框（只有文字左侧一小段），所以窗口要向右多留一些空间，
    字号在 [size*0.82, size*1.22] 内按约 1 像素步长扫描。
    """
    H, W = full_gray.shape
    x0, y0, x1, y1 = cand["bbox"]
    size = float(cand["size"])
    rot = int(cand.get("rotation", 0) or 0)
    fe = _EntryShim(cand["font"])
    # 先按最大字号估一次文字宽度，决定窗口右边界
    tpl_max = render_template(text, fe, size * size_hi, rot)
    need_w = tpl_max.shape[1] if tpl_max is not None else (x1 - x0)
    need_h = tpl_max.shape[0] if tpl_max is not None else (y1 - y0)
    if rot in (90, 270):
        need_w, need_h = need_h, need_w
    margin = int(max(10, round(size * 0.8)))
    wx0 = max(0, x0 - margin)
    wy0 = max(0, y0 - margin)
    wx1 = min(W, x0 + need_w + margin)
    wy1 = min(H, y0 + need_h + margin)
    if wx1 - wx0 < 8 or wy1 - wy0 < 8:
        return None
    win = full_gray[wy0:wy1, wx0:wx1]
    best = None
    sz = max(4.0, size * size_lo)
    top = size * size_hi
    while sz <= top + 1e-6:
        tpl = render_template(text, fe, sz, rot)
        if tpl is not None:
            m = ncc_map(win, tpl)
            if m is not None and m.size:
                idx = int(np.argmax(m))
                score = float(m.flat[idx])
                if best is None or score > best["score"]:
                    yy, xx = divmod(idx, m.shape[1])
                    best = {"score": round(score, 4), "size": float(sz),
                            "bbox": [int(wx0 + xx), int(wy0 + yy),
                                     int(wx0 + xx + tpl.shape[1]),
                                     int(wy0 + yy + tpl.shape[0])]}
        sz += max(step_px, sz * 0.012)
    if best is None:
        return None
    return {"bbox": best["bbox"], "score": best["score"], "size": best["size"],
            "refined": True}


class _EntryShim:
    """把 dict 形式的字体条目包装成 FontEntry 兼容对象。"""

    def __init__(self, d):
        self.path = d["path"]
        self.index = int(d.get("index", 0))
        self.family = d.get("family", "")
        self.style = d.get("style", "")
        self.weight = d.get("weight")
        self.source = d.get("source", "")

    def key(self):
        return (self.path, self.index)

    def to_dict(self):
        return {"path": self.path, "index": self.index, "family": self.family,
                "style": self.style, "weight": self.weight, "source": self.source}


# ---------------------------------------------------------------- 背景估计与擦除


def _min_filter(a, k):
    out = a.copy()
    for _ in range(k):
        t = out.copy()
        t[1:, :] = np.minimum(t[1:, :], out[:-1, :])
        t[:-1, :] = np.minimum(t[:-1, :], out[1:, :])
        t[:, 1:] = np.minimum(t[:, 1:], out[:, :-1])
        t[:, :-1] = np.minimum(t[:, :-1], out[:, 1:])
        out = t
    return out


def _max_filter(a, k):
    out = a.copy()
    for _ in range(k):
        t = out.copy()
        t[1:, :] = np.maximum(t[1:, :], out[:-1, :])
        t[:-1, :] = np.maximum(t[:-1, :], out[1:, :])
        t[:, 1:] = np.maximum(t[:, 1:], out[:, :-1])
        t[:, :-1] = np.maximum(t[:, :-1], out[:, 1:])
        out = t
    return out


def estimate_bg_and_ink(region, thr=18.0, k=None):
    """在矩形区域内估计背景与墨迹掩码。

    用开运算（去暗细笔画）与闭运算（去亮细笔画）各估一次背景，取墨迹面积较小者。
    """
    reg = region.astype(np.float32)
    h, w = reg.shape[:2]
    if k is None:
        k = int(max(2, min(12, round(min(h, w) / 6))))
    opened = _max_filter(_min_filter(reg, k), k)
    closed = _min_filter(_max_filter(reg, k), k)
    d_open = np.abs(reg - opened).max(axis=2)
    d_close = np.abs(reg - closed).max(axis=2)
    if int((d_open > thr).sum()) <= int((d_close > thr).sum()):
        bg, dist = opened, d_open
        mode = "opening"
    else:
        bg, dist = closed, d_close
        mode = "closing"
    ink = dist > thr
    return bg, ink, mode


def dilate_mask(mask, n=1):
    out = mask.copy()
    for _ in range(n):
        t = out.copy()
        t[1:, :] |= out[:-1, :]
        t[:-1, :] |= out[1:, :]
        t[:, 1:] |= out[:, :-1]
        t[:, :-1] |= out[:, 1:]
        out = t
    return out


def label_components(mask):
    """8 连通域标记。返回 (labels, [ {id,bbox,area,touches_border} ])。"""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    comps = []
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        labels[y0, x0] = cur
        pix = []
        while stack:
            y, x = stack.pop()
            pix.append((y, x))
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if nx < 0 or nx >= w:
                        continue
                    if mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = cur
                        stack.append((ny, nx))
        arr = np.array(pix)
        bx0, by0 = int(arr[:, 1].min()), int(arr[:, 0].min())
        bx1, by1 = int(arr[:, 1].max()) + 1, int(arr[:, 0].max()) + 1
        comps.append({"id": cur, "bbox": [bx0, by0, bx1, by1], "area": len(pix),
                      "touches_border": bool(bx0 == 0 or by0 == 0 or bx1 == w or by1 == h)})
    return labels, comps


def diffuse_fill(region, valid):
    """用已知背景像素向未知像素扩散填充（保留渐变）。"""
    out = region.astype(np.float32).copy()
    known = valid.copy()
    h, w = known.shape
    for _ in range(h + w + 8):
        if known.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sv = np.roll(known, (dy, dx), axis=(0, 1))
            sc = np.roll(out, (dy, dx), axis=(0, 1))
            if dy == 1:
                sv[0, :] = False
            elif dy == -1:
                sv[-1, :] = False
            if dx == 1:
                sv[:, 0] = False
            elif dx == -1:
                sv[:, -1] = False
            acc += sc * sv[..., None]
            cnt += sv
        newly = (~known) & (cnt > 0)
        if not newly.any():
            break
        out[newly] = acc[newly] / cnt[newly][:, None]
        known |= newly
    if not known.all():
        fallback = np.median(region.reshape(-1, region.shape[-1]), axis=0)
        out[~known] = fallback
    return out


def erase_region(rgb, bbox, pad=4, thr=18.0, fill_mode="diffuse", protect_border=True,
                 max_component_h=None):
    """擦除 bbox 内的文字墨迹，返回 (新数组, 擦除掩码(全图 bool), 报告)。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
    report = {"rect": [x0, y0, x1, y1], "ink_pixels": 0, "kept_components": 0,
              "dropped_components": 0, "fill_mode": fill_mode, "bg_mode": None}
    mask_full = np.zeros((H, W), dtype=bool)
    if x1 - x0 < 2 or y1 - y0 < 2:
        report["error"] = "empty_rect"
        return rgb, mask_full, report
    region = rgb[y0:y1, x0:x1]
    bg, ink, mode = estimate_bg_and_ink(region, thr=thr)
    report["bg_mode"] = mode
    ink = dilate_mask(ink, 1)
    if protect_border and ink.any():
        labels, comps = label_components(ink)
        keep = np.zeros_like(ink)
        rh, rw = ink.shape
        for c in comps:
            ch = c["bbox"][3] - c["bbox"][1]
            cw = c["bbox"][2] - c["bbox"][0]
            ok = True
            if c["touches_border"]:
                ok = False
            if max_component_h and ch > max_component_h:
                ok = False
            if cw >= rw and rh > 8:
                ok = False
            if ok:
                keep |= (labels == c["id"])
                report["kept_components"] += 1
            else:
                report["dropped_components"] += 1
        ink = keep
    report["ink_pixels"] = int(ink.sum())
    if not ink.any():
        report["error"] = "no_ink_found"
        return rgb, mask_full, report

    out = rgb.copy()
    filled = None
    if fill_mode == "inpaint":
        try:
            import cv2
            src = np.ascontiguousarray(region)
            m8 = (ink.astype(np.uint8)) * 255
            filled = cv2.inpaint(src, m8, 3, cv2.INPAINT_TELEA).astype(np.float32)
        except Exception:
            filled = None
    if filled is None:
        filled = diffuse_fill(region, ~ink)
    new_region = region.astype(np.float32).copy()
    new_region[ink] = filled[ink]
    out[y0:y1, x0:x1] = np.clip(np.rint(new_region), 0, 255).astype(np.uint8)
    mask_full[y0:y1, x0:x1] = ink
    report["bg_color"] = [int(v) for v in np.median(filled[~ink], axis=0)] if (~ink).any() else None
    return out, mask_full, report


def measure_ink_bbox(rgb, bbox, thr=18.0, pad=6):
    """在 bbox 外扩 pad 的范围内求墨迹紧致包围盒（全图坐标）。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    region = rgb[y0:y1, x0:x1]
    _, ink, _ = estimate_bg_and_ink(region, thr=thr)
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return None
    return [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max()) + 1, int(y0 + ys.max()) + 1]


def dominant_ink_color(rgb, bbox, thr=18.0):
    """取 bbox 内墨迹像素的中位色（用于让新文字沿用原文字颜色）。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    region = rgb[y0:y1, x0:x1]
    _, ink, _ = estimate_bg_and_ink(region, thr=thr)
    if int(ink.sum()) < 4:
        return None
    pix = region[ink].astype(np.float32)
    return [int(v) for v in np.median(pix, axis=0)]


# ---------------------------------------------------------------- OCR（可选）


def probe_ocr():
    """探测可用 OCR 引擎。返回 {available, engine, reason, langs}。"""
    if env_flag("G04_DISABLE_OCR"):
        return {"available": False, "engine": None, "reason": "disabled_by_env",
                "langs": []}
    try:
        import pytesseract
        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            return {"available": False, "engine": None,
                    "reason": "tesseract_binary_missing: %s" % exc, "langs": []}
        try:
            langs = list(pytesseract.get_languages(config=""))
        except Exception:
            langs = []
        return {"available": True, "engine": "pytesseract", "reason": "ok", "langs": langs}
    except Exception as exc:
        pass
    for mod, engine in (("rapidocr_onnxruntime", "rapidocr"),
                        ("easyocr", "easyocr"), ("paddleocr", "paddleocr")):
        try:
            __import__(mod)
            return {"available": True, "engine": engine, "reason": "ok", "langs": []}
        except Exception:
            continue
    return {"available": False, "engine": None, "reason": "no_ocr_module", "langs": []}


def ocr_words(img, ocr_info, prefer_cjk=True):
    """对 PIL 图做 OCR，返回 [{text, bbox, conf}]（全图坐标）。"""
    if not ocr_info or not ocr_info.get("available"):
        return []
    engine = ocr_info.get("engine")
    try:
        if engine == "pytesseract":
            import pytesseract
            langs = ocr_info.get("langs") or []
            lang = "eng"
            if prefer_cjk and any(l.startswith("chi") for l in langs):
                lang = "chi_sim+eng" if "chi_sim" in langs else "eng"
            data = pytesseract.image_to_data(img, lang=lang,
                                             output_type=pytesseract.Output.DICT)
            out = []
            n = len(data.get("text", []))
            for i in range(n):
                txt = (data["text"][i] or "").strip()
                if not txt:
                    continue
                try:
                    conf = float(data["conf"][i])
                except Exception:
                    conf = -1.0
                x, y = int(data["left"][i]), int(data["top"][i])
                w, h = int(data["width"][i]), int(data["height"][i])
                out.append({"text": txt, "bbox": [x, y, x + w, y + h], "conf": conf,
                            "line": int(data.get("line_num", [0] * n)[i])})
            return out
        if engine == "rapidocr":
            from rapidocr_onnxruntime import RapidOCR
            ocr = RapidOCR()
            res, _ = ocr(np.asarray(img.convert("RGB")))
            out = []
            for item in res or []:
                box, txt, conf = item[0], item[1], item[2]
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                out.append({"text": txt, "bbox": [int(min(xs)), int(min(ys)),
                                                  int(max(xs)), int(max(ys))],
                            "conf": float(conf), "line": 0})
            return out
    except Exception:
        return []
    return []
