# -*- coding: utf-8 -*-
"""G04 共享工具库（基础层）。

职责：日志、JSON/文本读写、文本规范化、几何工具、字体发现与匹配、
带逐字回退的文字排版渲染。

依赖：Python 标准库 + numpy + Pillow（matplotlib、fontTools 为可选增强，缺失时降级）。
本文件不做任何图像匹配，匹配与擦除在 g04img.py。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCHEMA_LABELS = "g04-labels/1"
SCHEMA_CHECK = "g04-labels-check/1"
SCHEMA_RESULT = "g04-result/1"

# ---------------------------------------------------------------- 日志与读写


class Logger:
    """同时写日志文件（UTF-8，可含中文）与控制台（仅 ASCII，避免 Windows 控制台乱码）。"""

    def __init__(self, work_dir, name):
        self.name = name
        self.path = None
        self.t0 = time.time()
        if work_dir:
            d = Path(work_dir) / "logs"
            d.mkdir(parents=True, exist_ok=True)
            self.path = d / (name + ".log")

    def _write(self, level, msg):
        line = "[%s] %+7.2fs %-5s %s" % (self.name, time.time() - self.t0, level, msg)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        ascii_line = line.encode("ascii", "replace").decode("ascii")
        print(ascii_line, flush=True)

    def info(self, msg):
        self._write("INFO", msg)

    def warn(self, msg):
        self._write("WARN", msg)

    def error(self, msg):
        self._write("ERROR", msg)


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    except Exception:
        return default


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=False)
        fh.write("\n")
    return str(path)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return str(path)


def read_text(path, default=""):
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            return fh.read()
    except Exception:
        return default


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(path)


# ---------------------------------------------------------------- 文本规范化

_QUOTE_MAP = {
    "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
    "\u300c": '"', "\u300d": '"', "\u300e": '"', "\u300f": '"',
    "\uff02": '"', "\u2033": '"', "\u00b4": "'", "`": "'",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
    "\u2014": "-", "\u2015": "-", "\u2212": "-", "\uff0d": "-",
    "\u00b5": "\u03bc",  # 微符号与希腊字母 mu 视为同一字符
    "\u00a0": " ", "\u3000": " ", "\ufeff": "",
}
_WS_RE = re.compile(r"\s+")


def norm_compare(text, lower=False):
    """比较用规范化：去空白、统一引号/连字符/微符号；lower=True 时再转小写。"""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = "".join(_QUOTE_MAP.get(ch, ch) for ch in s)
    s = _WS_RE.sub("", s)
    if lower:
        s = s.lower()
    return s


def has_cjk(text):
    for ch in str(text):
        cp = ord(ch)
        if (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0xFF00 <= cp <= 0xFFEF) \
                or (0x3000 <= cp <= 0x303F) or (0x20000 <= cp <= 0x2FA1F):
            return True
    return False


def is_cjk_char(ch):
    cp = ord(ch)
    return (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0x20000 <= cp <= 0x2FA1F)


def squash_ws(text):
    return _WS_RE.sub(" ", str(text)).strip()


# ---------------------------------------------------------------- 几何工具


def clamp_bbox(bbox, width, height, pad=0):
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0 = max(0, min(width, x0 - pad))
    y0 = max(0, min(height, y0 - pad))
    x1 = max(0, min(width, x1 + pad))
    y1 = max(0, min(height, y1 + pad))
    if x1 <= x0:
        x1 = min(width, x0 + 1)
    if y1 <= y0:
        y1 = min(height, y0 + 1)
    return [x0, y0, x1, y1]


def bbox_w(b):
    return max(0, int(b[2]) - int(b[0]))


def bbox_h(b):
    return max(0, int(b[3]) - int(b[1]))


def bbox_area(b):
    return bbox_w(b) * bbox_h(b)


def bbox_iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = bbox_area(a) + bbox_area(b) - inter
    return inter / float(ua) if ua > 0 else 0.0


def bbox_union(boxes):
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def expand_bbox(b, dx, dy):
    return [b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy]


def overlap_area(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


# ---------------------------------------------------------------- 字体发现

FONT_EXTS = (".ttf", ".otf", ".ttc", ".otc")

FONT_DIRS_COMMON = [
    "/usr/share/fonts", "/usr/local/share/fonts", "/usr/share/truetype",
    "/usr/share/opentype", "/opt/fonts", "/opt/conda/fonts",
    str(Path.home() / ".fonts"), str(Path.home() / ".local/share/fonts"),
    "/Library/Fonts", "/System/Library/Fonts", str(Path.home() / "Library/Fonts"),
    "C:/Windows/Fonts", "C:/Windows/Fonts/truetype",
]

# 常见字体族别名：请求名 -> 可接受的替代名（按优先级）
FONT_ALIASES = {
    "arial": ["arial", "liberation sans", "arimo", "helvetica", "nimbus sans",
              "dejavu sans", "free sans", "noto sans"],
    "helvetica": ["helvetica", "arial", "liberation sans", "arimo", "nimbus sans",
                  "dejavu sans", "free sans"],
    "timesnewroman": ["times new roman", "liberation serif", "tinos", "nimbus roman",
                      "dejavu serif", "free serif", "noto serif"],
    "times": ["times new roman", "liberation serif", "tinos", "dejavu serif"],
    "calibri": ["calibri", "carlito", "dejavu sans", "liberation sans"],
    "verdana": ["verdana", "dejavu sans", "liberation sans"],
    "tahoma": ["tahoma", "dejavu sans", "liberation sans"],
    "couriernew": ["courier new", "liberation mono", "dejavu sans mono", "nimbus mono"],
    "dejavusans": ["dejavu sans"],
    "dejavuserif": ["dejavu serif"],
    "simsun": ["simsun", "nsimsun", "songti sc", "noto serif cjk sc", "source han serif sc",
               "stsong", "ar pl uming cn", "noto serif sc"],
    "宋体": ["simsun", "nsimsun", "songti sc", "noto serif cjk sc", "source han serif sc",
             "stsong", "ar pl uming cn", "noto serif sc"],
    "simhei": ["simhei", "heiti sc", "noto sans cjk sc", "source han sans sc",
               "microsoft yahei ui", "microsoft yahei", "pingfang sc", "wenquanyi zen hei",
               "droid sans fallback", "noto sans sc"],
    "黑体": ["simhei", "heiti sc", "noto sans cjk sc", "source han sans sc",
             "microsoft yahei ui", "microsoft yahei", "pingfang sc", "wenquanyi zen hei",
             "droid sans fallback", "noto sans sc"],
    "microsoftyahei": ["microsoft yahei ui", "microsoft yahei", "noto sans cjk sc",
                       "source han sans sc", "pingfang sc", "wenquanyi zen hei", "simhei"],
    "微软雅黑": ["microsoft yahei ui", "microsoft yahei", "noto sans cjk sc",
                 "source han sans sc", "pingfang sc", "wenquanyi zen hei", "simhei"],
    "kaiti": ["kaiti sc", "simkai", "ar pl ukai cn", "noto serif cjk sc"],
    "楷体": ["kaiti sc", "simkai", "ar pl ukai cn", "noto serif cjk sc"],
    "fangsong": ["fangsong", "stfangsong", "noto serif cjk sc"],
    "仿宋": ["fangsong", "stfangsong", "noto serif cjk sc"],
    "notosanscjk": ["noto sans cjk sc", "noto sans cjk tc", "noto sans cjk jp",
                    "source han sans sc", "noto sans sc"],
    "notoserifcjk": ["noto serif cjk sc", "noto serif cjk tc", "source han serif sc",
                     "noto serif sc"],
    "sourcehansans": ["source han sans sc", "noto sans cjk sc", "noto sans sc"],
    "sourcehanserif": ["source han serif sc", "noto serif cjk sc", "noto serif sc"],
    "sans-serif": ["dejavu sans", "liberation sans", "arial", "noto sans",
                   "noto sans cjk sc", "wenquanyi zen hei"],
    "serif": ["dejavu serif", "liberation serif", "times new roman", "noto serif",
              "noto serif cjk sc"],
    "monospace": ["dejavu sans mono", "liberation mono", "courier new"],
}

GENERIC_SANS = ["dejavu sans", "liberation sans", "arial", "noto sans",
                "noto sans cjk sc", "source han sans sc", "wenquanyi zen hei",
                "droid sans fallback", "microsoft yahei", "simhei", "pingfang sc"]
GENERIC_SERIF = ["dejavu serif", "liberation serif", "times new roman", "noto serif",
                 "noto serif cjk sc", "source han serif sc", "simsun", "songti sc"]

CJK_HINT_CHARS = "国中文字标签"


def _norm_family(name):
    return re.sub(r"[\s\-_]+", "", str(name or "")).lower()


class FontEntry:
    __slots__ = ("path", "index", "family", "style", "weight", "source")

    def __init__(self, path, index=0, family="", style="", weight=None, source=""):
        self.path = str(path)
        self.index = int(index)
        self.family = family or Path(path).stem
        self.style = style or ""
        self.weight = weight
        self.source = source

    def key(self):
        return (self.path, self.index)

    def to_dict(self):
        return {"path": self.path, "index": self.index, "family": self.family,
                "style": self.style, "weight": self.weight, "source": self.source}


_FONT_CACHE = {}


def open_font(entry, size_px):
    """按条目打开字体；.ttc/.otc 集合会按族名挑选 face。"""
    key = (entry.path, entry.index, int(round(size_px)))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    size = max(1, int(round(size_px)))
    font = None
    if Path(entry.path).suffix.lower() in (".ttc", ".otc"):
        want = _norm_family(entry.family)
        best = None
        for idx in range(0, 12):
            try:
                f = ImageFont.truetype(entry.path, size, index=idx)
            except Exception:
                break
            try:
                fam = _norm_family(f.getname()[0])
            except Exception:
                fam = ""
            if fam == want:
                best = f
                break
            if best is None:
                best = f
        font = best
    if font is None:
        font = ImageFont.truetype(entry.path, size)
    _FONT_CACHE[key] = font
    return font


def discover_fonts(extra_dirs=None, use_matplotlib=True, only_dirs=None):
    """枚举可用字体。返回 FontEntry 列表（按族名排序）。"""
    entries = {}
    dirs = list(only_dirs) if only_dirs else list(FONT_DIRS_COMMON)
    if extra_dirs:
        dirs.extend([str(d) for d in extra_dirs])

    if use_matplotlib and not only_dirs:
        try:
            from matplotlib import font_manager as fm
            for f in fm.fontManager.ttflist:
                p = str(f.fname)
                if not Path(p).exists():
                    continue
                entries[(p, 0)] = FontEntry(p, 0, f.name, f.style, f.weight, "matplotlib")
        except Exception:
            pass

    for d in dirs:
        dp = Path(d)
        if not dp.is_dir():
            continue
        for p in dp.rglob("*"):
            if p.suffix.lower() not in FONT_EXTS:
                continue
            key = (str(p), 0)
            if key in entries:
                continue
            fam, style = "", ""
            try:
                f = ImageFont.truetype(str(p), 16)
                fam, style = f.getname()
            except Exception:
                fam, style = p.stem, ""
            entries[key] = FontEntry(str(p), 0, fam, style, None, "scan")

    out = sorted(entries.values(), key=lambda e: (_norm_family(e.family), e.path))
    return out


def _cmap_of(entry):
    """返回字体的 cmap（codepoint 集合）；fontTools 不可用时返回 None。"""
    key = ("cmap", entry.path, entry.index)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    cmap = None
    try:
        from fontTools.ttLib import TTFont, TTCollection
        p = Path(entry.path)
        if p.suffix.lower() in (".ttc", ".otc"):
            col = TTCollection(str(p), lazy=True)
            fonts = list(col.fonts)
            idx = entry.index if 0 <= entry.index < len(fonts) else 0
            tt = fonts[idx]
        else:
            tt = TTFont(str(p), lazy=True, fontNumber=-1)
        cmap = set(tt.getBestCmap().keys())
    except Exception:
        cmap = None
    _FONT_CACHE[key] = cmap
    return cmap


def _notdef_ref(entry, size=48):
    key = ("notdef", entry.path, entry.index)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    ref = None
    try:
        f = open_font(entry, size)
        for ch in ("\uffff", "\U0010ffff", "\u0378"):
            try:
                m = f.getmask(ch, mode="L")
                ref = bytes(m)
                if ref and any(ref):
                    break
            except Exception:
                continue
    except Exception:
        ref = None
    _FONT_CACHE[key] = ref
    return ref


def font_has_char(entry, ch):
    """判断字体是否含某字符的字形。优先用 cmap，缺失时用位图比对 .notdef。"""
    if ch in (" ", "\t", "\u00a0"):
        return True
    cmap = _cmap_of(entry)
    if cmap is not None:
        return ord(ch) in cmap
    try:
        f = open_font(entry, 48)
        m = f.getmask(ch, mode="L")
        b = bytes(m)
        if not b or not any(b):
            return False
        ref = _notdef_ref(entry)
        if ref is not None and b == ref:
            return False
        return True
    except Exception:
        return False


def font_covers(entry, text):
    missing = [ch for ch in str(text) if not font_has_char(entry, ch)]
    return (len(missing) == 0), missing


def effective_missing(entry, text):
    """字体真正渲染不出来的字符（已考虑上下标回退：₅ 可以用缩小的 5 代替）。"""
    miss = []
    for ch in dict.fromkeys(str(text)):
        if ch in (" ", "\t", "\n"):
            continue
        if font_has_char(entry, ch):
            continue
        base = SUP_MAP.get(ch)
        if base and font_has_char(entry, base):
            continue
        miss.append(ch)
    return miss


class FontBook:
    """字体簿：发现、匹配、记录实际使用的字体。"""

    def __init__(self, entries):
        self.entries = list(entries)
        self.by_family = {}
        for e in self.entries:
            self.by_family.setdefault(_norm_family(e.family), []).append(e)
        self._resolve_cache = {}

    # -- 查找 -------------------------------------------------------------
    def lookup(self, family, bold=False, italic=False):
        key = _norm_family(family)
        cands = []
        names = [family]
        alias = FONT_ALIASES.get(key)
        if alias:
            names.extend(alias)
        for nm in names:
            k = _norm_family(nm)
            if k in self.by_family:
                cands.extend(self.by_family[k])
        if not cands:
            for e in self.entries:
                if _norm_family(e.family).startswith(key) and key:
                    cands.append(e)
        if not cands:
            return None

        def score(e):
            s = 0.0
            st = (e.style or "").lower()
            fname = Path(e.path).name.lower()
            is_bold = ("bold" in st or "heavy" in st or "black" in st or
                       "bold" in fname or (e.weight or 400) >= 600)
            is_italic = ("italic" in st or "oblique" in st or "italic" in fname or
                         "oblique" in fname)
            is_light = ("light" in st or "thin" in st or "light" in fname)
            if bold:
                s -= 2.0 if is_bold else 0.0
            else:
                s += 2.0 if is_bold else 0.0
            if italic:
                s -= 2.0 if is_italic else 0.0
            else:
                s += 2.0 if is_italic else 0.0
            if is_light:
                s += 1.0
            if e.source == "matplotlib":
                s -= 0.5
            return s

        cands.sort(key=score)
        return cands[0]

    def lookup_all(self, family, bold=False, italic=False):
        """返回某个族名的全部候选（精确 → 别名 → 前缀），按匹配质量排序。"""
        key = _norm_family(family)
        out = []

        def add(e):
            if e is not None and all(e.key() != x.key() for x in out):
                out.append(e)

        for e in self.by_family.get(key, []):
            add(e)
        for nm in FONT_ALIASES.get(key, []):
            for e in self.by_family.get(_norm_family(nm), []):
                add(e)
        if not out:
            for e in self.entries:
                if key and _norm_family(e.family).startswith(key):
                    add(e)

        def score(e):
            s = 0.0
            st = (e.style or "").lower()
            fname = Path(e.path).name.lower()
            is_bold = ("bold" in st or "heavy" in st or "black" in st or
                       "bold" in fname or (e.weight or 400) >= 600)
            is_italic = ("italic" in st or "oblique" in st or "italic" in fname or
                         "oblique" in fname)
            if bold != is_bold:
                s += 2.0
            if italic != is_italic:
                s += 2.0
            if _norm_family(e.family) != key:
                s += 1.0
            if "ext" in _norm_family(e.family):
                s += 3.0
            return s

        out.sort(key=score)
        return out

    def cjk_candidates(self):
        out = []
        for e in self.entries:
            ok, _ = font_covers(e, CJK_HINT_CHARS)
            if ok:
                out.append(e)
        return out

    def resolve(self, requested, text, bold=False, italic=False, allow_generic=True):
        """为一段文字选字体。

        返回 dict：primary / fallbacks / substituted / missing / requested / used
        优先选「完全覆盖文本」的候选；一个都没有时才退而求其次。
        """
        cache_key = (tuple(requested or ()), norm_compare(text), bool(bold), bool(italic))
        if cache_key in self._resolve_cache:
            return self._resolve_cache[cache_key]
        need_cjk = has_cjk(text)
        names = [n for n in (requested or []) if n]
        cands = []
        for nm in names:
            for e in self.lookup_all(nm, bold=bold, italic=italic):
                if all(e.key() != x.key() for x in cands):
                    cands.append(e)
        uniq = [ch for ch in dict.fromkeys(text) if ch not in (" ", "\t", "\n")]
        n_uniq = max(1, len(uniq))
        primary = None
        best_cover = -1.0
        for e in cands:
            missing = effective_missing(e, text)
            if not missing:
                primary = e
                best_cover = 1.0
                break
            cover = 1.0 - len(missing) / float(n_uniq)
            if cover > best_cover:
                primary = e
                best_cover = cover
        substituted = False
        if (primary is None or best_cover < 0.8) and allow_generic:
            pool = GENERIC_SANS + (GENERIC_SERIF if "serif" in " ".join(names).lower() else [])
            if need_cjk:
                pool = ["noto sans cjk sc", "source han sans sc", "wenquanyi zen hei",
                        "droid sans fallback", "microsoft yahei ui", "microsoft yahei",
                        "simhei", "pingfang sc", "noto serif cjk sc", "simsun", "nsimsun"] + pool
            for nm in pool:
                for e in self.lookup_all(nm, bold=bold, italic=italic):
                    if not effective_missing(e, text):
                        primary = e
                        substituted = True
                        best_cover = 1.0
                        break
                if primary is not None and best_cover >= 1.0:
                    break
            if primary is None:
                for nm in pool:
                    e = self.lookup(nm, bold=bold, italic=italic)
                    if e is not None:
                        primary = e
                        substituted = True
                        break
        if primary is None:
            res = {"primary": None, "fallbacks": [], "substituted": True,
                   "missing": list(dict.fromkeys(text)), "requested": names,
                   "used": None, "need_cjk": need_cjk}
            self._resolve_cache[cache_key] = res
            return res
        missing = effective_missing(primary, text)
        fallbacks = []
        if missing:
            pool = self.cjk_candidates() if need_cjk else self.entries
            for e in pool:
                if e.key() == primary.key():
                    continue
                if all(font_has_char(e, ch) for ch in missing):
                    fallbacks.append(e)
                    break
            if not fallbacks and need_cjk:
                for e in self.cjk_candidates():
                    if e.key() != primary.key():
                        fallbacks.append(e)
                        break
        exact = any(_norm_family(primary.family) == _norm_family(n) for n in names)
        res = {
            "primary": primary,
            "fallbacks": fallbacks,
            "substituted": substituted or (bool(names) and not exact),
            "missing": missing,
            "requested": names,
            "used": primary.to_dict(),
            "need_cjk": need_cjk,
        }
        self._resolve_cache[cache_key] = res
        return res

    def summary(self, limit=40):
        fams = sorted({e.family for e in self.entries})
        cjk = [e.family for e in self.cjk_candidates()]
        return {"count": len(self.entries), "families": fams[:limit],
                "families_total": len(fams), "cjk_capable": sorted(set(cjk))[:limit],
                "cjk_capable_total": len(set(cjk))}


# ---------------------------------------------------------------- 文字渲染

NO_BREAK_BEFORE = set("。，、；：？！）】》」』%…·,.;:?!)]}>\"'")
NO_BREAK_AFTER = set("（【《「『([{<\"'")


def break_units(text):
    """把一行拆成可换行的最小单元；每个单元带一个 trailing space 标记。"""
    units = []
    buf = ""
    for i, ch in enumerate(text):
        if ch == " ":
            if buf:
                units.append(buf + " ")
                buf = ""
            else:
                units.append(" ")
            continue
        if is_cjk_char(ch):
            if buf:
                units.append(buf)
                buf = ""
            units.append(ch)
            continue
        buf += ch
    if buf:
        units.append(buf)
    # 标点避头尾：把不能出现在行首的标点并入前一个单元
    merged = []
    for u in units:
        if merged and u and u[0] in NO_BREAK_BEFORE:
            merged[-1] = merged[-1] + u
        elif merged and merged[-1] and merged[-1][-1] in NO_BREAK_AFTER:
            merged[-1] = merged[-1] + u
        else:
            merged.append(u)
    return merged


def wrap_text(text, measure, max_width, max_lines=None, balance=True):
    """贪心换行 + 行宽均衡。measure(str)->像素宽度。返回行列表。"""
    if max_width is None or max_width <= 0:
        return text.split("\n")
    lines = []
    for para in text.split("\n"):
        units = break_units(para)
        if not units:
            lines.append("")
            continue
        cur = ""
        cur_w = 0.0
        out = []
        for u in units:
            uw = measure(u)
            if cur and cur_w + uw > max_width + 0.5:
                out.append(cur.rstrip())
                cur = u
                cur_w = uw
            else:
                cur += u
                cur_w += uw
        out.append(cur.rstrip())
        lines.extend(out)
    if max_lines and len(lines) > max_lines:
        return None
    # 行宽均衡：在不增加行数的前提下尽量让各行等宽（只做一轮，避免递归）
    if balance and len(lines) > 1:
        total = sum(measure(l) for l in lines)
        target = total / len(lines)
        for shrink in (0.98, 0.95, 0.92, 0.88, 0.84, 0.80):
            cand = wrap_text(text, measure, target * shrink + 1, max_lines=None, balance=False)
            if cand and len(cand) == len(lines):
                widths = [measure(l) for l in cand]
                if max(widths) <= max(measure(l) for l in lines) + 0.5:
                    lines = cand
                    break
    return lines


def render_text_mask(text, font, pad=4, threshold=8):
    """渲染单行文字，返回 (mask_uint8 紧致墨迹, (ox, oy) 墨迹左上角相对绘制原点偏移)。"""
    if not text:
        return None, (0, 0)
    try:
        bbox = font.getbbox(text)
    except Exception:
        return None, (0, 0)
    w = int(max(1, bbox[2] - bbox[0] + 2 * pad))
    h = int(max(1, bbox[3] - bbox[1] + 2 * pad))
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=255)
    arr = np.asarray(img)
    ys, xs = np.nonzero(arr > threshold)
    if len(xs) == 0:
        return None, (0, 0)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    return arr[y0:y1, x0:x1].copy(), (int(bbox[0] - pad + x0), int(bbox[1] - pad + y0))


SUP_MAP = {
    "\u2070": "0", "\u00b9": "1", "\u00b2": "2", "\u00b3": "3", "\u2074": "4",
    "\u2075": "5", "\u2076": "6", "\u2077": "7", "\u2078": "8", "\u2079": "9",
    "\u207a": "+", "\u207b": "-", "\u207c": "=", "\u207d": "(", "\u207e": ")",
    "\u207f": "n", "\u2071": "i",
    "\u2080": "0", "\u2081": "1", "\u2082": "2", "\u2083": "3", "\u2084": "4",
    "\u2085": "5", "\u2086": "6", "\u2087": "7", "\u2088": "8", "\u2089": "9",
    "\u208a": "+", "\u208b": "-", "\u208c": "=", "\u208d": "(", "\u208e": ")",
}
SUPER_SET = set("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
                "\u207a\u207b\u207c\u207d\u207e\u207f\u2071")
SUB_SET = set("\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089"
              "\u208a\u208b\u208c\u208d\u208e")


def char_style(ch, primary, fallbacks, allow_sub_sup=True):
    """返回 (字体条目, 缩放, 基线偏移 em, 实际绘制的字符)。

    - 逐字回退：主字体缺字形时依次尝试回退字体；
    - 上下标：字体缺上标/下标字形时，改用基础字符缩小并上下偏移。
    """
    chain = [primary] + list(fallbacks or [])
    if allow_sub_sup and (ch in SUPER_SET or ch in SUB_SET):
        base = SUP_MAP.get(ch, ch)
        for fe in chain:
            if fe is not None and font_has_char(fe, base):
                return fe, 0.62, (-0.36 if ch in SUPER_SET else 0.16), base
    for fe in chain:
        if fe is not None and font_has_char(fe, ch):
            return fe, 1.0, 0.0, ch
    return primary, 1.0, 0.0, ch


def style_runs(text, primary, fallbacks, allow_sub_sup=True):
    """把一行切成 (子串, 字体条目, 缩放, 基线偏移 em) 片段。"""
    runs = []
    cur = None
    for ch in text:
        fe, scale, shift, dch = char_style(ch, primary, fallbacks, allow_sub_sup)
        if cur is not None and cur[1].key() == fe.key() and cur[2] == scale and cur[3] == shift:
            cur[0] += dch
        else:
            if cur is not None:
                runs.append(tuple(cur))
            cur = [dch, fe, scale, shift]
    if cur is not None:
        runs.append(tuple(cur))
    return runs


def render_text_block_mask(text, primary, fallbacks, size_px, line_spacing=1.25,
                           align="center", pad=6, allow_sub_sup=True):
    """按 layout_text 的几何规则渲染（支持多行），返回紧致墨迹掩码。

    核对阶段必须用它生成回读模板，否则「实际渲染」与「回读模板」不一致
    （换行、行距、对齐、逐字回退、上下标回退都会影响结果）。
    """
    lines = [l for l in str(text).split("\n")]
    if not lines:
        return None
    pfont = open_font(primary, size_px)
    ascent, descent = pfont.getmetrics()
    line_h = int(round(size_px * line_spacing))
    chain = list(fallbacks or [])

    def measure(s):
        w = 0.0
        for sub, fe, scale, _shift in style_runs(s, primary, chain, allow_sub_sup):
            w += open_font(fe, size_px * scale).getlength(sub)
        return w

    widths = [measure(l) for l in lines]
    text_w = max(widths) if widths else 0.0
    block_h = line_h * max(0, len(lines) - 1) + ascent + descent
    W = int(text_w + 2 * pad + 4)
    H = int(block_h + 2 * pad + int(abs(size_px) * 0.4))
    if W <= 2 or H <= 2:
        return None
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        if not line:
            continue
        x = float(pad)
        if align == "center":
            x = pad + (text_w - widths[i]) / 2.0
        elif align == "right":
            x = pad + (text_w - widths[i])
        baseline = pad + i * line_h + ascent
        for sub, fe, scale, shift in style_runs(line, primary, chain, allow_sub_sup):
            f = open_font(fe, size_px * scale)
            try:
                draw.text((x, baseline + shift * size_px), sub, font=f, fill=255, anchor="ls")
            except Exception:
                draw.text((x, baseline + shift * size_px - f.getmetrics()[0]), sub,
                          font=f, fill=255)
            x += f.getlength(sub)
    arr = np.asarray(img)
    ys, xs = np.nonzero(arr > 8)
    if len(xs) == 0:
        return None
    return arr[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1].copy()


def render_rich_mask(text, primary, fallbacks, size_px, pad=4, allow_sub_sup=True):
    """兼容旧调用：等价于 render_text_block_mask。"""
    return render_text_block_mask(text, primary, fallbacks, size_px,
                                  allow_sub_sup=allow_sub_sup, pad=pad)


class TextLayer:
    """一次排版渲染的结果。"""

    def __init__(self, rgba, ink_bbox, lines, fonts_used, size_px, width, height):
        self.rgba = rgba            # (h, w, 4) uint8，透明底
        self.ink_bbox = ink_bbox    # 相对 layer 的 [x0,y0,x1,y1]
        self.lines = lines
        self.fonts_used = fonts_used
        self.size_px = size_px
        self.width = width
        self.height = height


def layout_text(text, book, requested_families, size_px, max_width=None, max_lines=None,
                bold=False, italic=False, align="center", line_spacing=1.25,
                color=(0, 0, 0), pad=6, allow_sub_sup=True):
    """排版并渲染文字图层。

    返回 (TextLayer 或 None, info dict)。info 记录实际字体、行数、尺寸与失败原因。
    逐字回退与上下标回退都在这里完成；实际用到的字体全部记入 info["fonts_used"]。
    """
    info = {"size_px": float(size_px), "requested": list(requested_families or []),
            "align": align, "line_spacing": line_spacing,
            "sub_sup_fallback_chars": [], "fallback_chars": []}
    res = book.resolve(requested_families, text, bold=bold, italic=italic)
    if res["primary"] is None:
        info["error"] = "no_font_available"
        return None, info
    primary = res["primary"]
    fallbacks = res["fallbacks"]
    info["font_used"] = primary.to_dict()
    info["font_substituted"] = bool(res["substituted"])
    info["missing_glyphs"] = res["missing"]

    pfont = open_font(primary, size_px)

    def measure(s):
        w = 0.0
        for sub, fe, scale, _shift in style_runs(s, primary, fallbacks, allow_sub_sup):
            f = pfont if (fe.key() == primary.key() and scale == 1.0) else open_font(fe, size_px * scale)
            w += f.getlength(sub)
        return w

    lines = wrap_text(text, measure, max_width, max_lines=max_lines)
    if lines is None:
        info["error"] = "too_many_lines"
        info["lines"] = None
        return None, info
    info["lines"] = list(lines)

    ascent, descent = pfont.getmetrics()
    line_h = int(round(size_px * line_spacing))
    widths = [measure(l) for l in lines]
    text_w = int(max(widths)) if widths else 0
    block_h = int(line_h * max(1, len(lines) - 1) + ascent + descent)
    W = int(text_w + 2 * pad)
    H = int(block_h + 2 * pad)
    if W <= 0 or H <= 0:
        info["error"] = "empty_layout"
        return None, info
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    used = {}
    for i, line in enumerate(lines):
        if not line:
            continue
        x = float(pad)
        if align == "center":
            x = pad + (text_w - widths[i]) / 2.0
        elif align == "right":
            x = pad + (text_w - widths[i])
        baseline = pad + i * line_h + ascent
        for sub, fe, scale, shift in style_runs(line, primary, fallbacks, allow_sub_sup):
            f = pfont if (fe.key() == primary.key() and scale == 1.0) else open_font(fe, size_px * scale)
            y = baseline + shift * size_px
            try:
                draw.text((x, y), sub, font=f, fill=tuple(color) + (255,), anchor="ls")
            except Exception:
                draw.text((x, y - f.getmetrics()[0]), sub, font=f, fill=tuple(color) + (255,))
            x += f.getlength(sub)
            used[fe.key()] = fe.to_dict()
    for ch in text:
        fe, scale, _shift, dch = char_style(ch, primary, fallbacks, allow_sub_sup)
        if dch != ch:
            info["sub_sup_fallback_chars"].append(ch)
        elif fe.key() != primary.key():
            info["fallback_chars"].append(ch)
        if ch not in (" ", "\t", "\n") and not font_has_char(fe, dch):
            info.setdefault("missing_glyphs_final", []).append(ch)
    arr = np.asarray(layer).copy()
    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > 8)
    if len(xs) == 0:
        info["error"] = "empty_render"
        return None, info
    ink = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    info["fonts_used"] = sorted(used.values(), key=lambda d: d["family"])
    info["sub_sup_fallback_chars"] = sorted(set(info["sub_sup_fallback_chars"]))
    info["fallback_chars"] = sorted(set(info["fallback_chars"]))
    info["missing_glyphs_final"] = sorted(set(info.get("missing_glyphs_final", [])))
    info["block_size"] = [text_w, block_h]
    info["ink_size"] = [ink[2] - ink[0], ink[3] - ink[1]]
    return TextLayer(arr, ink, lines, info["fonts_used"], size_px, W, H), info


def composite_rgba(base_rgb, layer_rgba, x, y):
    """把 RGBA 图层合成到 base_rgb（就地修改）。仅影响图层覆盖的矩形。"""
    h, w = layer_rgba.shape[:2]
    H, W = base_rgb.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return 0
    sub = layer_rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[:, :, 3:4].astype(np.float32) / 255.0
    region = base_rgb[y0:y1, x0:x1].astype(np.float32)
    out = region * (1.0 - a) + sub[:, :, :3].astype(np.float32) * a
    base_rgb[y0:y1, x0:x1] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return int((sub[:, :, 3] > 0).sum())


def rotate_layer(layer_rgba, angle):
    """旋转文字图层（逆时针角度），返回新的 RGBA 数组。"""
    if not angle:
        return layer_rgba
    img = Image.fromarray(layer_rgba, mode="RGBA")
    out = img.rotate(angle, resample=Image.BICUBIC, expand=True)
    return np.asarray(out).copy()


# ---------------------------------------------------------------- 环境探测


def probe_environment():
    """探测运行环境与可选依赖。"""
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
        "numpy": np.__version__,
        "pillow": Image.__version__ if hasattr(Image, "__version__") else None,
    }
    try:
        import PIL
        env["pillow"] = PIL.__version__
    except Exception:
        pass
    mods = {}
    for name in ("matplotlib", "cv2", "scipy", "skimage", "fontTools", "pytesseract",
                 "easyocr", "rapidocr_onnxruntime", "paddleocr", "fitz"):
        try:
            __import__(name)
            mods[name] = True
        except Exception:
            mods[name] = False
    env["modules"] = mods
    try:
        import matplotlib
        env["matplotlib"] = matplotlib.__version__
    except Exception:
        env["matplotlib"] = None
    return env


def env_flag(name):
    """读取 G04_* 环境变量开关（本地测试用）。"""
    v = os.environ.get(name, "")
    return v.strip().lower() in ("1", "true", "yes", "on")
