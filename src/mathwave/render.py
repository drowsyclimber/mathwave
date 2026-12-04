"""Terminal rendering: braille plots, panel boxes, grid layout and ANSI color."""

from __future__ import annotations

import json
import math
import os
import textwrap
from dataclasses import dataclass

import numpy as np

import colorsys

from .controls import Hit, fmt
from .dsp import BANDS, FEATURE_INFO, Features
from .panels import Panel

# Badge colors on the black hole page: real law, real quantity inside a sound choice, sound design.
VERDICT_RGB = {"PHYSICS": (110, 230, 140), "MIXED": (245, 195, 90), "METAPHOR": (190, 160, 255)}

RESET = "\x1b[0m"

THEMES: dict[str, list[str]] = {
    "phonk": ["#8a3ffc", "#c23cff", "#ff3fa4", "#ff6b4a", "#ffb23f", "#ffe14d"],
    "ocean": ["#3d7cff", "#2aa8ff", "#22d3c5", "#41f0a0", "#a6ff6b"],
    "ember": ["#ff2e2e", "#ff6a2e", "#ff9f2e", "#ffd12e"],
    "matrix": ["#00ff6a", "#00d257", "#00a845"],
    "mono": ["#d8d8d8"],
    # the distributions page's poster: one accent per panel (normal, uniform, exponential, log-normal,
    # Bernoulli, binomial, Poisson, geometric); its title is golden-yellow, its text white
    "dist": ["#ff6b4a", "#f5c518", "#a6e22e", "#2ec4b6", "#22b8f0", "#6f8cff", "#b48cff", "#ff6fb5"],
    # the ML page's reel: orange-gold first, then its other colors (each ML panel draws in orange-gold)
    "ml": ["#ffffff", "#ffb23f", "#ff6b4a", "#ff4646", "#41f0a0", "#22d3c5", "#ff3fa4", "#ffe14d", "#8a3ffc"],
}
# "chroma" is computed per frame from the dominant note; "wal" reads a pywal palette.
DYNAMIC_THEMES = ["chroma", "wal"]

# Braille dot weights indexed [row 0..3][col 0..1].
_BRAILLE_W = np.array([[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]], dtype=np.uint32)


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.strip().lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def gradient(colors: list[str], n: int) -> list[tuple[int, int, int]]:
    rgb = [hex_rgb(c) for c in colors]
    if n <= 1 or len(rgb) == 1:
        return [rgb[0]] * max(n, 1)
    out = []
    for i in range(n):
        u = i / (n - 1) * (len(rgb) - 1)
        j = min(int(u), len(rgb) - 2)
        f = u - j
        a, b = rgb[j], rgb[j + 1]
        out.append(tuple(int(round(a[k] + (b[k] - a[k]) * f)) for k in range(3)))
    return out


def wal_colors() -> list[str] | None:
    """Pick up a pywal palette if one exists (works with most Hyprland rices)."""
    path = os.path.expanduser("~/.cache/wal/colors.json")
    try:
        with open(path) as fh:
            c = json.load(fh)["colors"]
        return [c[f"color{i}"] for i in range(1, 7)]
    except Exception:
        return None


def chroma_palette(pc: int, tonality: float, n: int) -> list[tuple[int, int, int]]:
    """Twelve hues around the color wheel, one per pitch class; panels fan out from it.
    Tonal music gets saturated colors, noisy music drifts towards pastel."""
    base = (pc % 12) / 12.0
    sat = 0.45 + 0.45 * max(0.0, min(1.0, tonality))
    out = []
    for i in range(max(n, 1)):
        h = (base + (i / max(n, 1)) * 0.33) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, sat, 1.0)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return out


def theme_colors(name: str, custom: list[str] | None = None) -> list[str]:
    if custom:
        return custom
    if name == "wal":
        return wal_colors() or THEMES["phonk"]
    return THEMES.get(name, THEMES["phonk"])


def _rgb256(r: int, g: int, b: int) -> int:
    q = lambda v: 0 if v < 48 else 1 if v < 115 else (v - 35) // 40  # noqa: E731
    return 16 + 36 * q(r) + 6 * q(g) + q(b)


class Styles:
    """Interns SGR sequences so a screen cell only needs a small integer."""

    def __init__(self, mode: str = "truecolor"):
        self.mode = mode
        self.sgr = [RESET]
        self.ids: dict[tuple, int] = {(None, False, False): 0}

    def get(self, rgb: tuple[int, int, int] | None, bold: bool = False, dim: bool = False) -> int:
        key = (rgb, bold, dim)
        if key in self.ids:
            return self.ids[key]
        parts = ["0"]
        if bold:
            parts.append("1")
        if rgb is not None:
            r, g, b = rgb
            if dim:
                r, g, b = int(r * 0.42), int(g * 0.42), int(b * 0.42)
            if self.mode == "256":
                parts.append(f"38;5;{_rgb256(r, g, b)}")
            elif self.mode != "none":
                parts.append(f"38;2;{r};{g};{b}")
        elif dim:
            parts.append("2")
        self.ids[key] = len(self.sgr)
        self.sgr.append("\x1b[" + ";".join(parts) + "m")
        return self.ids[key]


class Screen:
    def __init__(self, cols: int, rows: int):
        self.cols, self.rows = cols, rows
        self.ch = np.full((rows, cols), 32, dtype=np.uint32)
        self.st = np.zeros((rows, cols), dtype=np.uint16)

    def text(self, r: int, c: int, s: str, style: int, maxw: int | None = None) -> int:
        if r < 0 or r >= self.rows or c >= self.cols or not s:
            return 0
        room = self.cols - c if maxw is None else min(maxw, self.cols - c)
        if room <= 0:
            return 0
        if len(s) > room:
            s = s[: max(0, room - 1)] + "…"
        codes = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)
        self.ch[r, c : c + len(codes)] = codes
        self.st[r, c : c + len(codes)] = style
        return len(codes)

    def lines(self, styles: Styles, color: bool = True) -> list[str]:
        out = []
        for r in range(self.rows):
            s = self.ch[r].tobytes().decode("utf-32-le")
            if not color:
                out.append(s)
                continue
            st = self.st[r]
            cuts = list(np.flatnonzero(np.diff(st)) + 1) + [self.cols]
            parts, start = [], 0
            for cut in cuts:
                parts.append(styles.sgr[int(st[start])])
                parts.append(s[start:cut])
                start = cut
            out.append("".join(parts) + RESET)
        return out


# ------------------------------------------------------------------ plotting


def plot_curve(grid: np.ndarray, y: np.ndarray, yrange: tuple[float, float]) -> None:
    """Draw y (one value per dot column) into a boolean dot grid, joining neighbors."""
    h, w = grid.shape
    y = np.asarray(y, dtype=np.float64)[:w]
    lo_y, hi_y = yrange
    with np.errstate(invalid="ignore"):
        r = (hi_y - y) / (hi_y - lo_y) * (h - 1)
    valid = np.isfinite(r)
    rc = np.where(valid, np.clip(np.round(np.nan_to_num(r)), -1, h), 0).astype(np.int64)
    prev = np.roll(rc, 1)
    prev_ok = np.roll(valid, 1)
    prev_ok[0] = False
    use_prev = valid & prev_ok
    # Walk half way toward the previous point so steep segments stay one dot thick.
    mid = np.where(use_prev, (rc + prev) / 2.0, rc)
    lo = np.floor(np.minimum(rc, mid)).astype(np.int64)
    hi = np.ceil(np.maximum(rc, mid)).astype(np.int64)
    nxt = np.roll(rc, -1)
    nxt_ok = np.roll(valid, -1)
    nxt_ok[-1] = False
    use_next = valid & nxt_ok
    mid2 = np.where(use_next, (rc + nxt) / 2.0, rc)
    lo = np.minimum(lo, np.floor(np.minimum(rc, mid2)).astype(np.int64))
    hi = np.maximum(hi, np.ceil(np.maximum(rc, mid2)).astype(np.int64))
    rows = np.arange(h)[:, None]
    mask = (rows >= lo[None, :]) & (rows <= hi[None, :]) & valid[None, :]
    grid[:, : len(y)] |= mask


def plot_points(grid: np.ndarray, y: np.ndarray, yrange: tuple[float, float]) -> None:
    """Draw unconnected dots, one per column (used for iterated maps)."""
    h, w = grid.shape
    y = np.asarray(y, dtype=np.float64)[:w]
    lo_y, hi_y = yrange
    with np.errstate(invalid="ignore"):
        r = np.round((hi_y - y) / (hi_y - lo_y) * (h - 1))
    ok = np.isfinite(r) & (r >= 0) & (r < h)
    cols = np.flatnonzero(ok)
    grid[r[ok].astype(np.int64), cols] = True


def plot_iso(grid: np.ndarray, xs, ys, connect: bool = True) -> None:
    """Draw points with x and y in -1..1 on the same scale (circles stay round), centered.
    Consecutive points are joined; NaN lifts the pen."""
    h, w = grid.shape
    rad = max(1.0, min(w, h) / 2.0 - 1.0)
    px = (w - 1) / 2.0 + np.asarray(xs, dtype=np.float64) * rad
    py = (h - 1) / 2.0 - np.asarray(ys, dtype=np.float64) * rad
    if connect and len(px) > 1:
        x0, y0, x1, y1 = px[:-1], py[:-1], px[1:], py[1:]
        ok = np.isfinite(x0) & np.isfinite(y0) & np.isfinite(x1) & np.isfinite(y1)
        x0, y0, x1, y1 = x0[ok], y0[ok], x1[ok], y1[ok]
        if len(x0):
            m = int(min(400, math.ceil(float(np.max(np.maximum(np.abs(x1 - x0), np.abs(y1 - y0)))))) + 1)
            t = np.linspace(0.0, 1.0, max(2, m))
            px = (x0[:, None] + (x1 - x0)[:, None] * t).ravel()
            py = (y0[:, None] + (y1 - y0)[:, None] * t).ravel()
        else:
            px, py = px[np.isfinite(px) & np.isfinite(py)], py[np.isfinite(px) & np.isfinite(py)]
    ok = np.isfinite(px) & np.isfinite(py)
    r, c = np.round(py[ok]).astype(np.int64), np.round(px[ok]).astype(np.int64)
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    grid[r[inside], c[inside]] = True


def plot_hline(grid, y0, yrange):
    h, w = grid.shape
    lo_y, hi_y = yrange
    r = int(round((hi_y - y0) / (hi_y - lo_y) * (h - 1)))
    if 0 <= r < h:
        grid[r, ::2] = True


def plot_vline(grid, x0, domain):
    h, w = grid.shape
    c = int(round((x0 - domain[0]) / (domain[1] - domain[0]) * (w - 1)))
    if 0 <= c < w:
        grid[::2, c] = True


def plot_fill(grid: np.ndarray, y: np.ndarray, yrange: tuple[float, float], base: float = 0.0) -> None:
    """Shade between y and the baseline, stippled (every other dot) so the curve above stays readable.
    NaN columns are left empty, so a partial area can be shaded."""
    h, w = grid.shape
    y = np.asarray(y, dtype=np.float64)[:w]
    lo_y, hi_y = yrange
    with np.errstate(invalid="ignore"):
        top = (hi_y - y) / (hi_y - lo_y) * (h - 1)
    b = (hi_y - base) / (hi_y - lo_y) * (h - 1)
    ok = np.isfinite(top)
    rows = np.arange(h)[:, None]
    t = np.where(ok, np.nan_to_num(top), b)[None, :]
    lo, hi = np.minimum(t, b), np.maximum(t, b)
    cols = np.arange(len(y))[None, :]
    mask = (rows >= np.ceil(lo)) & (rows <= np.floor(hi)) & ok[None, :] & (((rows + cols) % 2) == 0)
    grid[:, : len(y)] |= mask


def plot_dot(grid: np.ndarray, x0: float, y0: float, domain: tuple[float, float], yrange: tuple[float, float],
             r: float = 1.6) -> None:  # noqa: D401  (r: radius in dots; a layer may pass it as (x, y, r))
    """A small filled disc (in dot units) at data point (x0, y0): the poster's highlight marker."""
    h, w = grid.shape
    if not (math.isfinite(x0) and math.isfinite(y0)):
        return
    c = (x0 - domain[0]) / (domain[1] - domain[0]) * (w - 1)
    rr = (yrange[1] - y0) / (yrange[1] - yrange[0]) * (h - 1)
    rows, cols = np.arange(h)[:, None], np.arange(w)[None, :]
    # braille dots are about twice as tall as wide: widen the disc so it reads round
    grid |= ((cols - c) / 1.4) ** 2 + (rows - rr) ** 2 <= r * r


# Named colors a layer may use besides the panel's own (main / aux) and white.
NAMED_RGB = {
    "red": (255, 70, 70), "green": (65, 240, 160), "teal": (34, 211, 197), "orange": (255, 107, 74),
    "brown": (190, 120, 60), "pink": (255, 63, 164), "yellow": (255, 225, 77), "purple": (170, 110, 255),
    "blue": (90, 140, 255), "grey": (140, 140, 140), "gold": (255, 178, 63), "darkgreen": (40, 140, 80),
}
STYLE_RANK = {"aux": 0, "main": 2, "white": 3}  # named colors rank 1


def _data_to_dots(grid, xs, ys, domain, yrange):
    """Data coordinates to dot coordinates (column, row) in a grid."""
    h, w = grid.shape
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    c = (xs - domain[0]) / (domain[1] - domain[0]) * (w - 1)
    r = (yrange[1] - ys) / (yrange[1] - yrange[0]) * (h - 1)
    return c, r


def _iso_to_dots(grid, xs, ys):
    """The renderer's square -1..1 coordinates (see plot_iso) to dot coordinates."""
    h, w = grid.shape
    rad = max(1.0, min(w, h) / 2.0 - 1.0)
    return (w - 1) / 2.0 + np.asarray(xs, dtype=np.float64) * rad, (h - 1) / 2.0 - np.asarray(ys, dtype=np.float64) * rad


def plot_scatter(grid: np.ndarray, c: np.ndarray, r: np.ndarray) -> None:
    """Points as 2 × 2 dot blocks, so a scatter reads as dots rather than specks."""
    h, w = grid.shape
    ok = np.isfinite(c) & np.isfinite(r)
    c, r = np.round(c[ok]).astype(np.int64), np.round(r[ok]).astype(np.int64)
    for dr in (0, 1):
        for dc in (0, 1):
            rr, cc = r + dr, c + dc
            inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            grid[rr[inside], cc[inside]] = True


def plot_segments(grid: np.ndarray, c0, r0, c1, r1) -> None:
    """Straight segments between dot coordinates (arrays of equal length)."""
    h, w = grid.shape
    c0, r0, c1, r1 = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (c0, r0, c1, r1))
    ok = np.isfinite(c0) & np.isfinite(r0) & np.isfinite(c1) & np.isfinite(r1)
    c0, r0, c1, r1 = c0[ok], r0[ok], c1[ok], r1[ok]
    if not len(c0):
        return
    n = int(min(600, math.ceil(float(np.max(np.maximum(np.abs(c1 - c0), np.abs(r1 - r0)))))) + 1)
    t = np.linspace(0.0, 1.0, max(2, n))
    cc = np.round((c0[:, None] + (c1 - c0)[:, None] * t).ravel()).astype(np.int64)
    rr = np.round((r0[:, None] + (r1 - r0)[:, None] * t).ravel()).astype(np.int64)
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    grid[rr[inside], cc[inside]] = True


def plot_bars(grid, heights):
    h, w = grid.shape
    n = len(heights)
    if n == 0:
        return
    col = np.arange(w)
    idx = np.minimum(col * n // w, n - 1)
    first = np.r_[True, idx[1:] != idx[:-1]]
    gap = first if w // n >= 3 else np.zeros(w, dtype=bool)
    tops = h - np.round(np.clip(np.asarray(heights)[idx], 0, 1) * h).astype(np.int64)
    rows = np.arange(h)[:, None]
    grid |= (rows >= tops[None, :]) & ~gap[None, :]


def braille_codes(grid: np.ndarray) -> np.ndarray:
    h4, w2 = grid.shape
    h, w = h4 // 4, w2 // 2
    g = grid[: h * 4, : w * 2].reshape(h, 4, w, 2).astype(np.uint32)
    return (g * _BRAILLE_W[None, :, None, :]).sum(axis=(1, 3)).astype(np.uint32)


# ------------------------------------------------------------------ layout


@dataclass
class Rect:
    r: int
    c: int
    h: int
    w: int


def grid_layout(n: int, cols: int, rows: int, spec: str = "auto", min_w: int = 40, min_h: int = 7) -> list[Rect] | None:
    if n <= 0:
        return []
    if spec and spec != "auto" and "x" in spec:
        gc, gr = (int(v) for v in spec.lower().split("x"))
        options = [(gc, gr)]
    else:
        options = []
        for gc in range(1, n + 1):
            gr = math.ceil(n / gc)
            pw, ph = cols / gc, rows / gr
            if pw < min_w or ph < min_h:
                continue
            score = abs(math.log((pw / ph) / 2.4)) + 0.2 * (gc * gr - n)
            options.append((score, gc, gr))
        if not options:
            return None
        options.sort()
        options = [(options[0][1], options[0][2])]
    gc, gr = options[0]
    rects = []
    heights = [rows // gr + (1 if i < rows % gr else 0) for i in range(gr)]
    r = 0
    k = 0
    for ri in range(gr):
        in_row = min(gc, n - k)
        if in_row <= 0:
            break
        widths = [cols // in_row + (1 if i < cols % in_row else 0) for i in range(in_row)]
        c = 0
        for wi in widths:
            rects.append(Rect(r, c, heights[ri], wi))
            c += wi
            k += 1
        r += heights[ri]
    return rects


# ------------------------------------------------------------------ renderer


DRIVE_LABEL = {**{k: f"{k} {int(lo)}–{int(hi)} Hz" for k, (lo, hi) in BANDS.items()}, **FEATURE_INFO}


def drive_label(name: str, f: Features | None = None) -> str:
    """Human label for a drive: band ranges (including custom and inline bands) or a feature."""
    if f is not None and name in f.band_ranges:
        lo, hi, mode = f.band_ranges[name]
        return f"{name} {lo:g}–{hi:g} Hz" + (" (peak)" if mode == "peak" else "")
    return DRIVE_LABEL.get(name, name)


def _wrap(text: str, width: int, lines: int) -> list[str]:
    """Word-wrap into at most `lines` lines of `width`, ending with … if it still does not fit."""
    words, out, cur = text.split(), [], ""
    for wd in words:
        if not cur:
            cur = wd
        elif len(cur) + 1 + len(wd) <= width:
            cur += " " + wd
        else:
            out.append(cur)
            cur = wd
    if cur:
        out.append(cur)
    if len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][: max(0, width - 1)] + "…"
    return [line[:width] for line in out]


HINTS = "1-9,0 focus · n page · k tune · c controls · m meters · r reload · P profile · t theme · q quit "


class Renderer:
    def __init__(self, theme: str = "phonk", colors: list[str] | None = None, color_mode: str = "truecolor"):
        self.color_mode = color_mode
        self.theme = theme
        self.custom_colors = colors
        self.styles = Styles(color_mode)
        self.hits: list[Hit] = []  # clickable slider bars from the last render

    # ------------------------------------------------------------ sliders

    def slider_row(self, scr: Screen, r: int, c: int, w: int, rgb, name: str, frac: float | None, value: str,
                   selected: bool, changed: bool, hit: tuple[str, str] | None, name_w: int = 12, value_w: int = 9) -> None:
        """One row: '▸ name ━━━━━●───── value'. frac None draws '◂ value ▸' (a choice, no bar)."""
        S = self.styles
        if w < 12 or r < 0 or r >= scr.rows:
            return
        txt = S.get((235, 235, 235), bold=selected)
        dimtxt = S.get((150, 150, 150))
        accent = S.get(rgb, bold=True)
        name_w = min(name_w, max(4, w // 3))
        scr.text(r, c, "▸" if selected else " ", accent)
        scr.text(r, c + 2, f"{name[:name_w]:{name_w}s}", txt if selected or changed else dimtxt)
        bc = c + 3 + name_w
        if frac is None:
            room = w - (bc - c)
            label = f"◂ {value} ▸" if selected else f"  {value}"
            scr.text(r, bc, label, accent if changed or selected else dimtxt, maxw=room)
            if hit:
                self.hits.append(Hit(hit[0], hit[1], r, bc, bc + room - 1, (c, c + w - 1)))
            return
        value_w = min(value_w, max(4, w - (bc - c) - 6))
        bar_w = max(4, w - (bc - c) - value_w - 1)
        frac = max(0.0, min(1.0, frac))
        knob = min(bar_w - 1, int(round(frac * (bar_w - 1))))
        scr.text(r, bc, "━" * knob, S.get(rgb, bold=selected))
        scr.text(r, bc + knob, "●", S.get(rgb, bold=True) if selected else S.get(rgb))
        scr.text(r, bc + knob + 1, "─" * (bar_w - knob - 1), S.get(rgb, dim=True))
        scr.text(r, bc + bar_w + 1, f"{value[:value_w]:>{value_w}s}", accent if changed else txt if selected else dimtxt)
        if hit:
            self.hits.append(Hit(hit[0], hit[1], r, bc, bc + bar_w - 1, (c, c + w - 1)))

    def draw_slider_list(self, scr: Screen, rect: Rect, bank, rgb, usage: dict | None, full: bool) -> None:
        S = self.styles
        sub = S.get((150, 150, 150))
        if bank is None or not bank.specs:
            help_lines = [
                "No sliders yet. Add some to the config, then press r:",
                "",
                "  [slider.punch]",
                "  range = 0-10",
                "  default = 5",
                "",
                "Then read it anywhere a drive works, for example",
                "  [tune.808]",
                "  gain = 0.5 + punch/5",
            ]
            for i, line in enumerate(help_lines[: rect.h]):
                scr.text(rect.r + i, rect.c + 1, line, sub, maxw=rect.w - 2)
            return
        names = bank.names
        per = 2 if full else 1
        visible = max(1, rect.h // per)
        sel = names.index(bank.current())
        first = 0 if len(names) <= visible else min(max(0, sel - visible + 1), len(names) - visible)
        if sel < first:
            first = sel
        for i, name in enumerate(names[first:first + visible]):
            spec = bank.specs[name]
            r = rect.r + i * per
            val = fmt(bank.values[name], spec.step)
            changed = abs(bank.values[name] - spec.default) > 1e-9
            self.slider_row(scr, r, rect.c, rect.w, rgb, name, bank.norm(name), val, name == bank.current(),
                            changed, ("slider", name), name_w=12 if full else 10, value_w=8 if full else 6)
            if full:
                used = (usage or {}).get(name) or []
                info = [spec.label] if spec.label else []
                info.append(f"{spec.lo:g} to {spec.hi:g}, step {spec.step:g}, default {spec.default:g}")
                info.append("used by " + ", ".join(used) if used else f"not used yet: try drive = {name}/{spec.hi:g}")
                scr.text(r + 1, rect.c + 15, " · ".join(info), sub, maxw=rect.w - 16)

    def draw_controls(self, scr: Screen, rect: Rect, bank, usage, pal) -> None:
        S = self.styles
        sub = S.get((150, 150, 150))
        head = "controls · ↑↓ pick · ←→ move (Shift or [ ] for big steps, or drag with the mouse) · d default · c back"
        scr.text(rect.r, rect.c + 1, head, sub, maxw=rect.w - 2)
        width = min(rect.w - 2, 110)
        self.draw_slider_list(scr, Rect(rect.r + 2, rect.c + 1, rect.h - 2, width), bank, pal[0], usage, True)

    def draw_tune(self, scr: Screen, rect: Rect, session, rgb) -> None:
        S = self.styles
        border = S.get(rgb, dim=True)
        title = S.get(rgb, bold=True)
        sub = S.get((150, 150, 150))
        r0, c0, h, w = rect.r, rect.c, rect.h, rect.w
        if h < 10 or w < 30:
            return
        scr.text(r0, c0, "╭" + "─" * (w - 2) + "╮", border)
        for rr in range(r0 + 1, r0 + h - 1):
            scr.text(rr, c0, "│" + " " * (w - 2) + "│", border)
        scr.text(r0 + h - 1, c0, "╰" + "─" * (w - 2) + "╯", border)
        label = f" tune · {session.panel.key} " + ("· unsaved " if session.dirty else "")
        scr.text(r0, c0 + 2, label, title, maxw=w - 4)

        groups = {"drive": "", "gain": "level", "attack_ms": "smoothing"}
        rows: list[tuple] = []
        for i, p in enumerate(session.params):
            if p.kind == "knob" and (i == 0 or session.params[i - 1].kind != "knob"):
                rows.append(("head", "formula"))
            elif p.name in groups and groups[p.name]:
                rows.append(("head", groups[p.name]))
            rows.append(("param", i))
        foot = 6
        visible = max(1, h - 2 - foot)
        sel_row = next(j for j, row in enumerate(rows) if row == ("param", session.selected))
        first = session.offset
        if sel_row < first:
            first = max(0, sel_row - 1)
        elif sel_row >= first + visible:
            first = sel_row - visible + 1
        session.offset = first
        inner = Rect(r0 + 1, c0 + 2, visible, w - 4)
        for j, row in enumerate(rows[first:first + visible]):
            r = inner.r + j
            if row[0] == "head":
                scr.text(r, inner.c + 2, row[1], sub)
                continue
            p = session.params[row[1]]
            selected = row[1] == session.selected
            expr = session.expression(p)
            frac = None if p.kind == "drive" or expr is not None else session.norm(p)
            self.slider_row(scr, r, inner.c, inner.w, rgb, p.name, frac, session.text(p), selected,
                            session.is_set(p), ("tune", p.name), value_w=12)
        if first > 0:
            scr.text(inner.r, c0 + w - 1, "▴", title)
        if first + visible < len(rows):
            scr.text(inner.r + visible - 1, c0 + w - 1, "▾", title)
        p = session.current()
        fr = r0 + h - 1 - foot
        scr.text(fr, c0 + 1, "┄" * (w - 2), border)
        desc = p.desc
        if p.kind == "drive":
            desc += f" (default {session.panel.default_drive})"
        elif session.expression(p) is not None:
            desc += "; an expression, ←→ turns it into a number"
        elif p.default is not None:
            desc += f" (default {fmt(p.default, p.step)})"
        else:
            desc += " (default: the global [smoothing] value)"
        for i, line in enumerate(_wrap(desc, w - 4, 2)):
            scr.text(fr + 1 + i, c0 + 2, line, S.get((200, 200, 200)))
        scr.text(fr + 3, c0 + 2, "w writes [" + session.section_name + "]", sub, maxw=w - 4)
        scr.text(fr + 4, c0 + 2, "↑↓ pick · ←→ move · Shift or [ ] ×10", sub, maxw=w - 4)
        scr.text(fr + 5, c0 + 2, "d default · u undo · w write · k close", sub, maxw=w - 4)

    def palette(self, n: int, f: Features | None = None):
        if self.theme == "chroma" and not self.custom_colors:
            if f is None:
                return chroma_palette(0, 0.5, n)
            # 12 hues x 3 saturation steps keeps the style cache small
            tonal = round(f.levels.get("tonality", 0.5) * 2) / 2
            return chroma_palette(f.chroma_pc, tonal, n)
        return gradient(theme_colors(self.theme, self.custom_colors), n)

    def panel_palette(self, panels: list[Panel], f: Features | None = None):
        """The palette, except that panels with their own accent (the distributions page) keep it when their
        page's theme is the one showing, so a panel has its color wherever it sits."""
        pal = self.palette(len(panels), f)
        if self.custom_colors:
            return pal
        own = [hex_rgb(p.accent) if getattr(p, "accent", None) and getattr(p, "page_theme", None) == self.theme
               else c for p, c in zip(panels, pal)]
        return own + pal[len(own):]  # palette() gives at least one color, even for no panels (the meter view)

    def style_id(self, style, rgb) -> int:
        """A layer's style: main / aux (the panel's color, full or dim), white, a named color
        (NAMED_RGB, "dim:<name>" for its dim shade) or an (r, g, b) tuple."""
        S = self.styles
        if style == "main":
            return S.get(rgb)
        if style == "aux":
            return S.get(rgb, dim=True)
        if style == "white":
            return S.get((255, 255, 255), bold=True)
        if isinstance(style, tuple):
            return S.get(style)
        dim = style.startswith("dim:")
        return S.get(NAMED_RGB.get(style[4:] if dim else style, (200, 200, 200)), dim=dim)

    def plot(self, scr: Screen, panel: Panel, pr: int, pc: int, plot_h: int, pw: int, rgb, focus: bool) -> None:
        """Draw a panel's layers into the plot_h × pw cells at (pr, pc). Where styles share a cell, white
        wins over main, main over named colors (the later layer first), and those over aux."""
        gh, gw = plot_h * 4, pw * 2
        x = np.linspace(panel.domain[0], panel.domain[1], gw)
        grids: dict = {}
        rank: dict = {}

        def grid(style, i: int) -> np.ndarray:
            if style not in grids:
                grids[style] = np.zeros((gh, gw), dtype=bool)
            rank[style] = (STYLE_RANK.get(style, 1) if isinstance(style, str) else 1, i)
            return grids[style]

        # Panels with a scene (the black hole page) draw it above their trace, in the same grid.
        split = getattr(panel, "scene_split_focus" if focus else "scene_split", 0.0)
        scene_rows = int(round(plot_h * split)) if split and plot_h >= 5 else 0
        off = scene_rows * 4
        if scene_rows:
            for kind, val, style in panel.scene(off, gw):
                plot_iso(grid(style, -1)[:off], val[0], val[1], connect=kind == "iso")
        layers = panel.focus_layers(x) if focus and hasattr(panel, "focus_layers") else panel.layers(x)
        texts = []
        dom, yr = panel.domain, panel.yrange
        for i, (kind, val, style) in enumerate(layers):
            if kind in ("text", "iso_text"):
                texts.append((kind, val, style))
                continue
            g = grid(style, i)[off:]
            if kind == "curve":
                plot_curve(g, val, yr)
            elif kind == "fill":
                plot_fill(g, val, yr)
            elif kind == "dot":
                plot_dot(g, val[0], val[1], dom, yr, *val[2:3])
            elif kind == "hline":
                plot_hline(g, val, yr)
            elif kind == "vline":
                plot_vline(g, val, dom)
            elif kind == "points":
                plot_points(g, val, yr)
            elif kind == "bars":
                plot_bars(g, val)
            elif kind == "iso":
                plot_iso(g, val[0], val[1])
            elif kind == "iso_points":
                plot_iso(g, val[0], val[1], connect=False)
            elif kind == "scatter":
                plot_scatter(g, *_data_to_dots(g, val[0], val[1], dom, yr))
            elif kind == "pixels":  # single dots: a dense grid of tiny nodes
                c, r = _data_to_dots(g, val[0], val[1], dom, yr)
                ok = np.isfinite(c) & np.isfinite(r)
                c, r = np.round(c[ok]).astype(np.int64), np.round(r[ok]).astype(np.int64)
                inside = (r >= 0) & (r < g.shape[0]) & (c >= 0) & (c < g.shape[1])
                g[r[inside], c[inside]] = True
            elif kind == "iso_scatter":
                plot_scatter(g, *_iso_to_dots(g, val[0], val[1]))
            elif kind == "segs":
                x0, y0, x1, y1 = val
                a, b = _data_to_dots(g, x0, y0, dom, yr)
                c, d = _data_to_dots(g, x1, y1, dom, yr)
                plot_segments(g, a, b, c, d)
            elif kind == "iso_segs":
                x0, y0, x1, y1 = val
                a, b = _iso_to_dots(g, x0, y0)
                c, d = _iso_to_dots(g, x1, y1)
                plot_segments(g, a, b, c, d)
        S = self.styles
        if grids:
            codes = {k: braille_codes(g) for k, g in grids.items()}
            both = np.zeros_like(next(iter(codes.values())))
            for c in codes.values():
                both |= c
            st = np.zeros(both.shape, dtype=np.uint16)
            for k in sorted(grids, key=lambda k: rank[k]):
                st = np.where(codes[k] > 0, self.style_id(k, rgb), st).astype(np.uint16)
            ch = np.where(both > 0, 0x2800 + both, 32).astype(np.uint32)
        else:
            ch = np.full((plot_h, pw), 32, dtype=np.uint32)
            st = np.zeros((plot_h, pw), dtype=np.uint16)
        scr.ch[pr : pr + plot_h, pc : pc + pw] = ch
        scr.st[pr : pr + plot_h, pc : pc + pw] = st
        # text in the chart, at data (text) or square (iso_text) coordinates: (x, y, "label"[, "l"|"c"|"r"])
        sub_h = gh - off
        for kind, val, style in texts:
            xv, yv, label = val[0], val[1], str(val[2])
            align = val[3] if len(val) > 3 else "l"
            probe = np.zeros((sub_h, gw), dtype=bool)
            dx, dy = (_iso_to_dots(probe, np.array([xv]), np.array([yv])) if kind == "iso_text"
                      else _data_to_dots(probe, np.array([xv]), np.array([yv]), dom, yr))
            if not (np.isfinite(dx[0]) and np.isfinite(dy[0])):
                continue
            r = pr + scene_rows + int(dy[0] // 4)
            c = pc + int(dx[0] // 2) - (len(label) // 2 if align == "c" else len(label) - 1 if align == "r" else 0)
            if r < pr or r >= pr + plot_h:
                continue
            if c < pc:
                label, c = label[pc - c:], pc
            scr.text(r, c, label, self.style_id(style, rgb), maxw=pc + pw - c)

    def draw_row(self, scr: Screen, rect: Rect, panel: Panel, rgb, footer: int) -> None:
        """A poster row: the name with its formula and live values on the left, the chart in the
        middle, the description with its example on the right."""
        S = self.styles
        r0, c0, h, w = rect.r, rect.c, rect.h, rect.w
        ih, inner = h - 2, w - 4
        lw = min(50, max(30, int(inner * 0.30)))
        rw = min(40, max(26, int(inner * 0.26)))
        cw = inner - lw - rw - 4
        accent, accent_b = S.get(rgb), S.get(rgb, bold=True)
        white, white_b = S.get((235, 235, 235)), S.get((245, 245, 245), bold=True)
        left = [(panel.name or panel.title, accent_b)]
        if footer >= 1:
            left += [(panel.formula, white), (panel.live(), accent)]
        right = [(panel.desc, white_b), (f"e.g. {panel.example}", accent)] if getattr(panel, "desc", "") else []
        for col, items, width in ((c0 + 2, left, lw), (c0 + 2 + lw + 2 + cw + 2, right, rw)):
            items = items[:ih]
            first = r0 + 1 + max(0, (ih - len(items)) // 2)
            for i, (txt, sty) in enumerate(items):
                scr.text(first + i, col, txt, sty, maxw=width)
        self.plot(scr, panel, r0 + 1, c0 + 2 + lw + 2, ih, cw, rgb, False)

    def draw_page(self, scr: Screen, panels: list[Panel], pal, top: int, cols: int, rows: int, footer: int,
                  f: Features, layout: str = "auto") -> bool:
        """A page with a header and sections (the distributions page): its title line, then each section's
        heading over a grid of its panels, like the other pages. layout = rows lays them out as the poster's
        rows instead, when every panel gets 5 rows and the terminal is 96 wide. False when it does not fit,
        so the caller can say so."""
        meta = panels[0].page
        S = self.styles
        r = top
        # the title's own color only with the page's own theme; any other (wal: the system palette) gives it the
        # palette's first color, like the status line
        own = not self.custom_colors and self.theme == meta.get("theme")
        title_rgb = meta.get("title_rgb", (245, 197, 24)) if own else pal[0]
        title = meta["title"]
        scr.text(r, 1, title, S.get(title_rgb, bold=True), maxw=cols - 2)
        c = 1 + len(title) + 2
        if meta.get("subtitle") and c + 10 < cols:
            c += scr.text(r, c, meta["subtitle"], S.get((235, 235, 235)), maxw=cols - c - 1) + 2
        credit = meta.get("credit", "")
        if credit and c + len(credit) + 1 < cols:
            scr.text(r, cols - len(credit) - 1, credit, S.get((110, 110, 110)))
        r += 1
        order = list(dict.fromkeys(getattr(p, "family", "") for p in panels))
        groups = [(sec, [i for i, p in enumerate(panels) if getattr(p, "family", "") == sec]) for sec in order]
        headings = {sec: meta.get("sections", {}).get(sec, sec.upper()) for sec in order}  # "" draws no row
        footer_line = meta.get("footer", "") if rows - r >= 12 else ""
        avail = rows - r - sum(1 for sec in order if headings[sec]) - (1 if footer_line else 0)
        heights, used = [], 0
        for gi, (_, idx) in enumerate(groups):
            hgt = avail - used if gi == len(groups) - 1 else avail * len(idx) // len(panels)
            heights.append(hgt)
            used += hgt
        plans = []
        for (sec, idx), hgt in zip(groups, heights):
            poster = layout == "rows" and cols >= 96 and hgt // max(1, len(idx)) >= 5
            rects = grid_layout(len(idx), cols, hgt, f"1x{len(idx)}" if poster else "auto", min_w=20, min_h=6)
            if rects is None:
                return False
            plans.append((sec, idx, hgt, rects, poster))
        if footer_line:  # e.g. the ML page's chapter strip, along the bottom
            scr.text(rows - 1, max(0, (cols - len(footer_line)) // 2), footer_line, S.get(title_rgb), maxw=cols)
        for sec, idx, hgt, rects, poster in plans:
            if headings[sec]:
                scr.text(r, 1, headings[sec], S.get((200, 200, 200), bold=True), maxw=cols - 2)
                r += 1
            for i, rc in zip(idx, rects):
                rc.r += r
                self.draw_panel(scr, rc, panels[i], i, pal[i], footer, False, f, row=poster)
            r += hgt
        return True

    def draw_panel(self, scr: Screen, rect: Rect, panel: Panel, idx: int, rgb, footer: int, focus: bool, f: Features,
                   row: bool = False):
        S = self.styles
        border = S.get(rgb, dim=True)
        title = S.get(rgb, bold=True)
        main = S.get(rgb)
        aux = S.get(rgb, dim=True)
        text = S.get((235, 235, 235), bold=True)
        sub = S.get((150, 150, 150))
        r0, c0, h, w = rect.r, rect.c, rect.h, rect.w
        if h < 3 or w < 6:
            return

        scr.text(r0, c0, "╭" + "─" * (w - 2) + "╮", border)
        for rr in range(r0 + 1, r0 + h - 1):
            scr.text(rr, c0, "│", border)
            scr.text(rr, c0 + w - 1, "│", border)
        scr.text(r0 + h - 1, c0, "╰" + "─" * (w - 2) + "╯", border)
        verdict = getattr(panel, "verdict", "")
        if verdict and w >= len(verdict) + 8:
            tag = f" {verdict} "
            scr.text(r0 + h - 1, c0 + w - 2 - len(tag), tag, S.get(VERDICT_RGB.get(verdict, (200, 200, 200)), bold=True))

        meter_w = 8 if w >= 40 else 0
        label = f" {idx + 1} {panel.title} "
        scr.text(r0, c0 + 2, label, title, maxw=w - 4 - (meter_w + 3 if meter_w else 0))
        if meter_w:
            filled = int(round(max(0.0, min(1.0, panel.level)) * meter_w))
            mc = c0 + w - 3 - meter_w
            scr.text(r0, mc - 1, " ", border)
            scr.text(r0, mc, "█" * filled, main)
            scr.text(r0, mc + filled, "░" * (meter_w - filled), aux)
            scr.text(r0, mc + meter_w, " ", border)
        if row and getattr(panel, "row_layout", False) and not focus and w >= 96 and h >= 3:
            self.draw_row(scr, rect, panel, rgb, footer)
            return

        inner_w = w - 4
        lines: list[tuple[str, int]] = []
        if footer >= 1:
            lines.append((panel.formula, text))
        if footer >= 2 and getattr(panel, "desc", ""):  # the distributions: what it describes, and its example
            lines += [(panel.desc, S.get((235, 235, 235))), (f"e.g. {panel.example}", main)]
        elif footer >= 2 and panel.identity:
            lines.append((panel.identity, sub))
        if footer >= 1:
            lines.append((panel.live(), main))
        if focus:
            lines += [("", sub)] + [(line, sub) for line in textwrap.wrap("sound: " + panel.sound, max(20, inner_w))[:2]]
            lines.append(("drive: " + drive_label(panel.drive, f) + f"   level {panel.level:.2f}", sub))
            tuned = panel.tuning_summary()
            lines.append(("tuned: " + tuned if tuned else "tuned: defaults (add a [tune." + panel.key + "] section)", sub))
            if verdict and getattr(panel, "truth", ""):
                wrapped = textwrap.wrap(f"physics check, {verdict}: {panel.truth}", max(20, inner_w))
                lines += [(line, sub) for line in wrapped[:3]]
        plot_h = h - 2 - len(lines) - (1 if lines else 0)
        while plot_h < 2 and lines:
            lines.pop(1 if len(lines) > 1 else 0)
            plot_h = h - 2 - len(lines) - (1 if lines else 0)
        if plot_h < 1:
            return

        pr, pc, pw = r0 + 1, c0 + 2, inner_w
        if getattr(panel, "bank", False) is not False:  # the controls panel: sliders instead of a plot
            self.draw_slider_list(scr, Rect(pr, pc, plot_h, pw), panel.bank, rgb, None, False)
            plot_h_used = plot_h
        else:
            plot_h_used = 0
        if not plot_h_used:
            self.plot(scr, panel, pr, pc, plot_h, pw, rgb, focus)

        if lines:
            sep_r = pr + plot_h
            scr.text(sep_r, c0 + 1, "┄" * (w - 2), border)
            for i, (s, sty) in enumerate(lines):
                scr.text(sep_r + 1 + i, pc, s, sty, maxw=inner_w)

    # ------------------------------------------------------------ meters

    def meter_rows(self, f: Features) -> list[tuple[str, list[tuple[str, str, float, float, str]]]]:
        """Groups of (name, description, level, raw, extra) for the meter view."""
        lv, raw = f.levels, f.raw
        bands = []
        for name, (lo, hi, mode) in f.band_ranges.items():
            desc = f"{lo:g}–{hi:g} Hz" + (" peak" if mode == "peak" else "")
            db = f.band_db.get(name)
            bands.append((name, desc, lv.get(name, 0.0), raw.get(name, 0.0), f"{db:5.0f} dB" if db is not None else ""))
        spectrum = [
            ("rms", "loudness", lv["rms"], raw["rms"], ""),
            ("centroid", "brightness", lv["centroid"], raw["centroid"], f"{f.centroid_hz / 1000:4.1f} kHz"),
            ("rolloff", "85% rolloff", lv["rolloff"], raw["rolloff"], f"{f.rolloff_hz / 1000:4.1f} kHz"),
            ("flatness", "noisiness", lv["flatness"], raw["flatness"], ""),
            ("flux", "change", lv["flux"], raw["flux"], ""),
        ]
        hit = lambda k: "● hit" if f.onsets.get(k) else ""  # noqa: E731
        musical = [
            ("pitch", "bass note", lv["pitch"], raw["pitch"],
             f"{f.pitch_name} {f.pitch_hz:5.1f} Hz" if f.pitch_hz > 0 else "no note"),
            ("note", "pitch class", lv["note"], raw["note"], f.note_name),
            ("tonality", "one note dominates", lv["tonality"], raw["tonality"], ""),
            ("kick", "trigger", lv["kick"], raw["kick"], hit("kick")),
            ("snare", "trigger", lv["snare"], raw["snare"], hit("snare")),
            ("hat", "trigger", lv["hat"], raw["hat"], hit("hat")),
            ("phase", "beat position", lv["phase"], raw["phase"], f"BPM {f.bpm:.0f} {f.tempo_source}"),
        ]
        stereo = [(k, d, lv[k], raw[k], "") for k, d in
                  (("left", "loudness L"), ("right", "loudness R"), ("side", "L−R loudness"),
                   ("width", "0 mono · 1 wide"), ("balance", "0 L · 0.5 C · 1 R"))]
        return [("BANDS", bands), ("SPECTRUM", spectrum), ("MUSICAL", musical), ("STEREO", stereo)]

    def draw_meters(self, scr: Screen, rect: Rect, f: Features, pal, bank=None) -> None:
        S = self.styles
        head = S.get(pal[0], bold=True)
        sub = S.get((150, 150, 150))
        txt = S.get((235, 235, 235))
        groups = self.meter_rows(f)
        if bank is not None and bank.specs:
            groups.append(("SLIDERS", [(n, bank.specs[n].label or f"{bank.specs[n].lo:g} to {bank.specs[n].hi:g}",
                                        bank.norm(n), bank.norm(n), f"{bank.values[n]:g}") for n in bank.names]))
        lines: list[tuple] = []
        for gi, (title, rows) in enumerate(groups):
            lines.append(("head", title, gi))
            for row in rows:
                lines.append(("row", row, gi))
        usable = rect.h - 2
        ncols = max(1, -(-len(lines) // max(1, usable)))
        while ncols > 1 and rect.w // ncols < 58:
            ncols -= 1
        colw = rect.w // ncols
        per = -(-len(lines) // ncols)
        bar_w = max(8, min(30, colw - 52))
        scr.text(rect.r, rect.c + 1, "meters · live level (bar), smoothed and raw values · m to go back",
                 sub, maxw=rect.w - 2)
        for i, item in enumerate(lines):
            col, r = divmod(i, per)
            rr = rect.r + 1 + r
            if rr >= rect.r + rect.h:
                break
            c0 = rect.c + 1 + col * colw
            kind, data, gi = item
            color = pal[min(len(pal) - 1, gi * max(1, len(pal) // max(4, len(groups))))]
            if kind == "head":
                scr.text(rr, c0, data, head)
                continue
            name, desc, level, raw, extra = data
            fill = int(round(max(0.0, min(1.0, level)) * bar_w))
            scr.text(rr, c0, f"{name[:10]:10s}", txt)
            scr.text(rr, c0 + 11, "█" * fill, S.get(color))
            scr.text(rr, c0 + 11 + fill, "░" * (bar_w - fill), S.get(color, dim=True))
            scr.text(rr, c0 + 12 + bar_w, f"{level:4.2f} {raw:4.2f}", txt)
            scr.text(rr, c0 + 23 + bar_w, f"{extra:16s} {desc}", sub, maxw=max(0, colw - 24 - bar_w))

    def render(self, panels: list[Panel], f: Features, cols: int, rows: int, *, layout: str = "auto",
               footer: int = 2, focus: int | None = None, status: str = "", hints: bool = True,
               meters: bool = False, bank=None, tune=None, controls: bool = False,
               usage: dict | None = None) -> list[str]:
        """tune: a controls.TuneSession shown beside the focused panel. controls: the
        full-screen slider view. bank: the SliderBank (for that view and the meters)."""
        self.hits = []
        scr = Screen(cols, rows)
        S = self.styles
        pal = self.panel_palette(panels, f)
        top = 1 if rows > 10 else 0
        if top:
            left = f" mathwave · {status}"
            right = HINTS if hints else ""
            scr.text(0, 0, left, S.get(pal[0], bold=True), maxw=cols)
            if right and len(left) + len(right) + 2 < cols:
                scr.text(0, cols - len(right), right, S.get((130, 130, 130)))
        if controls:
            self.draw_controls(scr, Rect(top, 0, rows - top, cols), bank, usage, pal)
        elif meters:
            self.draw_meters(scr, Rect(top, 0, rows - top, cols), f, pal, bank)
        elif focus is not None and 0 <= focus < len(panels):
            area = Rect(top, 0, rows - top, cols)
            if tune is not None:
                if cols >= 100:
                    tw = min(62, max(44, cols // 3))
                    side = Rect(top, cols - tw, rows - top, tw)
                    area = Rect(top, 0, rows - top, cols - tw)
                else:
                    th = max(10, (rows - top) // 2)
                    side = Rect(rows - th, 0, th, cols)
                    area = Rect(top, 0, rows - top - th, cols)
                self.draw_tune(scr, side, tune, pal[focus])
            self.draw_panel(scr, area, panels[focus], focus, pal[focus], max(footer, 2), True, f)
        elif (layout in ("auto", "rows") and panels and getattr(panels[0], "page", None)
              and all(getattr(p, "page", None) is panels[0].page for p in panels)
              and self.draw_page(scr, panels, pal, top, cols, rows, footer, f, layout)):
            pass
        else:
            rects = grid_layout(len(panels), cols, rows - top, layout)
            if rects is None:
                msg = f"terminal too small for {len(panels)} panels: enlarge it, press 1-9, or set panels/layout"
                scr.text(rows // 2, max(0, (cols - len(msg)) // 2), msg, S.get(pal[0], bold=True))
            else:
                for i, (p, rc) in enumerate(zip(panels, rects)):
                    rc.r += top
                    self.draw_panel(scr, rc, p, i, pal[i], footer, False, f)
        return scr.lines(S, color=self.color_mode != "none")
