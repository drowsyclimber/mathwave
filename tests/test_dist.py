"""Tests for the distributions page (eight probability distributions, one example each)."""

import subprocess
import sys

import numpy as np
import pytest

from mathwave import dist, synth
from mathwave.cli import page_list
from mathwave.config import load
from mathwave.dsp import Analyzer, Features
from mathwave.panels import BY_KEY, GROUPS, expand, make_panels

from test_v04 import make_app, plain, run
from test_v05 import SHIPPED, cli_env, write_cfg

RATE = 44100
KEYS = ["normal", "uniform", "exponential", "lognormal", "bernoulli", "binomial", "poisson", "geometric"]
CONTINUOUS, DISCRETE = KEYS[:4], KEYS[4:]
# Each panel's plotted range is chosen to hold at least 98% of its probability at every level.
TOL = 0.02


def features(t=37.0):
    an = Analyzer(RATE)
    return an.analyze(synth.render(t - np.arange(an.need)[::-1] / RATE), t)


def at_level(key, level):
    """A panel with its drive forced to one level (min = max = level)."""
    p = make_panels([key], {}, {key: {"min": str(level), "max": str(level)}})[0]
    p.update(Features(), 1 / 60)
    return p


# ---------------------------------------------------------------- the page


def test_page_registers_in_order():
    assert GROUPS["dist"] == KEYS
    assert all(BY_KEY[k] is cls for k, cls in zip(KEYS, dist.DIST))
    assert expand(["dist"]) == KEYS
    assert [cls.family for cls in dist.DIST] == ["continuous"] * 4 + ["discrete"] * 4


def test_default_pages_end_with_dist():
    pages = page_list(load(SHIPPED))
    assert len(pages) == 5 and pages[-1] == GROUPS["dist"]  # math, cern, hole, ml, dist


def test_pages_line_accepts_dist(tmp_path):
    cfg = load(write_cfg(tmp_path, "[general]\npages = math | cern | hole | dist\n"))
    assert cfg.pages[-1] == ["dist"]
    assert [p.key for p in make_panels(cfg.pages[-1], {}, {})] == KEYS


# ---------------------------------------------------------------- every panel


@pytest.mark.parametrize("key", KEYS)
def test_panel_constructs_updates_and_draws(key):
    p = make_panels([key], {}, {})[0]
    f = features()
    for _ in range(3):
        p.update(f, 1 / 60)
    layers = p.layers(np.linspace(p.domain[0], p.domain[1], 300))
    kinds = [layer[0] for layer in layers]
    assert "dot" in kinds  # the poster's highlight marker
    assert ("fill" in kinds and "curve" in kinds) if key in CONTINUOUS else "bars" in kinds
    dot_style = next(style for kind, _, style in layers if kind == "dot")
    assert dot_style == ("main" if key in CONTINUOUS else "white")  # accent on curves, white on bars
    assert p.live() and p.formula and p.desc and p.example
    assert p.accent == dist.ACCENTS[key]


@pytest.mark.parametrize("key", CONTINUOUS)
@pytest.mark.parametrize("level", [0.0, 0.5, 1.0])
def test_curves_integrate_to_one(key, level):
    p = at_level(key, level)
    x = np.linspace(p.domain[0], p.domain[1], 20001)
    area = np.trapezoid(p.density(x), x) if hasattr(np, "trapezoid") else np.trapz(p.density(x), x)
    assert area == pytest.approx(1.0, abs=TOL)
    # the printed area left of the dot is that same area
    left = x <= p.dot_x
    part = np.trapezoid(p.density(x[left]), x[left]) if hasattr(np, "trapezoid") else np.trapz(p.density(x[left]), x[left])
    assert part == pytest.approx(p.cdf(p.dot_x), abs=TOL)


@pytest.mark.parametrize("key", DISCRETE)
@pytest.mark.parametrize("level", [0.0, 0.5, 1.0])
def test_bars_sum_to_one(key, level):
    p = at_level(key, level)
    assert float(p.pmf.sum()) == pytest.approx(1.0, abs=TOL)
    h = p.heights()
    assert h.max() <= 0.85 + 1e-9 and (h >= 0).all()
    # heights are probabilities on one fixed scale: their ratios are the probabilities'
    i, j = int(np.argmax(p.pmf)), p.mark
    assert h[i] * p.pmf[j] == pytest.approx(h[j] * p.pmf[i])


def test_the_music_moves_the_shapes():
    quiet, loud = at_level("normal", 0.0), at_level("normal", 1.0)
    assert loud.p["σ"] > quiet.p["σ"]  # loud: wider, flatter bell
    assert loud.density(np.array([0.0]))[0] < quiet.density(np.array([0.0]))[0]
    lo, hi = at_level("uniform", 0.0), at_level("uniform", 1.0)
    assert hi.p["b"] - hi.p["a"] > lo.p["b"] - lo.p["a"]
    assert hi.density(np.array([0.0]))[0] < lo.density(np.array([0.0]))[0]  # 1/(b − a) falls as it widens
    lo, hi = at_level("exponential", 0.0), at_level("exponential", 1.0)
    assert hi.p["λ"] > lo.p["λ"] and hi.cdf(hi.dot_x) > lo.cdf(lo.dot_x)  # steeper: more area left of the dot
    lo, hi = at_level("lognormal", 0.0), at_level("lognormal", 1.0)
    mode = lambda p: np.exp(p.p["μ"] - p.p["σ"] ** 2)  # noqa: E731
    assert mode(hi) < mode(lo)  # the peak slides left, the tail grows
    lo, hi = at_level("bernoulli", 0.0), at_level("bernoulli", 1.0)
    assert lo.pmf[1] == pytest.approx(lo.pmf[0] / 2) and hi.pmf[1] > hi.pmf[0]  # yes half of no, then taller
    lo, hi = at_level("binomial", 0.0), at_level("binomial", 1.0)
    assert lo.n == 20 and hi.mark > lo.mark
    lo, hi = at_level("poisson", 0.0), at_level("poisson", 1.0)
    assert hi.mark > lo.mark
    lo, hi = at_level("geometric", 0.0), at_level("geometric", 1.0)
    assert lo.p["p"] == pytest.approx(1 / 6) and hi.pmf[0] > lo.pmf[0] and hi.mark < lo.mark


def test_a_kick_runs_a_bernoulli_trial():
    p = make_panels(["bernoulli"], {}, {})[0]
    f = Features()
    f.onsets["kick"] = True
    p.update(f, 1 / 60)
    assert p.trials == 1 and p.outcome in (0, 1) and p.flash_t > 0
    dot = next(val for kind, val, _ in p.layers(np.linspace(0, 2, 50)) if kind == "dot")
    assert dot[0] == p.outcome + 0.5  # the dot flashes over the outcome


@pytest.mark.parametrize("key", KEYS)
def test_tune_section_and_knobs(key):
    p = make_panels([key], {}, {key: {"drive": "rms", "gain": "2", "threshold": "0.1", "curve": "1.5",
                                      "min": "0.1", "max": "0.9", "decay_ms": "300"}})[0]
    assert p.drive == "rms" and p.tune.gain == 2 and p.tune.lo == 0.1 and p.tune.hi == 0.9
    knob = next(iter(p.KNOBS))
    lo, hi, _ = p.RANGES[knob]
    q = make_panels([key], {}, {key: {knob: str((lo + hi) / 2)}})[0]
    assert q.k[knob] == pytest.approx((lo + hi) / 2, abs=0.5 if knob in q.INT_KNOBS else 1e-9)


# ---------------------------------------------------------------- on screen and on the command line


def test_page_on_screen_reads_as_the_poster(tmp_path):
    app, _ = make_app(tmp_path)
    for _ in range(4):
        app.key("n", 0)
    assert app.page == 4 and [p.key for p in app.panels] == KEYS
    run(app, 30)
    lines = plain(app.draw(168, 50, "demo"))
    text = "\n".join(lines)
    assert "page 5/5" in text and "theme dist" in text
    assert "Probability Distributions" in lines[1] and "one example each" in lines[1]
    assert "CONTINUOUS · area under the curve = probability" in text
    assert "DISCRETE · bar height = probability" in text
    for cls in dist.DIST:
        assert cls.name in text and cls.desc in text and f"e.g. {cls.example}" in text
    assert text.index("CONTINUOUS") < text.index("1 Normal") < text.index("DISCRETE") < text.index("5 Bernoulli")


def test_small_terminal_and_silence(tmp_path):
    app, _ = make_app(tmp_path)
    app.page = 4
    for k in range(180):  # three seconds of silence after the demo: every level settles to zero
        app.step(np.zeros(app.an.need), 40.0 + k / 60, 1 / 60)
    assert all(p.level < 0.05 for p in app.panels)
    assert app.panels[4].p["p"] == pytest.approx(1 / 3, abs=0.03)  # Bernoulli back at rest: yes half of no
    lines = plain(app.draw(80, 24, "demo"))
    assert len(lines) == 24 and "Probability Distributions" in lines[1] and "8 Geometric" in "\n".join(lines)
    app.focus = 0  # 1: the normal panel full screen, its formula and example spelled out
    text = "\n".join(plain(app.draw(80, 24, "demo")))
    assert "Normal" in text and "sensor noise" in text


def test_a_picked_theme_wins(tmp_path):
    app, _ = make_app(tmp_path)
    app.page = 4
    assert app.page_theme() == "dist"
    app.key("t", 0)  # picking a theme: it shows on this page too
    assert app.theme_picked and app.page_theme() == app.cfg.theme
    app.page = 0
    assert app.page_theme() == app.cfg.theme


def test_cli_panels_page_and_formulas(tmp_path):
    env = cli_env(tmp_path)
    path = write_cfg(tmp_path, "")
    run_ = lambda *a: subprocess.run([sys.executable, "-m", "mathwave", "-p", path, *a],  # noqa: E731
                                     capture_output=True, text=True, env=env, check=True).stdout
    out = run_("--panels", "dist", "--dump", "20", "--size", "168x50", "--no-color")
    assert "page 1/1" not in out and "8 Geometric" in out and "theme dist" in out
    out = run_("--page", "5", "--dump", "20", "--size", "168x50", "--no-color")
    assert "page 5/5" in out and "Probability Distributions" in out
    out = run_("--page", "5", "--formulas")
    assert "1. Normal" in out and "8. Geometric" in out and "λᵏ·e^(−λ) / k!" in out
    out = run_("--list-knobs", "poisson")
    assert "[tune.poisson]" in out and "lam_max" in out
    out = run_("--list-panels")
    assert "Distributions page (panels = dist):" in out and "rolls to a six" in out


def test_grid_by_default_poster_rows_on_request(tmp_path):
    app, _ = make_app(tmp_path)
    app.page = 4
    run(app, 10)
    lines = plain(app.draw(168, 50, "demo"))
    # a grid like the other pages: the four continuous panels side by side, then the four discrete
    assert any("1 Normal" in ln and "4 Log-normal" in ln for ln in lines)
    assert any("5 Bernoulli" in ln and "8 Geometric" in ln for ln in lines)
    assert any("e.g. emails / hour" in ln for ln in lines)
    app.cfg.layout = "rows"  # the poster's rows: one panel per row, its description beside the chart
    lines = plain(app.draw(168, 50, "demo"))
    assert not any("1 Normal" in ln and "2 Uniform" in ln for ln in lines)
    assert any(ln.lstrip("│ ").startswith("f(x) = e^(−z²/2)") and "Symmetric bell" in ln for ln in lines)
    app.page = 0  # rows means nothing on other pages: their usual grid
    assert any("1 808" in ln and "2 " in ln.split("1 808", 1)[1] for ln in plain(app.draw(168, 50, "demo")))
