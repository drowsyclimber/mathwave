"""Tests for the ML page (nine machine learning algorithms, each a small change to the one before)."""

import collections
import subprocess
import sys

import numpy as np
import pytest

from mathwave import ml, synth
from mathwave.cli import page_list
from mathwave.config import load
from mathwave.dsp import Analyzer, Features
from mathwave.panels import BY_KEY, GROUPS, make_panels

from test_v04 import make_app, plain, run
from test_v05 import SHIPPED, cli_env, write_cfg

RATE = 44100
KEYS = ["linreg", "logreg", "tree", "forest", "boost", "knn", "kmeans", "neural", "llm"]


def features(t=37.0):
    an = Analyzer(RATE)
    return an.analyze(synth.render(t - np.arange(an.need)[::-1] / RATE), t)


def quiet(key, **tune):
    """A panel after one silent frame (every level 0)."""
    p = make_panels([key], {}, {key: {k: str(v) for k, v in tune.items()}} if tune else {})[0]
    p.update(Features(), 1 / 60)
    return p


# ---------------------------------------------------------------- the page


def test_page_registers_in_order_without_clashes():
    assert GROUPS["ml"] == KEYS
    assert all(BY_KEY[k] is cls for k, cls in zip(KEYS, ml.ML))
    keys = [k for g in ("math", "cern", "hole", "ml", "dist") for k in GROUPS[g]]
    assert [k for k, n in collections.Counter(keys).items() if n > 1] == []  # e.g. logistic stays the math page's
    assert BY_KEY["logistic"].__module__ == "mathwave.panels"


def test_ml_is_page_four():
    pages = page_list(load(SHIPPED))
    assert len(pages) == 5 and pages[3] == GROUPS["ml"] and pages[4] == GROUPS["dist"]


@pytest.mark.parametrize("key", KEYS)
def test_panel_constructs_updates_and_draws(key):
    p = make_panels([key], {}, {})[0]
    f = features()
    for _ in range(3):
        p.update(f, 1 / 60)
    layers = p.layers(np.linspace(p.domain[0], p.domain[1], 120))
    assert layers and all(len(layer) == 3 for layer in layers)
    assert p.formula and p.identity and p.live()
    assert p.accent == ml.GOLD and p.page_theme == "ml"


# ---------------------------------------------------------------- the reel's numbers


def test_houses():
    p = quiet("linreg")
    assert float(p.predict(2000)) == pytest.approx(239.0, abs=0.5)  # $239k at 2,000 sq ft
    assert "$239k" in p.live()
    f = Features()
    f.onsets["kick"] = True
    p.update(f, 1 / 60)
    assert p.refits == 1 and p.flash_t > 0  # a kick refits the line and flashes the residuals
    q = quiet("logreg")
    assert float(q.prob(2000)) == pytest.approx(0.68, abs=0.005) and "68% yes" in q.live()
    loud = make_panels(["logreg"], {}, {"logreg": {"min": "1", "max": "1"}})[0]
    loud.update(Features(), 1 / 60)
    assert float(loud.prob(2000)) > 0.9  # bass: steeper, lower threshold


def test_titanic():
    assert ml.gini(0.5) == pytest.approx(0.5) and ml.gini(1.0) == 0.0
    t = quiet("tree")
    f = Features()
    f.onsets["snare"] = True
    seen = [t.depth]
    for _ in range(3):
        t.update(f, 1 / 60)
        seen.append(t.depth)
    assert seen == [0, 1, 2, 0]  # each snare: one question further down woman, 45, 2nd class
    assert ml.PATH[-1] == "woman_hi" and ml.TREE["woman_hi"][0] == "survived"
    forest = quiet("forest")
    assert len(forest.votes) == 100 and forest.votes.sum() > 50  # the majority says survived
    assert [round(ml.boost_wrong(m)) for m, _ in ml.BOOST_STAGES] == [239, 135, 110, 87]
    b = quiet("boost")
    f = Features()
    f.onsets["kick"] = True
    b.update(f, 1 / 60)
    assert b.m == 2 and ml.boost_wrong(b.m) < 239


def test_neighbours_and_groups():
    k = quiet("knn")
    assert len(k.near) == 5 and sum(k.votes()) == 5 and k.radius > 0
    km = quiet("kmeans")
    before = km.inertia()
    f = Features()
    f.levels["lowmid"] = 1.0
    for _ in range(300):
        km.update(f, 1 / 30)
    assert km.inertia() < before and km.settled()
    sizes = np.bincount(km.labels(), minlength=3)
    assert sorted(sizes)[0] >= 30  # three real groups, not one centre left empty


def test_the_network_learned_the_flowers():
    pred = np.array([int(np.argmax(ml.forward(x)[-1])) for x in ml.IRIS])
    assert (pred == ml.IRIS_CLASS).mean() > 0.9
    n = quiet("neural")
    assert ml.SPECIES[int(np.argmax(n.acts[-1]))] == "setosa"  # dull: a small petal
    bright = make_panels(["neural"], {}, {"neural": {"min": "1", "max": "1"}})[0]
    bright.update(Features(), 1 / 60)
    assert ml.SPECIES[int(np.argmax(bright.acts[-1]))] == "virginica"


def test_next_word():
    p = quiet("llm")
    assert [round(v, 2) for v in p.probs[:3]] == [0.43, 0.32, 0.11]  # coffee, tea, water
    assert p.probs.sum() == pytest.approx(1.0)
    f = Features()
    f.levels.update(rms=1.0, centroid=1.0)
    p.update(f, 1 / 60)
    assert p.probs[1] > 0.32  # brightness tips toward tea
    texts = [v[2] for kind, v, _ in p.focus_layers(np.linspace(0, 1, 100)) if kind.endswith("text")]
    assert "bend(x) = x·S(x)" in texts  # the reel's ending, full screen


# ---------------------------------------------------------------- on screen and on the command line


def test_page_on_screen(tmp_path):
    app, _ = make_app(tmp_path)
    app.page = 3
    run(app, 20)
    lines = plain(app.draw(168, 50, "demo"))
    text = "\n".join(lines)
    assert "page 4/5" in text and "theme ml" in text
    assert "9 machine learning algorithms" in lines[1] and "small change to the one before" in lines[1]
    assert "1 linear · 2 logistic" in lines[-1]  # the chapter strip
    for cls in ml.ML:
        assert cls.title in text
    assert "I would like a cup of ___" in text and "woman?" in text and "239 wrong" in text


def test_small_terminal_silence_and_focus(tmp_path):
    app, _ = make_app(tmp_path)
    app.page = 3
    for k in range(120):
        app.step(np.zeros(app.an.need), 40.0 + k / 60, 1 / 60)
    assert all(p.level < 0.05 for p in app.panels)
    assert len(plain(app.draw(80, 24, "demo"))) == 24
    app.focus = 8
    text = "\n".join(plain(app.draw(120, 40, "demo")))
    assert "bend(x) = x·S(x)" in text and "the same line, bent" in text


def test_cli(tmp_path):
    env = cli_env(tmp_path)
    path = write_cfg(tmp_path, "")
    run_ = lambda *a: subprocess.run([sys.executable, "-m", "mathwave", "-p", path, *a],  # noqa: E731
                                     capture_output=True, text=True, env=env, check=True).stdout
    out = run_("--panels", "ml", "--dump", "20", "--size", "168x50", "--no-color")
    assert "9 llm" in out and "theme ml" in out
    out = run_("--page", "4", "--dump", "20", "--size", "168x50", "--no-color")
    assert "page 4/5" in out and "9 machine learning algorithms" in out
    out = run_("--page", "4", "--formulas")
    assert "1. linear regression" in out and "P(next word) = softmax(W·h)" in out
    out = run_("--list-knobs", "knn")
    assert "[tune.knn]" in out and "speed" in out
    out = run_("--list-panels")
    assert "ML page (panels = ml):" in out and "logreg" in out



def test_titles_follow_the_palette():
    import re
    from mathwave.dist import DIST
    from mathwave.render import Renderer
    f = Features()
    for classes, gold in ((ml.ML, (255, 178, 63)), (DIST, (245, 197, 24))):
        panels = [cls() for cls in classes]
        for p in panels:
            p.update(f, 1 / 60)

        def title(theme):
            line = Renderer(theme).render(panels, f, 168, 50)[1]
            return tuple(int(v) for v in re.findall(r"38;2;(\d+);(\d+);(\d+)", line)[0])

        assert title(panels[0].page_theme) == gold  # the page's own theme: its own title color
        assert title("ocean") == (0x3d, 0x7c, 0xff)  # any other theme: the palette's first color
