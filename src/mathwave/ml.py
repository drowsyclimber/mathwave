"""The ML page: nine machine learning algorithms, each one a small change to the one before.

After the reel by datasciencebrain (Deepak Jose, 2026-11-17): linear regression, logistic
regression, a decision tree, a random forest, gradient boosting, k nearest neighbours,
k-means, a neural network and an LLM, on the reel's examples (house sales, Titanic
passengers, iris flowers, GPT-2). Its closing idea is the LLM panel's full-screen view: inside,
an LLM is mostly that same line and bend, bend(x) = x·S(x).

The data is generated (seeded, so every run is the same) to match the reel's numbers: the
fitted line predicts $239k at 2,000 sq ft, the S-curve says 68% yes there, boosting goes
239 → 135 → 110 → 87 wrong of 623. The neural network is real: a 2-5-5-5-3 network trained once,
at first use, on the iris-like flowers. Which sound moves which part is a design proposal.

Diagram panels draw in data coordinates 0..1; the knn and k-means plots use the renderer's
square ("iso") coordinates so distances and the neighbour circle stay round.
"""

from __future__ import annotations

import math

import numpy as np

from .panels import BY_KEY, GROUPS, TAU, Panel, _lerp

GOLD = "#ffb23f"

PAGE = {
    "title": "9 machine learning algorithms",
    "subtitle": "each one a small change to the one before",
    "credit": "after a reel by @datasciencebrain",
    "title_rgb": (255, 178, 63),
    "theme": "ml",
    "sections": {"": ""},  # one group, no headings
    # the reel's row of chapter icons; plain numbers, since many terminal fonts lack circled digits
    "footer": "1 linear · 2 logistic · 3 tree · 4 forest · 5 boost · 6 knn · 7 k-means · 8 neural · 9 llm",
}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def segs(lines) -> tuple[np.ndarray, ...]:
    """[(x0, y0, x1, y1), …] → the four arrays a "segs" layer takes."""
    a = np.array(lines, dtype=np.float64).reshape(-1, 4)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def box(cx: float, cy: float, hw: float, hh: float, ex: float = 0.015, ey: float = 0.03) -> list:
    """A rectangle with cut corners (reads as rounded at braille resolution), as segments."""
    pts = [(cx - hw + ex, cy + hh), (cx + hw - ex, cy + hh), (cx + hw, cy + hh - ey), (cx + hw, cy - hh + ey),
           (cx + hw - ex, cy - hh), (cx - hw + ex, cy - hh), (cx - hw, cy - hh + ey), (cx - hw, cy + hh - ey)]
    return [(*pts[i], *pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def circle(cx: float, cy: float, r: float, n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, TAU, n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


class MLPanel(Panel):
    """A chapter of the reel: lowercase name, its one-liner, orange-gold first."""

    page = PAGE
    page_theme = "ml"
    family = ""
    accent = GOLD
    domain = (0.0, 1.0)
    yrange = (0.0, 1.0)

    @staticmethod
    def cells(x) -> int:
        """How many text cells wide the chart is (two braille dots per cell)."""
        return max(1, len(x) // 2)


# ---------------------------------------------------------------- the houses (1 and 2)

_rng = np.random.default_rng(239)
SIZES = np.sort(_rng.uniform(1050, 2950, 28))
_PRICE = 0.1225 * SIZES - 6.0 + _rng.normal(0, 26, SIZES.size)
_w0, _b0 = np.polyfit(SIZES, _PRICE, 1)
PRICES = _PRICE + (239.0 - (_w0 * 2000 + _b0))  # the full fit says $239k at 2,000 sq ft, as in the reel
SOLD = _rng.random(SIZES.size) < sigmoid((SIZES - 1812.0) / 250.0)  # sold above asking: yes / no


class LinReg(MLPanel):
    key = "linreg"
    title = "linear regression"
    formula = "y = w·x + b"
    identity = "closest straight line · house sales"
    default_drive = "max(sub, kick)"
    sound = ("Design proposal: every kick refits the line on a fresh resample of the houses and flashes the "
             "red residuals; the crosshairs read the price at 2,000 sq ft.")
    domain = (1000.0, 3000.0)
    yrange = (60.0, 440.0)
    KNOBS = {
        "flash": (0.35, "seconds the residuals flash after a kick"),
        "glide": (0.25, "seconds the line takes to move to its new fit"),
        "at": (2000.0, "the highlighted house, in sq ft"),
    }
    RANGES = {"flash": (0.0, 2.0, 0.05), "glide": (0.0, 2.0, 0.05), "at": (1000.0, 3000.0, 50.0)}

    def __init__(self, names=None):
        super().__init__(names)
        self.rng = np.random.default_rng(1)
        self.w, self.b = float(_w0), float(_b0 + 239.0 - (_w0 * 2000 + _b0))
        self.target = (self.w, self.b)
        self.flash_t = 0.0
        self.refits = 0

    def update(self, f, dt):
        super().update(f, dt)
        if f.onsets.get("kick"):
            idx = self.rng.integers(0, SIZES.size, SIZES.size)  # bootstrap: the same houses, resampled
            w, b = np.polyfit(SIZES[idx], PRICES[idx], 1)
            self.target = (float(w), float(b))
            self.flash_t = self.k["flash"]
            self.refits += 1
        else:
            self.flash_t = max(0.0, self.flash_t - dt)
        a = 1.0 if self.k["glide"] <= 0 else min(1.0, dt / self.k["glide"] * 3.0)
        self.w += (self.target[0] - self.w) * a
        self.b += (self.target[1] - self.b) * a

    def predict(self, x):
        return self.w * np.asarray(x, dtype=np.float64) + self.b

    def layers(self, x):
        fit = self.predict(SIZES)
        res = "red" if self.flash_t > 0 else "dim:red"
        at = self.k["at"]
        yhat = float(self.predict(at))
        return [("segs", (SIZES, PRICES, SIZES, fit), res),
                ("vline", at, "aux"), ("hline", yhat, "aux"),
                ("curve", self.predict(x), "main"),
                ("scatter", (SIZES, PRICES), "white"),
                ("dot", (at, yhat, 2.0), "main"),
                ("text", (at, yhat + 30, f"${yhat:,.0f}k", "c"), "main"),
                ("text", (1020, 425, "price"), "dim:grey"), ("text", (2980, 70, "sq ft", "r"), "dim:grey")]

    def live(self):
        return f"w={self.w:.4f} $k/ft²  b={self.b:+.0f}  ŷ({self.k['at']:,.0f})=${float(self.predict(self.k['at'])):,.0f}k"


class Logistic(MLPanel):
    key = "logreg"  # not "logistic": that key is the math page's logistic map
    title = "logistic regression"
    formula = "p = σ(w·x + b)"
    identity = "bend it into an S for yes or no"
    default_drive = "bass"
    sound = ("Design proposal: the bass steepens the S and pulls its threshold down, so the house at 2,000 sq ft "
             "goes from 68% yes toward certain.")
    domain = (1000.0, 3000.0)
    yrange = (-0.12, 1.12)
    KNOBS = {
        "x0": (1812.0, "threshold x₀ at level 0 (p = 50% there), in sq ft"),
        "shift": (400.0, "how far the bass moves the threshold down, in sq ft"),
        "w": (0.004, "steepness w at level 0, per sq ft"),
        "at": (2000.0, "the highlighted house, in sq ft"),
    }
    RANGES = {"x0": (1000.0, 3000.0, 10.0), "shift": (0.0, 1000.0, 10.0), "w": (0.0005, 0.02, 0.0005),
              "at": (1000.0, 3000.0, 50.0)}

    def __init__(self, names=None):
        super().__init__(names)
        self.p = {"w": 0.004, "x0": 1812.0}

    def update(self, f, dt):
        super().update(f, dt)
        self.p = {"w": self.k["w"] * (1.0 + self.level), "x0": self.k["x0"] - self.k["shift"] * self.level}

    def prob(self, x):
        return sigmoid(self.p["w"] * (np.asarray(x, dtype=np.float64) - self.p["x0"]))

    def layers(self, x):
        jitter = np.sin(SIZES * 0.37) * 0.035
        yes, no = SOLD, ~SOLD
        at = self.k["at"]
        p = float(self.prob(at))
        return [("hline", 0.0, "aux"), ("hline", 1.0, "aux"), ("vline", at, "aux"),
                ("curve", self.prob(x), "main"),
                ("scatter", (SIZES[no], 0.0 + jitter[no]), "white"),
                ("scatter", (SIZES[yes], 1.0 + jitter[yes]), "green"),
                ("dot", (at, p, 2.0), "main"),
                ("text", (at + 60, p - 0.08, f"{p:.0%} yes"), "main"),
                ("text", (1020, 1.08, "yes"), "green"), ("text", (1020, -0.04, "no"), "white")]

    def live(self):
        w, x0 = self.p["w"], self.p["x0"]
        return f"w={w:.4f} b={-w * x0:+.2f}  p({self.k['at']:,.0f})={float(self.prob(self.k['at'])):.0%} yes"


# ---------------------------------------------------------------- Titanic (3, 4, 5)

# Survival rates of the reel's tree (Titanic, 891 passengers): node → (label, share survived).
TREE = {
    "root": ("woman?", 0.38),
    "man": ("2nd or 3rd class?", 0.19), "woman": ("3rd class?", 0.74),
    "man_low": ("died", 0.14), "man_1st": ("died", 0.37),
    "woman_3rd": ("survived", 0.50), "woman_hi": ("survived", 0.95),
}
TREE_POS = {"root": (0.5, 0.86), "man": (0.25, 0.58), "woman": (0.75, 0.58),
            "man_low": (0.12, 0.2), "man_1st": (0.38, 0.2), "woman_3rd": (0.62, 0.2), "woman_hi": (0.88, 0.2)}
TREE_EDGES = [("root", "man", "no"), ("root", "woman", "yes"), ("man", "man_low", "yes"), ("man", "man_1st", "no"),
              ("woman", "woman_3rd", "yes"), ("woman", "woman_hi", "no")]
PATH = ["root", "woman", "woman_hi"]  # woman, 45, 2nd class


def gini(p: float) -> float:
    return 1.0 - p * p - (1.0 - p) ** 2


class Tree(MLPanel):
    key = "tree"
    title = "decision tree"
    formula = "G = 1 − Σₖ pₖ²"
    identity = "ask yes-or-no questions · woman, 45, 2nd class"
    default_drive = "snare"
    sound = "Design proposal: every snare hit moves the highlight one question further down the passenger's path."
    KNOBS = {"beats": (2.0, "beats before the highlight moves on by itself (no snares)")}
    RANGES = {"beats": (0.5, 16.0, 0.5)}

    def __init__(self, names=None):
        super().__init__(names)
        self.depth = 0
        self.age = 0.0

    def update(self, f, dt):
        super().update(f, dt)
        self.age += dt
        if f.onsets.get("snare") or self.age > self.k["beats"] * f.beat_period:
            self.depth = (self.depth + 1) % len(PATH)
            self.age = 0.0

    def layers(self, x):
        cells = self.cells(x)
        lit = set(PATH[: self.depth + 1])
        out = []
        lit_edges, edges = [], []
        for a, b, label in TREE_EDGES:
            (x0, y0), (x1, y1) = TREE_POS[a], TREE_POS[b]
            (lit_edges if a in lit and b in lit else edges).append((x0, y0 - 0.07, x1, y1 + 0.09))
            out.append(("text", ((x0 + x1) / 2 + (0.02 if x1 > x0 else -0.02), (y0 + y1) / 2,
                                 label, "l" if x1 > x0 else "r"), "dim:grey"))
        out = [("segs", segs(edges), "aux"), ("segs", segs(lit_edges), "main")] + out
        for node, (label, share) in TREE.items():
            cx, cy = TREE_POS[node]
            leaf = node not in ("root", "man", "woman")
            hw = min(0.12, (len(label) + 2) / 2 / cells)
            hh = 0.12 if leaf else 0.07
            style = "main" if node in lit else ("darkgreen" if leaf and share >= 0.5 else "aux")
            out.append(("segs", segs(box(cx, cy, hw, hh)), style))
            out.append(("text", (cx, cy + (0.05 if leaf else 0.0), label, "c"), "main" if node in lit else "white"))
            if leaf:  # who survived: a 2 × 6 dot grid, green the survivors' share
                gx = cx - hw * 0.7 + np.arange(6) * (hw * 1.4 / 5)
                xs, ys = np.repeat(gx[None, :], 2, 0).ravel(), np.repeat([cy - 0.03, cy - 0.08], 6)
                green = np.arange(12) < round(share * 12)
                out += [("scatter", (xs[green], ys[green]), "green"), ("scatter", (xs[~green], ys[~green]), "white")]
        return out

    def live(self):
        node = PATH[self.depth]
        label, share = TREE[node]
        return f"at {label!r}: survived {share:.0%}  G={gini(share):.2f}"


SURVIVE = 0.63  # the forest's share of trees voting "survived" for the reel's passenger


class Forest(MLPanel):
    key = "forest"
    title = "random forest"
    formula = "ŷ = mode(h₁(x), …, h₁₀₀(x))"
    identity = "a hundred trees vote · woman, 45, 2nd class"
    default_drive = "mid"
    sound = "Design proposal: the mids sway the trees, so the split of votes wobbles around the majority."
    KNOBS = {
        "trees": (100.0, "trees in the forest"),
        "share": (SURVIVE, "share voting survived at level 0.5"),
        "sway": (0.2, "how far the mids move the share (either way from it)"),
    }
    INT_KNOBS = {"trees"}
    RANGES = {"trees": (10.0, 200.0, 1.0), "share": (0.0, 1.0, 0.01), "sway": (0.0, 1.0, 0.05)}

    def __init__(self, names=None):
        super().__init__(names)
        self.rng = np.random.default_rng(100)
        self.u = np.zeros(0)
        self.votes = np.zeros(100, dtype=bool)

    def update(self, f, dt):
        super().update(f, dt)
        n = int(self.k["trees"])
        if len(self.u) != n:  # each tree's own threshold, evenly spread and shuffled: share q → q·n votes
            self.u = (self.rng.permutation(n) + 0.5) / n
        q = min(1.0, max(0.0, self.k["share"] + self.k["sway"] * (self.level - 0.5)))
        self.votes = self.u < q

    def layers(self, x):
        n = len(self.votes)
        cols = max(10, min(25, self.cells(x) - 4))
        rows = math.ceil(n / cols)
        out = []
        for i, v in enumerate(self.votes):
            r, c = divmod(i, cols)
            out.append(("text", (0.04 + 0.92 * c / max(1, cols - 1), 0.92 - 0.55 * r / max(1, rows - 1), "♣"),
                        "green" if v else "grey"))
        yes = int(self.votes.sum())
        w = max(4, self.cells(x) - 22)
        g = round(w * yes / max(1, n))
        verdict = "survived" if yes * 2 > n else "died"
        out += [("text", (0.02, 0.2, "votes "), "white"), ("text", (0.02 + 6 / self.cells(x), 0.2, "■" * g), "green"),
                ("text", (0.02 + (6 + g) / self.cells(x), 0.2, "■" * (w - g)), "grey"),
                ("text", (0.02, 0.06, f"survived {yes} · died {n - yes} → {verdict}"), "main")]
        return out

    def live(self):
        yes, n = int(self.votes.sum()), len(self.votes)
        return f"{yes} of {n} trees say survived → {'survived' if yes * 2 > n else 'died'}"


BOOST_STAGES = [(1, 239), (3, 135), (20, 110), (100, 87)]  # trees → passengers wrong, of 623


def boost_wrong(m: float) -> float:
    """Wrong answers after m trees: the reel's four stages, joined on a log scale."""
    m = min(max(1.0, m), 100.0)
    for (m0, w0), (m1, w1) in zip(BOOST_STAGES, BOOST_STAGES[1:]):
        if m <= m1:
            t = math.log(m / m0) / math.log(m1 / m0)
            return w0 + (w1 - w0) * t
    return BOOST_STAGES[-1][1]


class Boost(MLPanel):
    key = "boost"
    title = "gradient boosting"
    formula = "Fₘ(x) = Fₘ₋₁(x) + η·hₘ(x)"
    identity = "small trees fix the mistakes still left · 623 passengers"
    default_drive = "kick"
    sound = "Design proposal: every kick adds a tree and the wrong count drops; at 100 trees it starts over."
    KNOBS = {"eta": (0.1, "learning rate η (shown)"), "per_kick": (1.0, "trees each kick adds")}
    RANGES = {"eta": (0.01, 1.0, 0.01), "per_kick": (1.0, 20.0, 1.0)}
    INT_KNOBS = {"per_kick"}

    def __init__(self, names=None):
        super().__init__(names)
        self.m = 1.0
        self.hold = 0.0

    def update(self, f, dt):
        super().update(f, dt)
        if self.m >= 100:
            self.hold += dt
            if self.hold > 2 * f.beat_period:
                self.m, self.hold = 1.0, 0.0
        elif f.onsets.get("kick"):
            self.m = min(100.0, self.m + self.k["per_kick"])

    def layers(self, x):
        out = []
        stage = max(i for i, (m, _) in enumerate(BOOST_STAGES) if m <= self.m)
        for i, (m, wrong) in enumerate(BOOST_STAGES):
            cx = 0.125 + 0.25 * i
            out.append(("segs", segs(box(cx, 0.52, 0.09, 0.38)), "main" if i == stage else "grey"))
            out.append(("text", (cx, 0.95, f"{m} tree{'s' if m > 1 else ''}", "c"), "white"))
            out.append(("text", (cx, 0.06, f"{wrong} wrong", "c"), "main" if i == stage else "white"))
            n = round(wrong / 623 * 48)  # the wrong ones, as green dots, fewer each stage
            k = np.arange(n)
            out.append(("scatter", (cx - 0.06 + (k % 6) * 0.024, 0.84 - (k // 6) * 0.07), "green"))
        return out

    def live(self):
        return f"m={self.m:.0f} trees  η={self.k['eta']:g}  wrong={boost_wrong(self.m):.0f}/623"


# ---------------------------------------------------------------- neighbours and groups (6, 7)

_k = np.random.default_rng(5)
KNN_TEAL = np.clip(_k.normal([0.38, 0.32], 0.24, (26, 2)), -0.95, 0.95)
KNN_ORANGE = np.clip(_k.normal([-0.36, -0.3], 0.24, (26, 2)), -0.95, 0.95)


class KNN(MLPanel):
    key = "knn"
    title = "k nearest neighbours"
    formula = "ŷ = mode{ yᵢ : i ∈ N₅(x) }"
    identity = "the five closest points vote"
    default_drive = "highmid"
    sound = "Design proposal: the high mids push the query point round the middle, and its five nearest re-vote."
    KNOBS = {"k": (5.0, "neighbours that vote"), "speed": (1.2, "how fast the high mids move the query")}
    INT_KNOBS = {"k"}
    RANGES = {"k": (1.0, 15.0, 1.0), "speed": (0.0, 4.0, 0.1)}

    def __init__(self, names=None):
        super().__init__(names)
        self.theta = 0.6
        self.q = np.array([0.0, 0.0])
        self.near = np.zeros(0, dtype=int)
        self.radius = 0.0

    def update(self, f, dt):
        super().update(f, dt)
        self.theta += dt * (0.15 + self.k["speed"] * self.level)
        self.q = np.array([0.32 * math.cos(self.theta), 0.26 * math.sin(1.3 * self.theta)])
        pts = np.vstack([KNN_ORANGE, KNN_TEAL])
        d = np.hypot(*(pts - self.q).T)
        self.near = np.argsort(d)[: int(self.k["k"])]
        self.radius = float(d[self.near[-1]])

    def votes(self) -> tuple[int, int]:
        orange = int((self.near < len(KNN_ORANGE)).sum())
        return orange, len(self.near) - orange

    def layers(self, x):
        pts = np.vstack([KNN_ORANGE, KNN_TEAL])
        nb = pts[self.near]
        qx, qy = self.q
        cx, cy = circle(qx, qy, self.radius)
        out = [("iso_segs", (np.full(len(nb), qx), np.full(len(nb), qy), nb[:, 0], nb[:, 1]), "main"),
               ("iso", (cx, cy), "main"),
               ("iso_scatter", (KNN_TEAL[:, 0], KNN_TEAL[:, 1]), "teal"),
               ("iso_scatter", (KNN_ORANGE[:, 0], KNN_ORANGE[:, 1]), "orange"),
               ("iso_scatter", (np.r_[qx, qx + 0.02], np.r_[qy, qy + 0.02]), "white")]
        orange, teal = self.votes()
        n = len(self.near)
        for i in range(n):  # the vote strip: a dot per neighbour, two cells apart (a cell is 2 dots, 0.1 here)
            out.append(("iso_text", (-0.45 + i * 0.2, -0.98, "●"), "orange" if i < orange else "teal"))
        out.append(("iso_text", (-0.45 + n * 0.2, -0.98, f"→ {'orange' if orange > teal else 'teal'}"),
                    "orange" if orange > teal else "teal"))
        return out

    def live(self):
        orange, teal = self.votes()
        return f"k={len(self.near)}  orange {orange} · teal {teal} → {'orange' if orange > teal else 'teal'}"


# iris-like flowers: petal width, petal length (cm) for setosa, versicolor, virginica
_i = np.random.default_rng(1936)
IRIS = np.vstack([_i.normal([0.25, 1.46], [0.1, 0.17], (50, 2)), _i.normal([1.33, 4.26], [0.2, 0.47], (50, 2)),
                  _i.normal([2.03, 5.55], [0.27, 0.55], (50, 2))])
IRIS = np.clip(IRIS, [0.05, 0.9], [2.6, 7.0])
IRIS_CLASS = np.repeat([0, 1, 2], 50)
SPECIES = ["setosa", "versicolor", "virginica"]


def iris_iso(p: np.ndarray) -> np.ndarray:
    """Petal width / length (cm) to the square plot's −1..1."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([(p[..., 0] - 1.3) / 1.35, (p[..., 1] - 4.0) / 3.3], axis=-1)


class KMeans(MLPanel):
    key = "kmeans"
    title = "k-means"
    formula = "μⱼ = (1/|Cⱼ|)·Σ_{xᵢ ∈ Cⱼ} xᵢ"
    identity = "three centres find the groups, no answers given · iris"
    default_drive = "lowmid"
    sound = ("Design proposal: the low mids set how fast the centres walk to the middle of their groups; once "
             "they settle, a kick throws them somewhere new.")
    KNOBS = {"speed": (3.0, "how fast the centres move at full low mids"), "k": (3.0, "centres")}
    INT_KNOBS = {"k"}
    RANGES = {"speed": (0.1, 10.0, 0.1), "k": (2.0, 6.0, 1.0)}
    COLORS = ["yellow", "pink", "teal", "orange", "purple", "blue"]

    def __init__(self, names=None):
        super().__init__(names)
        self.rng = np.random.default_rng(3)
        self.pts = iris_iso(IRIS)
        self.reseed()

    def reseed(self) -> None:
        self.c = self.pts[self.rng.choice(len(self.pts), int(self.k["k"]), replace=False)].copy()
        self.moves = 0

    def labels(self) -> np.ndarray:
        d = ((self.pts[:, None, :] - self.c[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    def inertia(self) -> float:
        lab = self.labels()
        return float(((self.pts - self.c[lab]) ** 2).sum())

    def update(self, f, dt):
        super().update(f, dt)
        if len(self.c) != int(self.k["k"]):
            self.reseed()
        lab = self.labels()
        means = np.array([self.pts[lab == j].mean(0) if (lab == j).any() else self.c[j] for j in range(len(self.c))])
        step = means - self.c
        self.c += step * min(1.0, dt * (0.3 + self.k["speed"] * self.level))
        if float(np.abs(step).max()) > 1e-3:
            self.moves += 1
        elif f.onsets.get("kick"):
            self.reseed()

    def settled(self) -> bool:
        lab = self.labels()
        means = np.array([self.pts[lab == j].mean(0) if (lab == j).any() else self.c[j] for j in range(len(self.c))])
        return float(np.abs(means - self.c).max()) < 1e-3

    def layers(self, x):
        lab = self.labels()
        out = []
        # the zones' borders: where the nearest centre changes on a fine grid
        g = np.linspace(-0.98, 0.98, 110)
        gx, gy = np.meshgrid(g, g)
        d = (gx[..., None] - self.c[:, 0]) ** 2 + (gy[..., None] - self.c[:, 1]) ** 2
        zone = d.argmin(-1)
        edge = np.zeros_like(zone, dtype=bool)
        edge[:, 1:] |= zone[:, 1:] != zone[:, :-1]
        edge[1:, :] |= zone[1:, :] != zone[:-1, :]
        out.append(("iso_points", (gx[edge], gy[edge]), "dim:grey"))
        for j in range(len(self.c)):
            m = lab == j
            out.append(("iso_scatter", (self.pts[m, 0], self.pts[m, 1]), self.COLORS[j % len(self.COLORS)]))
        s = 0.05
        cx, cy = self.c[:, 0], self.c[:, 1]
        out.append(("iso_segs", (np.r_[cx - s, cx - s], np.r_[cy - s, cy + s], np.r_[cx + s, cx + s], np.r_[cy + s, cy - s]),
                    "white"))
        out += [("iso_text", (0.95, -1.0, "petal width →", "r"), "dim:grey"),
                ("iso_text", (-1.0, 1.0, "↑ petal length"), "dim:grey")]
        return out

    def live(self):
        state = "settled" if self.settled() else "moving"
        return f"k={len(self.c)}  inertia={self.inertia():.2f}  {state}"


# ---------------------------------------------------------------- the network (8)

NET_SIZES = [2, 5, 5, 5, 3]
_NET: dict = {}


def trained_net() -> list[tuple[np.ndarray, np.ndarray]]:
    """A 2-5-5-5-3 network (sigmoid hidden layers, softmax out) trained once on the iris-like flowers,
    by full-batch gradient descent. Deterministic; about a tenth of a second, the first time."""
    if "layers" in _NET:
        return _NET["layers"]
    rng = np.random.default_rng(8)
    X = (IRIS - IRIS.mean(0)) / IRIS.std(0)
    Y = np.eye(3)[IRIS_CLASS]
    Ws = [(rng.normal(0, 1.0 / math.sqrt(a), (a, b)), np.zeros(b)) for a, b in zip(NET_SIZES, NET_SIZES[1:])]
    m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in Ws]
    for _ in range(1500):
        acts = [X]
        for i, (W, b) in enumerate(Ws):
            z = acts[-1] @ W + b
            if i < len(Ws) - 1:
                acts.append(sigmoid(z))
            else:
                e = np.exp(z - z.max(1, keepdims=True))
                acts.append(e / e.sum(1, keepdims=True))
        grad = (acts[-1] - Y) / len(X)
        for i in range(len(Ws) - 1, -1, -1):
            W, b = Ws[i]
            gW, gb = acts[i].T @ grad, grad.sum(0)
            if i:
                grad = (grad @ W.T) * acts[i] * (1 - acts[i])
            mW, mb = m[i]
            mW[:] = 0.9 * mW + gW
            mb[:] = 0.9 * mb + gb
            Ws[i] = (W - 0.5 * mW, b - 0.5 * mb)
    _NET.update(layers=Ws, mean=IRIS.mean(0), std=IRIS.std(0))
    return Ws


def forward(x_cm: np.ndarray) -> list[np.ndarray]:
    """Activations of every layer for petal (width, length) in cm; the last is the softmax."""
    Ws = trained_net()
    a = [(np.asarray(x_cm, dtype=np.float64) - _NET["mean"]) / _NET["std"]]
    for i, (W, b) in enumerate(Ws):
        z = a[-1] @ W + b
        if i < len(Ws) - 1:
            a.append(sigmoid(z))
        else:
            e = np.exp(z - z.max())
            a.append(e / e.sum())
    return a


class Neural(MLPanel):
    key = "neural"
    title = "neural network"
    formula = "a = σ(W·x + b)"
    identity = "S-curves stacked in layers · iris"
    default_drive = "max(presence, air)"
    sound = ("Design proposal: brightness picks the flower: dull is a small petal (setosa), bright a large one "
             "(virginica); the paths that carry the answer light up.")
    KNOBS = {"glow": (0.15, "how strong a path must be to light up (|w·a|)")}
    RANGES = {"glow": (0.0, 2.0, 0.01)}
    OUT_COLORS = ["purple", "main", "teal"]

    def __init__(self, names=None):
        super().__init__(names)
        self.x = np.array([0.25, 1.46])
        self.acts = forward(self.x)

    def update(self, f, dt):
        super().update(f, dt)
        u = self.level
        self.x = np.array([_lerp(0.25, 2.1, u), _lerp(1.4, 5.8, u)])  # setosa … virginica petals
        self.acts = forward(self.x)

    def node_xy(self, layer: int, i: int) -> tuple[float, float]:
        n = NET_SIZES[layer]
        return 0.16 + 0.68 * layer / (len(NET_SIZES) - 1), 0.5 + (i - (n - 1) / 2) * 0.17

    def layers(self, x):
        Ws = trained_net()
        out = []
        groups: dict = {"blue": [], "red": [], "dim:grey": []}
        for li, (W, _) in enumerate(Ws):
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    x0, y0 = self.node_xy(li, i)
                    x1, y1 = self.node_xy(li + 1, j)
                    flow = W[i, j] * float(self.acts[li][i] if li else 1.0)
                    key = "dim:grey" if abs(flow) < self.k["glow"] else ("blue" if flow > 0 else "red")
                    groups[key].append((x0, y0, x1, y1))
        for key in ("dim:grey", "red", "blue"):
            if groups[key]:
                out.append(("segs", segs(groups[key]), key))
        for li, n in enumerate(NET_SIZES[:-1]):
            xs, ys = zip(*(self.node_xy(li, i) for i in range(n)))
            out.append(("scatter", (np.array(xs), np.array(ys)), "white"))
        probs = self.acts[-1]
        best = int(np.argmax(probs))
        for j in range(3):
            nx, ny = self.node_xy(len(NET_SIZES) - 1, j)
            out.append(("dot", (nx, ny, 2.4 if j == best else 1.5), self.OUT_COLORS[j]))
            out.append(("text", (nx + 0.04, ny, f"{probs[j]:.0%}"), self.OUT_COLORS[j] if j == best else "dim:grey"))
        for i, (name, v) in enumerate((("width", self.x[0]), ("length", self.x[1]))):
            nx, ny = self.node_xy(0, i)
            out.append(("text", (nx - 0.03, ny, f"{v:.1f}", "r"), "white"))
        return out

    def live(self):
        p = self.acts[-1]
        j = int(np.argmax(p))
        return f"petal {self.x[0]:.1f}×{self.x[1]:.1f} cm → {SPECIES[j]} {p[j]:.0%}"


# ---------------------------------------------------------------- the LLM (9)

WORDS = ["coffee", "tea", "water"]
BASE = np.array([0.43, 0.32, 0.11, 0.14])  # coffee, tea, water, the other 50,254 words


class LLM(MLPanel):
    key = "llm"
    title = "llm"
    formula = "P(next word) = softmax(W·h)"
    identity = "make it huge, train it on text · GPT-2"
    default_drive = "rms"
    sound = ("Design proposal: loudness is the temperature (loud spreads the odds out), brightness tips them "
             "from coffee toward tea. Full screen (9) shows the reel's ending: the same line, bent.")
    KNOBS = {"heat": (0.8, "how far loudness raises the temperature T"), "tilt": (1.5, "how far brightness favors tea")}
    RANGES = {"heat": (0.0, 3.0, 0.05), "tilt": (0.0, 5.0, 0.1)}

    def __init__(self, names=None):
        super().__init__(names)
        self.probs = BASE.copy()
        self.T = 1.0
        rng = np.random.default_rng(124)
        cols, rows = 10, 6
        self.nodes = np.array([(0.03 + 0.46 * c / (cols - 1), 0.28 + 0.56 * r / (rows - 1))
                               for c in range(cols) for r in range(rows)])
        lines = []
        for c in range(cols - 1):
            for _ in range(8):
                a, b = rng.integers(0, rows, 2)
                lines.append((*self.nodes[c * rows + a], *self.nodes[(c + 1) * rows + b], rng.random() < 0.5))
        self.links = lines

    def update(self, f, dt):
        super().update(f, dt)
        self.T = 1.0 + self.k["heat"] * self.level
        z = np.log(BASE)
        z = z + np.array([0.0, self.k["tilt"] * f.levels.get("centroid", 0.0), 0.0, 0.0])
        e = np.exp(z / self.T)
        self.probs = e / e.sum()

    def network(self, wide: bool = False) -> list:
        """The network: faint red/pink and blue-grey links between columns of nodes. wide: across the whole
        panel and fainter still (the full-screen view, under the magnifying glass)."""
        sx = (lambda v: 0.03 + (np.asarray(v) - 0.03) * (0.94 / 0.46)) if wide else (lambda v: v)  # noqa: E731
        red = [(sx(a), b, sx(c), d) for a, b, c, d, r in self.links if r]
        blue = [(sx(a), b, sx(c), d) for a, b, c, d, r in self.links if not r]
        return [("segs", segs(red), "dim:pink"), ("segs", segs(blue), "dim:blue"),
                ("pixels", (sx(self.nodes[:, 0]), self.nodes[:, 1]), "grey")]

    def layers(self, x):
        cells = self.cells(x)
        out = self.network()
        out.append(("text", (0.02, 0.97, "I would like a cup of ___"), "white"))
        bar_w = max(3, int(cells * 0.44) - 12)
        for i, word in enumerate(WORDS):
            y = 0.75 - i * 0.16
            n = max(1, round(self.probs[i] / 0.6 * bar_w))
            out.append(("text", (0.55, y, f"{word:6s} "), "main" if i == 0 else "white"))
            out.append(("text", (0.55 + 7 / cells, y, "█" * n + f" {self.probs[i]:.0%}"), "main" if i == 0 else "grey"))
        out.append(("text", (0.55, 0.27, "…and 50,254 more words"), "dim:grey"))
        out.append(("text", (0.02, 0.1, "124,439,808 numbers (GPT-2)"), "dim:grey"))
        return out

    def focus_layers(self, x):
        """The reel's ending: a magnifying glass over the network, and inside, the same line, bent."""
        out = self.network(wide=True)
        rx, ry = circle(0.0, 0.0, 0.62, 200)
        t = np.linspace(-1.0, 1.0, 60)
        line = (-0.45 + 0.35 * (t + 1) / 2, -0.25 + 0.4 * (t + 1) / 2)
        z = np.linspace(-3.0, 3.0, 80)
        bend = z * sigmoid(z)  # bend(x) = x·S(x)
        sx, sy = 0.05 + 0.42 * (z + 3) / 6, -0.25 + 0.14 * bend
        out += [("iso", (rx, ry), "main"), ("iso", (rx * 0.97, ry * 0.97), "main"),
                ("iso", line, "white"), ("iso", (sx, sy), "main"),
                ("iso_text", (0.0, 0.42, "inside: the same line, bent", "c"), "white"),
                ("iso_text", (0.0, -0.45, "bend(x) = x·S(x)", "c"), "main"),
                ("iso_text", (0.0, -0.95, f"coffee {self.probs[0]:.0%} · tea {self.probs[1]:.0%} · water {self.probs[2]:.0%}",
                              "c"), "grey")]
        return out

    def live(self):
        p = self.probs
        return f"T={self.T:.2f}  coffee {p[0]:.0%} · tea {p[1]:.0%} · water {p[2]:.0%}"


ML = [LinReg, Logistic, Tree, Forest, Boost, KNN, KMeans, Neural, LLM]
ML_ORDER = [cls.key for cls in ML]
BY_KEY.update({cls.key: cls for cls in ML})
GROUPS["ml"] = list(ML_ORDER)
