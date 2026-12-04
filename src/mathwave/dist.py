"""The Distributions page: eight probability distributions, one example each.

After the "Probability Distributions" poster reel by Data Science Foundry
(@datasciencefoundry, 2026-11-12, set to SEVER - "Legacy"). The reel is one static
poster shown for the whole track, so nothing here is sequenced: all eight panels play at
once, as rows of the poster, and the music moves their parameters.

The rule the page shows:
  continuous (normal, uniform, exponential, log-normal): area under the curve = probability.
    The area left of the dot is shaded and printed as P(X ≤ x).
  discrete (Bernoulli, binomial, Poisson, geometric): bar height = probability.
    Bars are drawn on a fixed probability scale, so their heights are comparable over time.

Which part of the music moves which parameter is a design proposal, not something in the
reel: each one was picked so its shape moves clearly (see the README table).
"""

from __future__ import annotations

import math

import numpy as np

from .panels import BY_KEY, GROUPS, Panel, _lerp

SQRT_TAU = math.sqrt(2.0 * math.pi)

# The page, as the poster has it. The renderer draws this header and a heading per family
# (continuous, discrete) when every panel on a page carries the same PAGE.
PAGE = {
    "title": "Probability Distributions",
    "subtitle": "eight of the most common · one example each",
    "credit": "after a poster by @DataScienceFoundry",
    "title_rgb": (245, 197, 24),  # golden-yellow
    "theme": "dist",
    "sections": {
        "continuous": "CONTINUOUS · area under the curve = probability",
        "discrete": "DISCRETE · bar height = probability",
    },
}

# Each panel's accent, as seen on the poster (descriptive hues, not measured values).
ACCENTS = {
    "normal": "#ff6b4a",       # orange-red / coral
    "uniform": "#f5c518",      # golden-yellow
    "exponential": "#a6e22e",  # lime / bright green
    "lognormal": "#2ec4b6",    # teal
    "bernoulli": "#22b8f0",    # bright cyan-blue
    "binomial": "#6f8cff",     # medium blue / periwinkle
    "poisson": "#b48cff",      # lavender-purple
    "geometric": "#ff6fb5",    # pink / magenta-rose
}


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class DistPanel(Panel):
    """A row of the poster: name and formula, the chart, a description and its example."""

    page = PAGE
    page_theme = "dist"
    row_layout = True  # the renderer lays it out like the poster's row when there is room
    family = "continuous"
    name = ""
    desc = ""
    example = ""

    def __init__(self, names=None):
        super().__init__(names)
        self.accent = ACCENTS[self.key]
        self.identity = f"{self.desc} · e.g. {self.example}"  # the stacked layout's second line


# ---------------------------------------------------------------- continuous


class Continuous(DistPanel):
    """A density curve. The area left of the dot is shaded, and that area is P(X ≤ x)."""

    family = "continuous"
    dot_x = 0.0  # where the dot sits, set by update()

    def density(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def cdf(self, x: float) -> float:
        raise NotImplementedError

    def layers(self, x):
        y = self.density(x)
        shade = np.where(x <= self.dot_x, y, np.nan)
        dy = float(self.density(np.array([self.dot_x]))[0])
        return [("fill", shade, "aux"), ("hline", 0.0, "aux"), ("curve", y, "main"),
                ("dot", (self.dot_x, dy), "main")]

    def area(self) -> str:
        return f"P(X≤{self.dot_x:.2f})={self.cdf(self.dot_x):.2f}"


class Normal(Continuous):
    key = "normal"
    title = name = "Normal"
    formula = "f(x) = e^(−z²/2) / (σ√(2π)),  z = (x − μ)/σ"
    desc = "Symmetric bell, set by μ and σ"
    example = "sensor noise"
    default_drive = "rms"
    sound = ("Design proposal: loudness widens the bell (σ: quiet is narrow and tall, loud is wide and flat), "
             "the bass note moves its centre μ, and brightness slides the dot down the right-hand slope.")
    domain = (-4.0, 4.0)
    yrange = (-0.04, 1.25)
    KNOBS = {
        "mu_span": (1.0, "how far μ moves either way with the bass note"),
        "sigma_min": (0.35, "σ at level 0 (quiet: narrow, tall)"),
        "sigma_max": (1.0, "σ at level 1 (loud: wide, flat)"),
        "z_min": (0.4, "dot at μ + zσ: z when the sound is dark"),
        "z_max": (1.8, "z when the sound is bright"),
    }
    RANGES = {"mu_span": (0.0, 2.0, 0.05), "sigma_min": (0.1, 1.5, 0.01), "sigma_max": (0.2, 2.0, 0.01),
              "z_min": (0.0, 3.0, 0.05), "z_max": (0.0, 3.0, 0.05)}

    def __init__(self, names=None):
        super().__init__(names)
        self.p = {"μ": 0.0, "σ": 0.35, "z": 0.4}
        self.dot_x = 0.14

    def update(self, f, dt):
        super().update(f, dt)
        k = self.k
        pitch = f.levels.get("pitch", 0.0)
        mu = k["mu_span"] * (2.0 * pitch - 1.0) if pitch > 0 else 0.0  # silence (no note): centred
        sigma = max(1e-3, _lerp(k["sigma_min"], k["sigma_max"], self.level))
        z = _lerp(k["z_min"], k["z_max"], f.levels.get("centroid", 0.0))
        self.p = {"μ": mu, "σ": sigma, "z": z}
        self.dot_x = mu + z * sigma

    def density(self, x):
        mu, s = self.p["μ"], self.p["σ"]
        z = (np.asarray(x, dtype=np.float64) - mu) / s
        return np.exp(-z * z / 2.0) / (s * SQRT_TAU)

    def cdf(self, x):
        return normal_cdf((x - self.p["μ"]) / self.p["σ"])

    def live(self):
        return f"μ={self.p['μ']:+.2f} σ={self.p['σ']:.2f}  {self.area()}"


class Uniform(Continuous):
    key = "uniform"
    title = name = "Uniform"
    formula = "f(x) = 1/(b − a)  for a < x < b"
    desc = "Flat: every value as likely"
    example = "rounding error"
    default_drive = "bass"
    sound = ("Design proposal: the bass widens the interval [a, b]; the top 1/(b − a) drops as it widens, so the "
             "area stays 1. The dot rides the top edge, near the right-hand corner, once per beat.")
    domain = (-3.0, 3.0)
    yrange = (-0.04, 1.12)
    KNOBS = {
        "w_min": (1.0, "width b − a at level 0"),
        "w_max": (5.0, "width b − a at level 1"),
    }
    RANGES = {"w_min": (0.2, 5.8, 0.1), "w_max": (0.2, 5.8, 0.1)}

    def __init__(self, names=None):
        super().__init__(names)
        self.p = {"a": -0.5, "b": 0.5, "q": 0.6}
        self.dot_x = 0.1

    def update(self, f, dt):
        super().update(f, dt)
        w = max(0.05, _lerp(self.k["w_min"], self.k["w_max"], self.level))
        q = 0.6 + 0.35 * f.levels.get("phase", 0.0)  # along the top, toward the right-hand corner
        self.p = {"a": -w / 2, "b": w / 2, "q": q}
        self.dot_x = -w / 2 + q * w

    def density(self, x):
        a, b = self.p["a"], self.p["b"]
        x = np.asarray(x, dtype=np.float64)
        return np.where((x > a) & (x < b), 1.0 / (b - a), 0.0)

    def cdf(self, x):
        a, b = self.p["a"], self.p["b"]
        return min(1.0, max(0.0, (x - a) / (b - a)))

    def live(self):
        a, b = self.p["a"], self.p["b"]
        return f"a={a:+.2f} b={b:+.2f} 1/(b−a)={1 / (b - a):.2f}  {self.area()}"


class Exponential(Continuous):
    key = "exponential"
    title = name = "Exponential"
    formula = "f(x) = λ·e^(−λx)  for x > 0"
    desc = "Waiting time to the next event"
    example = "next email"
    default_drive = "kick"
    sound = ("Design proposal: every kick raises the rate λ, so the curve decays faster (steeper), then it "
             "relaxes back. The dot stays at x = x_dot and slides down as the curve steepens.")
    domain = (0.0, 5.0)
    yrange = (-0.06, 3.2)
    KNOBS = {
        "lam_min": (1.0, "rate λ at level 0 (keep ≥ 1 so the panel holds the curve)"),
        "lam_max": (3.0, "rate λ at level 1, on a kick"),
        "x_dot": (0.8, "where the dot sits, in units of x"),
    }
    RANGES = {"lam_min": (0.2, 6.0, 0.05), "lam_max": (0.2, 8.0, 0.05), "x_dot": (0.05, 4.9, 0.05)}

    def __init__(self, names=None):
        super().__init__(names)
        self.p = {"λ": 1.0}
        self.dot_x = 0.8

    def update(self, f, dt):
        super().update(f, dt)
        self.p = {"λ": max(1e-3, _lerp(self.k["lam_min"], self.k["lam_max"], self.level))}
        self.dot_x = self.k["x_dot"]

    def density(self, x):
        lam = self.p["λ"]
        x = np.asarray(x, dtype=np.float64)
        return np.where(x >= 0, lam * np.exp(-lam * np.maximum(x, 0.0)), 0.0)

    def cdf(self, x):
        return 1.0 - math.exp(-self.p["λ"] * max(0.0, x))

    def live(self):
        return f"λ={self.p['λ']:.2f}  mean={1 / self.p['λ']:.2f}  {self.area()}"


class LogNormal(Continuous):
    key = "lognormal"
    title = name = "Log-normal"
    formula = "f(x) = e^(−z²/2) / (xσ√(2π)),  z = (ln x − μ)/σ"
    desc = "Skewed right; log is normal"
    example = "incomes"
    default_drive = "lowmid"
    sound = ("Design proposal: the low mids raise σ, so the peak slides left and the right-hand tail grows "
             "longer. The dot sits down the right-hand slope, well below the peak.")
    domain = (0.0, 8.0)
    yrange = (-0.04, 1.3)
    KNOBS = {
        "mu": (0.3, "μ, the mean of ln x"),
        "sigma_min": (0.25, "σ at level 0 (nearly symmetric)"),
        "sigma_max": (0.75, "σ at level 1 (skewed, long tail)"),
        "x_dot": (2.2, "where the dot sits, in units of x"),
    }
    RANGES = {"mu": (-1.0, 1.0, 0.05), "sigma_min": (0.05, 1.5, 0.01), "sigma_max": (0.05, 1.5, 0.01),
              "x_dot": (0.1, 7.9, 0.05)}

    def __init__(self, names=None):
        super().__init__(names)
        self.p = {"μ": 0.3, "σ": 0.25}
        self.dot_x = 2.2

    def update(self, f, dt):
        super().update(f, dt)
        k = self.k
        self.p = {"μ": k["mu"], "σ": max(1e-3, _lerp(k["sigma_min"], k["sigma_max"], self.level))}
        self.dot_x = k["x_dot"]

    def density(self, x):
        mu, s = self.p["μ"], self.p["σ"]
        x = np.asarray(x, dtype=np.float64)
        pos = np.maximum(x, 1e-12)
        z = (np.log(pos) - mu) / s
        return np.where(x > 0, np.exp(-z * z / 2.0) / (pos * s * SQRT_TAU), 0.0)

    def cdf(self, x):
        if x <= 0:
            return 0.0
        return normal_cdf((math.log(x) - self.p["μ"]) / self.p["σ"])

    def live(self):
        mode = math.exp(self.p["μ"] - self.p["σ"] ** 2)
        return f"μ={self.p['μ']:.2f} σ={self.p['σ']:.2f} peak at {mode:.2f}  {self.area()}"


# ---------------------------------------------------------------- discrete


class Discrete(DistPanel):
    """Bars whose height is the probability, on a fixed scale; a white dot marks one bar."""

    family = "discrete"
    yrange = (0.0, 1.0)
    SCALE = 1.0  # the probability that fills the panel (bars never pass 85% of it)
    P0: dict[str, float] = {}  # the parameters before the first frame (Panel.__init__ clears p)

    def __init__(self, names=None):
        super().__init__(names)
        self.p = dict(self.P0)
        self.pmf = self.probs()
        self.mark = 0  # the bar the dot sits over
        self.domain = (0.0, float(len(self.pmf)))

    def probs(self) -> np.ndarray:
        raise NotImplementedError

    def refresh(self, mark: int) -> None:
        self.pmf = self.probs()
        self.mark = int(min(max(0, mark), len(self.pmf) - 1))
        self.domain = (0.0, float(len(self.pmf)))

    def heights(self) -> np.ndarray:
        """Bar heights in panel units: the probability on this panel's scale."""
        top = max(self.SCALE, float(self.pmf.max()) / 0.85)
        return self.pmf / top

    def layers(self, x):
        h = self.heights()
        return [("bars", h, "main"), ("dot", (self.mark + 0.5, min(0.97, h[self.mark] + 0.09)), "white")]


class Bernoulli(Discrete):
    key = "bernoulli"
    title = name = "Bernoulli"
    formula = "P(k) = p if k = 1,  1 − p if k = 0"
    desc = "One trial: yes or no"
    example = "rain today"
    default_drive = "max(kick, snare)"
    sound = ("Design proposal: drums raise p, the chance of a yes: the yes bar grows as the no bar shrinks. "
             "Every kick runs one trial, and the dot flashes over its outcome.")
    SCALE = 1.0
    KNOBS = {
        "p_min": (1 / 3, "p at level 0 (the poster: yes about half as tall as no)"),
        "p_max": (0.8, "p at level 1"),
        "flash": (0.3, "seconds the dot shows a trial's outcome"),
    }
    RANGES = {"p_min": (0.0, 1.0, 0.01), "p_max": (0.0, 1.0, 0.01), "flash": (0.0, 2.0, 0.05)}

    P0 = {"p": 1 / 3}

    def __init__(self, names=None):
        super().__init__(names)
        self.rng = np.random.default_rng(1)
        self.outcome: int | None = None
        self.flash_t = 0.0
        self.trials = 0

    def probs(self):
        p = self.p["p"]
        return np.array([1.0 - p, p])  # bar 0: no, bar 1: yes

    def update(self, f, dt):
        super().update(f, dt)
        self.p = {"p": min(1.0, max(0.0, _lerp(self.k["p_min"], self.k["p_max"], self.level)))}
        if f.onsets.get("kick"):
            self.outcome = int(self.rng.random() < self.p["p"])
            self.flash_t = self.k["flash"]
            self.trials += 1
        else:
            self.flash_t = max(0.0, self.flash_t - dt)
        self.refresh(1)

    def layers(self, x):
        h = self.heights()
        if self.flash_t > 0 and self.outcome is not None:  # a trial: the dot over its outcome
            dot = (self.outcome + 0.5, min(0.97, h[self.outcome] + 0.09))
        else:  # between the bars, just above the yes bar
            dot = (1.15, min(0.97, h[1] + 0.09))
        return [("bars", h, "main"), ("dot", dot, "white")]

    def live(self):
        last = {None: "", 0: "  trial: no", 1: "  trial: YES"}[self.outcome]
        return f"p={self.p['p']:.2f}  no={1 - self.p['p']:.2f} yes={self.p['p']:.2f}{last}"


class Binomial(Discrete):
    key = "binomial"
    title = name = "Binomial"
    formula = "P(k) = C(n,k)·pᵏ·(1 − p)ⁿ⁻ᵏ,  k = 0…n"
    desc = "Count of yeses in n trials"
    example = "20 coin flips"
    default_drive = "mid"
    sound = ("Design proposal: the mids set p, so the bell of bars slides between few and many yeses out of "
             "n = 20 trials and peaks where most outcomes land. The dot sits on the peak bar.")
    SCALE = 0.3
    KNOBS = {
        "n": (20.0, "trials n (the poster: 20 coin flips)"),
        "p_min": (0.2, "p at level 0"),
        "p_max": (0.8, "p at level 1"),
    }
    INT_KNOBS = {"n"}
    RANGES = {"n": (1.0, 60.0, 1.0), "p_min": (0.0, 1.0, 0.01), "p_max": (0.0, 1.0, 0.01)}

    P0 = {"p": 0.2}
    n = 20

    def probs(self):
        n, p = self.n, self.p["p"]
        return np.array([math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])

    def update(self, f, dt):
        super().update(f, dt)
        self.n = int(self.k["n"])
        self.p = {"p": min(1.0, max(0.0, _lerp(self.k["p_min"], self.k["p_max"], self.level)))}
        self.pmf = self.probs()
        self.refresh(int(np.argmax(self.pmf)))

    def live(self):
        return f"n={self.n} p={self.p['p']:.2f}  peak k={self.mark} P={self.pmf[self.mark]:.2f}"


class Poisson(Discrete):
    key = "poisson"
    title = name = "Poisson"
    formula = "P(k) = λᵏ·e^(−λ) / k!,  k = 0, 1, 2, …"
    desc = "Count of events per time window"
    example = "emails / hour"
    default_drive = "max(hat, flux)"
    sound = ("Design proposal: hi-hats and change raise λ, the events per window, and the right-skewed bars "
             "shift right. The dot rides the falling side, just right of the tallest bars.")
    SCALE = 0.42
    KNOBS = {
        "lam_min": (1.0, "λ at level 0"),
        "lam_max": (8.0, "λ at level 1"),
        "k_max": (16.0, "last count drawn (bars k = 0 … k_max)"),
    }
    INT_KNOBS = {"k_max"}
    RANGES = {"lam_min": (0.1, 20.0, 0.1), "lam_max": (0.1, 30.0, 0.1), "k_max": (4.0, 60.0, 1.0)}

    P0 = {"λ": 1.0}
    kmax = 16

    def probs(self):
        lam = self.p["λ"]
        k = np.arange(self.kmax + 1)
        logp = k * math.log(lam) - lam - np.array([math.lgamma(i + 1) for i in k])
        return np.exp(logp)

    def update(self, f, dt):
        super().update(f, dt)
        self.kmax = int(self.k["k_max"])
        self.p = {"λ": max(1e-3, _lerp(self.k["lam_min"], self.k["lam_max"], self.level))}
        self.pmf = self.probs()
        self.refresh(int(np.argmax(self.pmf)) + 1)

    def live(self):
        mode = int(np.argmax(self.pmf))
        return f"λ={self.p['λ']:.2f}  P(K={mode})={self.pmf[mode]:.2f}  P(K={self.mark})={self.pmf[self.mark]:.2f}"


class Geometric(Discrete):
    key = "geometric"
    title = name = "Geometric"
    formula = "P(k) = (1 − p)ᵏ⁻¹·p,  k = 1, 2, 3, …"
    desc = "Trials until the first yes"
    example = "rolls to a six"
    default_drive = "presence"
    sound = ("Design proposal: presence raises p, so the bars fall off faster (the first yes comes sooner); "
             "quiet presence gives the long tail of rolling for a six. The dot sits low over the bars.")
    SCALE = 0.7
    KNOBS = {
        "p_min": (1 / 6, "p at level 0 (1/6: rolling a die for a six)"),
        "p_max": (0.6, "p at level 1"),
        "k_max": (30.0, "last trial drawn (bars k = 1 … k_max)"),
    }
    INT_KNOBS = {"k_max"}
    RANGES = {"p_min": (0.01, 1.0, 0.01), "p_max": (0.01, 1.0, 0.01), "k_max": (5.0, 80.0, 1.0)}

    P0 = {"p": 1 / 6}
    kmax = 30

    def probs(self):
        p = self.p["p"]
        k = np.arange(1, self.kmax + 1)
        return (1 - p) ** (k - 1) * p

    def update(self, f, dt):
        super().update(f, dt)
        self.kmax = int(self.k["k_max"])
        p = min(1.0, max(1e-3, _lerp(self.k["p_min"], self.k["p_max"], self.level)))
        self.p = {"p": p}
        # low over the bars: the first bar down to a quarter of the first one's height
        quarter = 1 + (math.ceil(math.log(0.25) / math.log(1 - p)) if p < 1 else 1)
        self.refresh(quarter - 1)  # bar index = k − 1

    def live(self):
        p = self.p["p"]
        return f"p={p:.2f}  P(K=1)={p:.2f}  E[K]={1 / p:.1f}  P(K={self.mark + 1})={self.pmf[self.mark]:.3f}"


DIST = [Normal, Uniform, Exponential, LogNormal, Bernoulli, Binomial, Poisson, Geometric]
DIST_ORDER = [cls.key for cls in DIST]
BY_KEY.update({cls.key: cls for cls in DIST})
GROUPS["dist"] = list(DIST_ORDER)
