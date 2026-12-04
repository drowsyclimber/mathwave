# mathwave

A Cava-style terminal visualizer for Arch Linux. It listens to whatever your system is playing and drives a grid of math functions with it. Every panel plots one formula, the music moves the formula's parameters, and the formula is printed under the plot with its live values.

The idea comes from the "math functions that go hard" reels: an 808 from an exponential, a dive bomb from 1/x, a Reese from a trig identity, a screech from tan(x). mathwave runs that in reverse. Instead of turning formulas into sound, it turns sound back into the formulas.

![mathwave grid](docs/mathwave-grid.png)

Press `n` for a second page, [the CERN page](#the-cern-page): eleven panels that follow a proton through the LHC, from the first RF kick to the 125 GeV Higgs bump.

[![mathwave CERN page](docs/mathwave-cern.png)](#the-cern-page)

Press `n` again for [the black hole page](#the-black-hole-page): your last 66.5 seconds inside Sagittarius A*, with a lensed black hole drawn over every formula and each panel labeled PHYSICS, MIXED or METAPHOR. A `spin` knob turns it into a [spinning Kerr hole](#spin).

Press `n` again for [the ML page](#the-ml-page): nine machine learning algorithms, each one a small change to the one before, from a straight line through house prices to an LLM picking the next word.

[![mathwave ML page](docs/mathwave-ml.png)](#the-ml-page)

Press `n` once more for [the distributions page](#the-distributions-page): eight probability distributions, one example each, after a poster reel, with the area under each curve and the height of each bar as the probability.

[![mathwave distributions page](docs/mathwave-dist.png)](#the-distributions-page)

## Panels

| # | Key | Formula plotted | Driven by |
|---|-----|-----------------|-----------|
| 1 | `808` | `y = A·e^(−kx)·sin(2π·f(x)·x)`, `f(x) = f₁ + (f₀ − f₁)·e^(−x/τ)` | sub 20–60 Hz, redrawn on every kick |
| 2 | `dive` | `y = a / (x − p)` | bass 60–250 Hz, asymptote sweeps on the beat |
| 3 | `reese` | `sin(ax) + sin(bx) = 2·sin((a+b)x/2)·cos((a−b)x/2)` | low mids 250–500 Hz set the detune |
| 4 | `tan` | `y = clip(A·tan(ωx + φ), −1, 1)` | presence 4–6 kHz |
| 5 | `fm` | `y = sin(ωc·x + I·sin(ωm·x + φ))` | high mids 2–4 kHz set the index, tempo sets φ |
| 6 | `saw` | `y = (2/π)·Σₖ₌₁ᴺ(−1)^(k+1)·sin(kx)/k` | brightness (spectral centroid) sets N |
| 7 | `sinc` | `y = A·sin(πωx)/(πωx)` | air 6–16 kHz |
| 8 | `logistic` | `xₙ₊₁ = r·xₙ·(1 − xₙ)` | loudness sets r, so loud passages go chaotic |
| 9 | `spectrum` | `X[k] = Σₙ x[n]·w[n]·e^(−2πikn/N)` | the classic Cava bars |

Each panel's title bar has a level meter for its drive signal. Dim curves are guides: envelopes, asymptotes, the ideal saw, the logistic fixed point.

## The CERN page

Press `n` for a second page: eleven panels that follow a proton through the LHC, stage by stage, the way the "POV: you're a proton inside CERN" reel does. Every number on it is a real accelerator number, worked out live from the formula.


| # | Key | Stage | Formula | Driven by | What moves |
|---|-----|-------|---------|-----------|------------|
| 1 | `rf` | RF kick | `ΔE = qV₀·cos φ` | kick, with a little sub | energy climbs one step per cavity gap on the beat |
| 2 | `bend` | the bend | `r = p / (qB)` | loudness | the PS Booster ring (r = 25 m); every magnet is a slice of the spectrum, and B follows p |
| 3 | `bunch` | bunch splitting | `ρ(s) = Σₖ e^(−(s−sₖ)²/2σ²)` | mids | bunches around the ring double: 1, 2, 4 … 32 |
| 4 | `gamma` | relativity | `v = c·√(1 − 1/γ²)` | loudness | β against log γ; the live line shows how far below c you are, 2.85 m/s at 6.8 TeV |
| 5 | `cold` | colder than space | `R = 0 (T < T_c)` | noisiness (flatness) | 1.9 K NbTi magnets; hissy passages heat them past 9.2 K and they quench |
| 6 | `ramp` | the ramp | `E = γmc²` | loudness | 450 GeV to 6.8 TeV, then a beam dump and a fresh fill |
| 7 | `beams` | the other beam | `E_cm = 2E` | loudness, split by left and right channel | two counter-rotating rings; equal channels make 13.6 TeV |
| 8 | `squeeze` | the squeeze | `σ* = √(εβ*)` | bass | the hourglass at the collision point narrows from β* = 11 m to 30 cm, about 10 µm across |
| 9 | `overlap` | overlap | `L ∝ e^(−d²/4σ²)` | kick | two Gaussian bunches pulled together on every kick |
| 10 | `collide` | collision | `E = mc²` | kick and snare | a new event on every hit: charged tracks curl in the field, sometimes two photons |
| 11 | `higgs` | the Higgs | `m_H = 125 GeV` | loudness | a diphoton mass histogram fills up and the 125 GeV bump rises, with its significance in σ |

The ring panels draw on a square grid, so circles stay round at any terminal size. Every CERN panel has knobs and works in tune mode like the math panels; `mathwave --list-knobs rf` (or any key) lists them.

## The black hole page

The third page follows the "Falling into a black hole: your last 67 seconds, as math" reel. Each panel has a simulated black hole on top and the stage's formula drawn as a trace underneath, the way the reel stacks its image over its trajectory display.

![mathwave black hole page](docs/mathwave-blackhole.png)

The black hole is real optics, simplified. The accretion disk is drawn as rings from the innermost stable orbit (3 r_s) outward, and every point is moved to where its light lands on the sky using Beloborodov's light-bending approximation, 1 − cos α = (1 − cos ψ)(1 − r_s/r). That is what lifts the far side of the disk into the arc over the top. The side of the disk orbiting toward you is drawn bright, from the Doppler and gravitational shift at that radius, and the ring at (√27/2)·r_s is the photon ring at the edge of the shadow. The disk is drawn at three brightness levels from that shift, with more rings in the full-screen views than in the grid.

It moves the whole time:

- Hot clumps orbit the disk, inner ones faster than outer ones, as Kepler's law says, and their light follows the same bent paths, so a clump going behind the hole rides up over the top.
- Gas spirals in from the outer edge, drifts slowly while it is outside the innermost stable orbit, then plunges once it passes 3 r_s.
- Background stars drift behind the hole and are bent by it, each showing as two images from the point-lens equation β = θ − θ_E²/θ, so they slide around the shadow as they pass.
- The photon ring flares on every kick, the spectrum ripples each ring at its own orbital speed, and the view sways a degree or two.

The music sets the speed of all of this, so time in the picture is not to scale: a real orbit at 3 r_s around Sagittarius A* takes about half an hour. Each panel adds its own overlay: trapped rings of light for SOS, an engine plume, tidal deformation of a ring of particles, your head and feet pulling apart. The black hole takes 60% of each panel in the grid and two thirds of the full-screen view.

The fall is real too. A body dropped from rest at the horizon follows the cycloid r = r_s·cos²(η/2), τ = (GM/c³)(η + sin η). For Sagittarius A* at 4.297 million suns that takes πGM/c³ = 66.5 s, the longest anyone can last inside, which is where the reel's 67 seconds comes from. Every panel runs that clock in real time, so the countdown, your radius and the tide on a 2 m body (Δa = 2GM·L/r³) are the actual values at that moment.

Every panel carries a label on its bottom border, and its focus view (`1`–`9`, `0`) says which part is which:

- PHYSICS: the formula is a real law.
- MIXED: a real quantity is inside it, but turning it into sound is a design choice.
- METAPHOR: the formula is sound design, and only the caption's physics is real.

| # | Key | Formula | Label | What is real |
|---|-----|---------|-------|--------------|
| 1 | `horizon` | `y = 3e^(−4{x})·sin(2π∫f₀·r/r_s dτ)` | MIXED | at this horizon you feel about 1e-4 g, and r = 0 is at most 66.5 s away; pitch ∝ r/r_s is made up |
| 2 | `sos` | `yₖ = bₖ + 2^(−k/2)·SOS(x − 3k/4)·(1 + ⅕sin(32πx/2ᵏ))` | METAPHOR | inside the horizon even outward light moves to smaller r, so no call gets out; SOS() is a Morse gate |
| 3 | `light` | `y = (1+n)e^(−2.2{4x})·cos(2π·f/f₀·{4x})`, `f/f₀ = cot(η/2)` | MIXED | η is the real cycloid angle and cot(η/2) = √(r/(r_s − r)); using it as pitch is made up |
| 4 | `engines` | `y = E·[sin ωx + sin(3ωx/2) + ⅗sin 2ωx]` | METAPHOR | no burn stops the fall, and burning shortens your time; the chord is additive synthesis |
| 5 | `noway` | `y = 3e^(−1.3(x−x₀))·cos 3π(x−x₀) → 0` | METAPHOR | inside, r works like time, so r = 0 is in every future |
| 6 | `tides` | `y = A(Δa)·sin(2π(τ₀ − τ(x)))` | MIXED | your proper time left and the tide 2GM·L/r³ are exact; the amplitude curve is a choice |
| 7 | `headfeet` | `y_feet(x) = y_head(x + g/4) at f/2`, `g = 2·log₁₀(Δa/0.01 g)` | MIXED | your feet are deeper, pulled harder, and get there first |
| 8 | `crush` | `y = (1 − d·e^(−5{x}))·sin 8πx` | METAPHOR | tides squeeze your sides with half the stretching force; d is sidechain ducking |
| 9 | `spaghetti` | `y = sin(2π∫5/s(x) dx)`, `s = 1 + (3/2)·log₁₀(Δa/1 g)` | MIXED | the tide on a 2 m body reaches 1 g only 615,000 km from the center, 0.3 s before the end |
| 10 | `singular` | `y = 3(1 − x/x₀)^(2/3)·sin 8πx → 0` | PHYSICS | near r = 0 a free fall obeys r ∝ (τ₀ − τ)^(2/3); the dim curve is the exact cycloid r(τ) |

On the panels that use Δa (`headfeet`, `crush`, `spaghetti`), the music picks how deep you are: quiet is the horizon's 1e-4 g, loud is 10,000 g, and the live line shows the radius where the tide really is that strong. Every panel has `mass` (millions of suns), `tilt` (the view of the disk) and `spin` knobs, so `mass = 1` under `[tune.singular]` gives a 15.5-second fall.

### Spin

Every black hole panel also has a `spin` knob, the Kerr spin a/M. At 0 (the default) the hole does not rotate and everything above holds. Turn it up and the hole spins with the disk; turn it below 0 and it spins against it. The slider stops at ±0.99, and the config takes up to ±0.998, Thorne's limit for a hole fed by a disk.

![mathwave spinning black hole](docs/mathwave-spin.png)

What changes on screen, all from the Kerr solution:

- The shadow stops being a circle. Its edge is Bardeen's critical curve for that spin and tilt, flattened and pushed toward the side of the disk coming at you, and the photon ring follows it.
- The disk's inner edge moves. The innermost stable orbit (Bardeen, Press and Teukolsky 1972) shrinks from 3 r_s to 0.62 r_s at a = 0.998 when the hole spins with the disk, and grows to 4.5 r_s when it spins against it. The rings, clumps and plunging gas follow it.
- The brightness uses the Kerr orbital speed Ω = 1/(r^1.5 + a), with r and a in units of GM/c², for the Doppler and gravitational shift of each ring.
- Frame dragging grabs the gas once it plunges. Against the spin, it orbits backwards at first, then gets turned around near the horizon and swept along with the hole.

The fall changes too. A spinning hole has two horizons, and the slowest fall, along the spin axis, goes from the outer one to the inner one instead of to r = 0. For Sagittarius A* that takes 77.5 s at a = 0.5, 90.5 s at a = 0.9 and 94.0 s at a = 0.998, and the panels count down that time instead of 66.5 s. Near the end, r − r₋ ∝ (τ₀ − τ)², so the singularity panel switches its label to MIXED: the dim curve is still the exact r(τ), but the 2/3 power on its envelope is the no-spin law. On the axis the tide is 2r(r² − 3a²)/(r² + a²)³ in units of c⁶/(GM)², which turns into a squeeze inside r = √3·a, and for this mass it never gets anywhere near spaghetti: at a = 0.5 it stretches you at most 1.6e-4 g, then squeezes up to 5.3e-3 g, and at a = 0.9 it only squeezes, up to 7.6e-4 g. The focus views rewrite their physics checks to say so.

The spin of Sagittarius A* is not pinned down yet, so the default stays at 0. To try one:

```ini
[tune.horizon]
spin = 0.9
```

## The ML page

The fourth page, after the reel by datasciencebrain (Deepak Jose, [@datasciencebrain](https://www.instagram.com/reel/Df1-fY6vH09/)): nine machine learning algorithms, each one a small change to the one before, on the reel's examples: house sales, Titanic passengers, iris flowers and GPT-2. Black, white and orange-gold first, with red for errors, green for yes and survived, and the reel's cluster colors only in the KNN, k-means, neural and LLM panels.

| # | Key | Stage | Formula | Driven by | What moves |
|---|-----|-------|---------|-----------|------------|
| 1 | `linreg` | linear regression: closest straight line | `y = w·x + b` | sub and kick | every kick refits the line through the houses (a fresh resample) and flashes the red residuals; the crosshairs read $239k at 2,000 sq ft |
| 2 | `logreg` | logistic regression: bend it into an S for yes or no | `p = σ(w·x + b)` | bass | the S steepens and its threshold drops: 68% yes at 2,000 sq ft at rest, near certain on heavy bass |
| 3 | `tree` | decision tree: ask yes-or-no questions | `G = 1 − Σₖ pₖ²` | snare | woman, 45, 2nd class: each snare lights the next question on her path to "survived", with each leaf's survivors as green dots and its Gini |
| 4 | `forest` | random forest: a hundred trees vote | `ŷ = mode(h₁(x), …, h₁₀₀(x))` | mids | the share of trees voting survived wobbles round 63%; the strip shows the majority |
| 5 | `boost` | gradient boosting: small trees fix the mistakes still left | `Fₘ(x) = Fₘ₋₁(x) + η·hₘ(x)` | kick | 1, 3, 20 and 100 trees: 239, 135, 110 and 87 wrong of 623; each kick adds a tree |
| 6 | `knn` | k nearest neighbours: the five closest points vote | `ŷ = mode{yᵢ : i ∈ N₅(x)}` | high mids | the query point drifts between the teal and orange groups; its five nearest re-vote |
| 7 | `kmeans` | k-means: three centres find the groups, no answers given | `μⱼ = (1/\|Cⱼ\|)·Σ xᵢ` | low mids | the centres walk to the middle of their groups and settle; a kick throws them somewhere new |
| 8 | `neural` | neural network: S-curves stacked in layers | `a = σ(W·x + b)` | presence and air | a real 2-5-5-5-3 network, trained on the flowers: brightness picks the petal, and the paths carrying the answer light up |
| 9 | `llm` | LLM: make it huge, train it on text | `P(next word) = softmax(W·h)` | loudness, with brightness | "I would like a cup of ___": coffee 43%, tea 32%, water 11% at rest; loudness is the temperature, brightness tips it toward tea |

The reel ends inside the LLM: it is mostly that same line and bend. Press `9` on the ML page for it, a magnifying glass over the network with the straight line and its bend inside, `bend(x) = x·S(x)`.

![mathwave LLM, the same line, bent](docs/mathwave-llm.png)

The "driven by" column is a design proposal, not something in the reel. The datasets are generated (seeded, the same every run) to match the reel's numbers. The ML panel keys are `logreg`, not `logistic`, because `logistic` is already the math page's logistic map. The page has its own `ml` theme, which shows unless you pick a theme (as for the distributions page).

## The distributions page

The fifth page, after the "Probability Distributions" poster reel by Data Science Foundry ([@datasciencefoundry](https://www.instagram.com/reel/DfpAdGfhUio/), set to SEVER, "Legacy"). The reel is one still poster for the whole track, so the page is one still layout too: all eight distributions play at once and the music moves their parameters. Nothing is revealed in sequence.

The page is a grid like the others, under the poster's title and its two headings: the four continuous distributions across the top, the four discrete ones below. Each panel has its chart, its formula with live values, what it describes and an example, in its own color. A dot marks each chart, in the panel's color on the curves and white on the bars, and the music moves it.

The rule the page shows:

- **Continuous: area under the curve = probability.** The area left of the dot is shaded and printed as `P(X≤x)`. A loud passage or a kick changes the shape, so the shaded area changes with it.
- **Discrete: bar height = probability.** Bars are drawn on a fixed probability scale per panel, so a bar that grows really did become more likely.

| # | Key | Distribution | Formula | Driven by | What moves | e.g. |
|---|-----|--------------|---------|-----------|------------|------|
| 1 | `normal` | Normal | `e^(−z²/2) / (σ√(2π))`, `z = (x − μ)/σ` | loudness, with the bass note and brightness | loud widens and flattens the bell (σ), the bass note moves μ, brightness slides the dot down the right slope | sensor noise |
| 2 | `uniform` | Uniform | `1/(b − a)` for `a < x < b` | bass | the interval widens and the flat top drops, so the area stays 1; the dot rides the top edge each beat | rounding error |
| 3 | `exponential` | Exponential | `λ·e^(−λx)` for `x > 0` | kick | each kick raises λ: a steeper decay that relaxes back; the dot slides down the curve | next email |
| 4 | `lognormal` | Log-normal | `e^(−z²/2) / (xσ√(2π))`, `z = (ln x − μ)/σ` | low mids | σ grows: the peak slides left and the tail lengthens | incomes |
| 5 | `bernoulli` | Bernoulli | `p` if `k = 1`, `1 − p` if `k = 0` | kick and snare | p rises: yes grows, no shrinks; every kick runs a trial and the dot flashes over its outcome | rain today |
| 6 | `binomial` | Binomial | `C(n,k)·pᵏ·(1 − p)ⁿ⁻ᵏ` | mids | p moves the bell of bars across n = 20 trials; the dot sits on the peak | 20 coin flips |
| 7 | `poisson` | Poisson | `λᵏ·e^(−λ) / k!` | hi-hats and spectral change | λ rises and the skewed bars shift right; the dot rides just right of the tallest | emails / hour |
| 8 | `geometric` | Geometric | `(1 − p)ᵏ⁻¹·p` | presence | p rises: the bars fall off faster; at rest p = 1/6 | rolls to a six |

The "driven by" column is a design proposal, not something in the reel: each sound was picked so its shape moves clearly. Every distribution has a `[tune.<key>]` section with the usual drive, gain, threshold, curve, min, max and smoothing keys, plus its own knobs (`mathwave --list-knobs poisson`), and works in tune mode.

The page brings its own `dist` theme: black, a golden-yellow title, white text and the poster's color for each distribution. It shows unless you pick a theme with `--theme` or `t`, set a gradient, or set `page_themes = off` under `[color]`. To lay it out as the poster does instead, one full-width row per distribution with its description beside the chart, set `layout = rows` under `[general]` or run `mathwave --layout rows` (it needs 96 columns and 5 rows per panel; other pages ignore it). Any panel is one keypress away full screen (`1`–`8`).

## Pages

Pages are configurable. By default page 1 is your `panels` line, then the CERN page, the black hole page, the ML page and the distributions page (or the math page, if your `panels` line is one of the groups). To set your own:

```ini
[general]
pages = math | cern | hole | ml | dist
# or mix them: two groups and some single panels
# pages = 808, sinc, bell | rf, bend, gamma, ramp | collide, higgs
```

`math`, `cern`, `hole`, `ml` and `dist` work as group names anywhere a panel list is expected, so `mathwave --panels hole` shows only the black hole page and `mathwave --panels ml` only the ML page.

## Install

```sh
git clone https://github.com/drowsyclimber/mathwave.git
cd mathwave/packaging
makepkg -si
```

That builds whatever is in your checkout, including local edits. Or download the prebuilt `.pkg.tar.zst` from the [latest release](https://github.com/drowsyclimber/mathwave/releases/latest) and run `sudo pacman -U` on it.

Runtime dependencies are `python` and `python-numpy`. For capture you need one of `libpulse` (provides `parec`, works with pipewire-pulse) or `pipewire` (provides `pw-record`). Most Arch desktops already have both.

`packaging/PKGBUILD.aur` builds a tagged GitHub release (this is the AUR package) and `packaging/PKGBUILD-git` builds the latest commit on `main`.

## Use

```sh
mathwave                      # capture the default output's monitor, like cava
mathwave --demo --audible     # play the built-in track (every sound is a formula) and watch it
mathwave --panels 808,dive,reese,tan --layout 2x2
mathwave --focus 3            # start with the Reese panel full screen
mathwave --page 2             # start on the CERN page
mathwave --page 3             # start on the black hole page
mathwave --page 4             # start on the ML page
mathwave --page 5             # start on the distributions page
mathwave --panels ml          # only the ML page
mathwave --panels cern        # only the CERN page
mathwave --formulas           # print every formula, its drive and what it sounds like
mathwave --list-features      # every band and feature you can drive a panel with
mathwave --meters             # start in the live meter view
mathwave --profile phonk      # start with a config profile
mathwave --bpm 140            # fix the tempo instead of detecting it
mathwave --focus 7 --tune     # open the sinc panel in tune mode
mathwave --set punch=8        # start a [slider.*] at a value
mathwave --render-wav demo.wav  # the demo track as a stereo WAV
mathwave -i fifo --fifo /tmp/mpd.fifo
```

Keys (also `mathwave --keys`):

| Key | Does |
|---|---|
| `1`–`9`, `0` | full-screen a panel (shows the sound, drive and tuning too); `0` is panel 10; the same key again or `g` returns |
| `n` / `N` | next or previous page (the math panels, the CERN page and the black hole page) |
| `.` / `,` | focus the next or previous panel, so you can reach panel 11 and beyond |
| `k` | tune mode: the focused panel's settings as sliders (from the grid it opens panel 1) |
| `c` | full-screen controls: your `[slider.*]` values |
| `↑` `↓`, Tab | pick a slider |
| `←` `→` | move it; Shift+`←` `→` or `[` `]` for ten steps; Home and End for the ends |
| mouse | click or drag a slider bar, or scroll the wheel over one |
| `d` / `u` / `w` | slider back to its default / undo all tuning / write tuning to the config |
| `m` | live meter view of every band and feature, with dB, Hz and note names |
| `r` | reload the config |
| `P` | cycle config profiles (Shift+P) |
| `b` | tap tempo; `B` goes back to the configured or detected tempo |
| `f` | cycle formula detail |
| `t` | next theme |
| `+` / `-` | gain |
| `p`, space | pause |
| Esc | close tune mode, controls or meters; quit from the grid |
| `q` | quit |

Themes: `phonk`, `ocean`, `ember`, `matrix`, `mono`, `ml` (the ML reel, orange-gold first), `dist` (the distributions poster, a color per panel), `wal`, which reads `~/.cache/wal/colors.json` so it follows a pywal-based Hyprland rice, and `chroma`, which recolors everything by the note that is playing (C is red, and the hue goes round the color wheel to B).

## Config

Copy `/usr/share/doc/mathwave/config.example` to `~/.config/mathwave/config`. The first sections mirror Cava's: `[general]`, `[input]`, `[color]`, `[smoothing]`. Then come `[analysis]`, `[bands]`, `[onsets]` and `[tempo]`, covered under [Frequencies and features](#frequencies-and-features). Every key in the shipped file is commented with what it does.

You can add your own function panels. The shipped config already enables one, a Gaussian bell driven by bass, as panel 10:

```ini
[general]
panels = 808, dive, reese, tan, fm, saw, sinc, logistic, spectrum, bell

[panel.bell]
title = bell · gaussian
expr = A*exp(-x^2/(2*s^2))
params = A = 0.15 + 0.85*level, s = 0.06 + 0.30*level
domain = -1, 1
yrange = -0.05, 1.05
drive = bass
```

Louder bass makes the bell taller (A) and wider (s). The panel prints `y = A·exp(-x^2/(2·s^2))` with the live A and s values. `level` is the panel's drive after any `[tune.bell]` shaping, so custom panels tune the same way as built-ins.

## Per-panel tuning

Every panel, built-in or custom, can have a `[tune.<panel>]` section. Press `r` while mathwave runs to reload the config and see the change immediately. Full-screen a panel (`1`–`9`, `0`) to see its live level and active tuning.

```ini
[tune.808]
drive = sub          # what it listens to: a band, rms, centroid, or max(sub, 0.7*bass)
curve = 2            # 1 linear, 2 punchier, 0.5 more sensitive
decay = 0.85         # this panel's own fall speed
tau = 0.3            # an 808 knob: the pitch-drop time in its formula
reveal = 0.25        # an 808 knob: how fast the curve redraws after each kick
```

Keys every panel accepts, applied in this order:

| Key | Effect | Default |
|---|---|---|
| `drive` | what the panel listens to | per panel (see `--list-knobs`) |
| `gain` | multiply the level | 1 |
| `threshold` | ignore anything below this, 0..1 | 0 |
| `curve` | exponent on the level | 1 |
| `min`, `max` | the range the panel moves within (min > max inverts) | 0, 1 |
| `attack`, `decay` | this panel's own smoothing | the `[smoothing]` values |

Each built-in also has knobs for the constants in its own formula, such as `index_max` and `beats` on the FM wobble or `r_min` and `r_max` on the logistic map. `mathwave --list-knobs` prints all of them with defaults and descriptions, and the shipped config has a commented example for every panel. A typo in a key is rejected with a suggestion, for example `unknown key 'freqmax' (did you mean freq_max?)`.

A knob can also be an expression, so a formula constant can follow the music directly:

```ini
[tune.reese]
a = 8 + 16*pitch     # the base frequency follows the bass note
```

Expressions are checked before they run: only arithmetic, numeric constants, drive names (`mathwave --list-features`), `t`, `beat`, `band()`, `peak()` and a fixed list of math functions are allowed.

## Manual controls

Every panel can be tuned with sliders instead of by editing the config. Focus a panel (`1`–`9`, `0`) and press `k`: its drive, level shaping, smoothing and every constant in its formula appear beside it as sliders. Changes show up on the plot immediately. Press `w` to write them into the panel's `[tune.<panel>]` section. Only values that differ from the defaults get written, existing comments stay where they are, and the previous file is kept as `config.bak`. With a profile active, `w` writes to `[tune.<panel>@<profile>]` and only stores what differs from the plain section.

![mathwave tune mode](docs/mathwave-tune.png)

The drive row cycles through every band, feature and slider. `d` puts the selected value back to its default, and `u` undoes everything since the last write or reload. A value that is an expression, such as `a = 8 + 16*pitch`, shows its formula; moving it turns it into a plain number.

### Your own sliders

A `[slider.NAME]` section adds a control with its own range. Its value is a name you can use anywhere: in a drive, a knob, a shaping key or a custom panel's params.

```ini
[slider.punch]
range = 0-10
default = 5
label = kick weight

[tune.808]
gain = 0.5 + punch/5        # shaping keys take expressions too

[tune.logistic]
drive = chaos/10            # sliders keep their own range, so divide to get 0..1
```

Add `controls` to `panels` to put the sliders in the grid, or press `c` for a full-screen view that also shows which panels read each one. `--set punch=8` sets one at startup. Slider positions are saved per profile in `~/.local/state/mathwave/sliders.json`, so they come back next time. `m` lists them alongside the other meters.

### Knobs for custom panels

Custom panels can declare their own knobs, which their params can read, `[tune.<panel>]` can set and tune mode shows as sliders:

```ini
[panel.bell]
expr = A*exp(-x^2/(2*s^2))
params = A = 0.15 + height*level, s = 0.06 + spread*level
knobs = height = 0.85 (0..1), spread = 0.3 (0.05..1)
drive = bass
```

The mouse works in most terminals. Shift+drag still selects text, and `mouse = off` under `[general]` (or `--no-mouse`) leaves the mouse alone.

## Frequencies and features

`m` opens the meter view, which is the quickest way to see what each drive is doing before you point a panel at it.

![mathwave meters](docs/mathwave-meters.png)

### Bands

The seven built-in bands are `sub` 20–60, `bass` 60–250, `lowmid` 250–500, `mid` 500–2000, `highmid` 2–4k, `presence` 4–6k and `air` 6–16k Hz. Add your own, or redefine a built-in, in `[bands]`:

```ini
[bands]
kickband = 40-90 peak range=25
snarebody = 180-300 peak
bass = 50-200
```

After the range, `peak` uses the loudest bin instead of the average, which is tighter for kicks and single notes. `range=`, `floor=` and `fall=` give the band its own dynamic range, noise floor and peak fall rate in dB. `fft=` gives it its own FFT size. `norm=shared` scales a group of bands together so their relative loudness survives, instead of each one filling 0..1 on its own.

For a one-off you can skip the section and write a band inline: `drive = band(40, 90)` or `drive = max(kick, peak(40, 90))`.

### Weighting and resolution

Music has much less energy at the top than the bottom. `tilt = 3` under `[analysis]` adds 3 dB per octave above 1 kHz (and takes it away below), or `weighting = a` applies the A-weighting curve, so the high bands move as much as the bass.

A single FFT size is a trade between bass detail and speed. `multires = on` gives bands below `split_hz` (250 Hz) an 8192-point FFT, which separates 40 Hz from 55 Hz, and bands above it a 1024-point FFT, which reacts in 23 ms.

### Features

| Drive | What it measures |
|---|---|
| `rms` | loudness |
| `centroid` | brightness, the spectrum's center of mass |
| `rolloff` | where the highs end (85% of the spectrum is below it) |
| `flatness` | noisiness: 0 for a pure tone, 1 for white noise |
| `flux` | how fast the spectrum is changing |
| `pitch` | the bass note within `pitch_range` (30–300 Hz), on a log scale |
| `note`, `tonality` | the dominant pitch class (C=0 to B=1) and how strongly it dominates |
| `kick`, `snare`, `hat` | triggers that jump to 1 on a hit and decay over `envelope_ms` |
| `phase` | position in the current beat, 0..1 |
| `left`, `right`, `side` | channel loudness and the loudness of L minus R |
| `width`, `balance` | 0 mono to 1 out of phase; 0 hard left, 0.5 center, 1 hard right |

The triggers are tuned in `[onsets]`, where each one takes frequency ranges joined with `+` (`snare = 180-400 + 2000-5000`), plus `sensitivity`, `refractory_ms` and `envelope_ms`. A hit only counts when its own ranges get more new energy than a reference region, so a snare's noise does not fire the kick and a kick does not fire the hats.

### Tempo

`[tempo]` sets `bpm = auto` (detected from kicks) or a fixed number, a `multiplier` for double or half time, and the `range` that detected tempos fold into, so a 168 BPM track can read as 84 if you prefer. In the app, tap `b` on the beat to set the tempo by ear and `B` to go back. The status line shows where the tempo comes from.

### Smoothing in milliseconds

`attack` and `decay` act per frame, so they feel different at 30 and 144 fps. `attack_ms` and `decay_ms` set the time to cover 90% of a change instead, and feel the same at any frame rate. `hold_ms` holds each peak before it falls. All three also work per panel in `[tune.<panel>]`.

### Profiles

Any section name can end in `@NAME`. Those keys apply only when that profile is active and are merged over the plain section, so a profile only lists what it changes:

```ini
[tune.808@phonk]
gain = 1.6

[tempo@phonk]
bpm = 140

[smoothing@chill]
decay_ms = 700
```

Pick one with `--profile phonk` or `profile = phonk` under `[general]`, or press Shift+P to cycle through them while it runs.

## How it works

1. Capture: `parec --device=@DEFAULT_MONITOR@` or `pw-record -P '{ stream.capture.sink = true }' -` streams raw 16-bit PCM into a ring buffer. `--raw` is passed to `pw-record` only on PipeWire versions that support it.
2. Analysis: a 2048-point Hann-windowed FFT every frame, plus an 8192-point one for pitch and chroma and any extra sizes your bands ask for. Each band is converted to dB, optionally tilted or A-weighted, and normalized against its own recent peak with a 40 dB window, so quiet bands still move but silence reads as zero. Kick, snare and hat onsets come from spectral flux in their ranges, and the spacing between kicks gives the BPM. Pitch uses weighted subharmonic summation, so a bass note with a weak fundamental is not reported an octave up. Left and right are analyzed separately for the stereo drives.
3. Panels: each panel evaluates its drive expression, shapes it with its tuning (gain, threshold, curve, range, smoothing), maps the result onto its formula's parameters through its knobs, evaluates the formula with numpy across the panel width, and hands back curves.
4. Rendering: curves are drawn into a dot grid at 2×4 dots per character and encoded as Unicode braille, then written in one synchronized ANSI frame. Analysis takes about 1.3 ms and drawing a 168×50 grid about 5 ms per frame.

## Development

```sh
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m mathwave --dump 240 --at 38 --size 168x50 > frame.ans   # headless frame
```
