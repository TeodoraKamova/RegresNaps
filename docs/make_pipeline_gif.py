"""Draw docs/pipeline.gif: the RegresNaps pipeline on SAE features, as a short looping animation.

Run from the repository root: python docs/make_pipeline_gif.py (needs matplotlib and pillow).
"""
import io
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/pipeline.gif"
PINK, BLUE, INK, MUTED, LIGHT, DEEP = "#F48FB1", "#8FB3EC", "#333333", "#9A9A9A", "#E6E6E6", "#C2185B"
FPS = 15
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"]})

# toy data: 6 prompts x 7 SAE features, one pattern on features 1, 3, 5 that fires on prompts 1, 3, 4
X = np.array([[1, 0, 0, 1, 0, 0, 0],
              [0, 1, 0, 1, 0, 1, 0],
              [0, 1, 0, 0, 0, 0, 1],
              [1, 1, 0, 1, 0, 1, 0],
              [0, 1, 0, 1, 1, 1, 0],
              [0, 0, 1, 0, 0, 1, 0]])
Y = np.array([0.30, 0.90, 0.25, 0.86, 0.93, 0.33])
PATTERN = [1, 3, 5]
ON = [i for i in range(len(X)) if X[i, PATTERN].all()]
ORDER = ON + [i for i in range(len(X)) if i not in ON]
SLOT = {row: k for k, row in enumerate(ORDER)}

# scene boundaries in seconds
S = dict(prompt=(0.0, 1.6), feats=(1.6, 3.2), matrix=(3.2, 5.4), mine=(5.4, 10.6), test=(10.6, 13.8),
         hold=(13.8, 15.6))
CAPTION = dict(prompt="prompt → model → y", feats="SAE features", matrix="many prompts → X, y",
               mine="co-firing pattern predicts y", test="ablate pattern vs random", hold="ablate pattern vs random")

ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def progress(t, scene, start=0.0, length=None):
    a, b = S[scene]
    return ease((t - a - start) / (length or (b - a)))


def mix(c1, c2, w):
    return to_hex(np.array(to_rgb(c1)) * (1 - w) + np.array(to_rgb(c2)) * w)


# layout (data units, canvas 100 x 36)
LAYERS_X = [15 + 3.8 * i for i in range(5)]
LIT = 3
FROW_Y = 6.5
FCOLS = [16 + 2.6 * j for j in range(7)]
MX = [44 + 2.6 * j for j in range(7)]
ROW_Y = [24.0 - 2.8 * k for k in range(6)]
YX0 = 64.5
UNIT = (MX[3], 30.2)


def dot(ax, x, y, on, alpha=1.0, color=INK, r=0.62):
    ax.add_patch(Circle((x, y), r, facecolor=color if on else "white", edgecolor=color if on else MUTED,
                        linewidth=1.0, alpha=alpha, zorder=3))


def bar(ax, x, y, length, color, alpha=1.0, h=1.5):
    if length > 0.05:
        ax.add_patch(FancyBboxPatch((x, y - h / 2), length, h, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=color, edgecolor="none", alpha=alpha, zorder=2))


def bracket(ax, x, y0, y1, text, color, alpha):
    ax.plot([x, x + 0.8, x + 0.8, x], [y0, y0, y1, y1], color=color, linewidth=1.4, alpha=alpha)
    ax.text(x + 1.8, (y0 + y1) / 2, text, va="center", ha="left", fontsize=10.5, color=color, alpha=alpha)


def frame(t):
    fig = plt.figure(figsize=(10, 3.6), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    # 1. prompt into the model, one layer lights up
    a = progress(t, "prompt", 0, 0.6)
    ax.add_patch(FancyBboxPatch((1.5, 15), 9, 6, boxstyle="round,pad=0,rounding_size=1", facecolor="white",
                                edgecolor=INK, linewidth=1.4, alpha=a))
    ax.text(6, 18, "prompt", ha="center", va="center", fontsize=11, color=INK, alpha=a)
    ax.add_patch(FancyArrowPatch((11, 18), (14.2, 18), arrowstyle="-|>", mutation_scale=12, color=INK,
                                 linewidth=1.4, alpha=a))
    lit = progress(t, "prompt", 0.7, 0.7)
    for i, x in enumerate(LAYERS_X):
        ax.add_patch(FancyBboxPatch((x, 12.5), 2.8, 11, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=mix(LIGHT, PINK, lit) if i == LIT else LIGHT, edgecolor="none",
                                    alpha=a))
    ax.text(LAYERS_X[2] + 1.4, 25.2, "model", ha="center", fontsize=10, color=MUTED, alpha=a)
    out = progress(t, "prompt", 1.0, 0.6)    # the model's output gives the target y
    end = LAYERS_X[-1] + 2.8
    ax.add_patch(FancyArrowPatch((end + 0.4, 18), (end + 3.2, 18), arrowstyle="-|>", mutation_scale=11, color=INK,
                                 linewidth=1.3, alpha=out))
    ax.text(end + 3.8, 18, "y", ha="left", va="center", fontsize=14, style="italic", color=DEEP, alpha=out)
    ax.text(end + 0.2, 15.3, "from logits", ha="left", va="center", fontsize=9, color=MUTED, alpha=out)

    # 2. the lit layer becomes a row of binary SAE features
    b = progress(t, "feats", 0, 0.9)
    if b > 0:
        ax.add_patch(FancyArrowPatch((LAYERS_X[LIT] + 1.4, 12.3), (LAYERS_X[LIT] + 1.4, 8.2), arrowstyle="-|>",
                                     mutation_scale=10, color=INK, linewidth=1.2, alpha=b))
        for j, x in enumerate(FCOLS):
            dot(ax, x, FROW_Y, X[0, j], alpha=progress(t, "feats", 0.3 + 0.07 * j, 0.4))
        ax.text(FCOLS[0] - 0.8, 8.4, "SAE features", ha="left", fontsize=10, color=MUTED, alpha=b)

    # 3. many prompts stack into X, each with its target y
    c = progress(t, "matrix", 0, 0.5)
    if c > 0:
        ax.add_patch(FancyArrowPatch((FCOLS[-1] + 1.4, FROW_Y), (MX[0] - 1.6, ROW_Y[-1] - 0.6), arrowstyle="-|>",
                                     connectionstyle="arc3,rad=0.25", mutation_scale=11, color=INK, linewidth=1.2,
                                     alpha=c))
        ax.text(MX[0] - 2.4, ROW_Y[0], "X", ha="right", va="center", fontsize=13, style="italic", color=INK,
                alpha=c)
        ax.text(YX0, 26.6, "y", ha="left", fontsize=13, style="italic", color=INK, alpha=c)
        ax.plot([YX0, YX0], [ROW_Y[-1] - 1.3, ROW_Y[0] + 1.3], color=INK, linewidth=0.8, alpha=c)

    # 4. the pattern lights up, its rows slide to the top, and their y is higher
    m = progress(t, "mine", 0, 1.0)          # pattern node and its dots
    sort = progress(t, "mine", 1.3, 1.3)     # rows regroup
    yb = progress(t, "mine", 2.7, 0.7)       # y bars of the two groups
    br = progress(t, "mine", 3.3, 0.6)       # brackets
    for i in range(len(X)):
        r = progress(t, "matrix", 0.2 + 0.25 * i, 0.5)
        if r <= 0:
            continue
        yy = ROW_Y[i] + (ROW_Y[SLOT[i]] - ROW_Y[i]) * sort
        for j, x in enumerate(MX):
            hit = i in ON and j in PATTERN
            dot(ax, x, yy, X[i, j], alpha=r, color=mix(INK, PINK, m) if hit else INK)
        color = mix(BLUE, PINK, yb) if i in ON else BLUE
        bar(ax, YX0, yy, 10 * Y[i] * r, color, alpha=r * (1.0 if i in ON else 1.0 - 0.45 * yb))
    if m > 0:
        for j in PATTERN:
            ax.plot([UNIT[0], MX[j]], [UNIT[1] - 1.0, ROW_Y[0] + 1.4], color=PINK, linewidth=1.6, alpha=m, zorder=2)
        ax.add_patch(Circle(UNIT, 1.0, facecolor=PINK, edgecolor="white", linewidth=1.5, alpha=m, zorder=4))
        ax.text(UNIT[0] + 1.8, UNIT[1], "pattern", va="center", fontsize=10, color=INK, alpha=m)
    lab = br * (1 - progress(t, "test", 0, 0.35))
    if lab > 0:
        top, low = len(ON), len(X) - len(ON)
        bracket(ax, YX0 + 10.4, ROW_Y[0] + 1.0, ROW_Y[top - 1] - 1.0, "pattern fires → high y", DEEP, lab)
        bracket(ax, YX0 + 10.4, ROW_Y[top] + 1.0, ROW_Y[top + low - 1] - 1.0, "doesn't fire → low y", MUTED, lab)

    # 5. causal test: switch the pattern off, compare with switching off random features
    d = progress(t, "test", 0.4, 0.6)
    if d > 0:
        shrink = progress(t, "test", 1.3, 1.4)
        high, low = float(Y[ON].mean()), float(np.delete(Y, ON).mean())
        for k, (label, color, after) in enumerate((("pattern off", PINK, low), ("random off", BLUE, high - 0.03))):
            yy = 21 - 9 * k
            ax.text(82, yy + 2.6, label, fontsize=10, color=INK, alpha=d)
            bar(ax, 82, yy, 13 * (high + (after - high) * shrink), color, alpha=d, h=1.6)
            ax.plot([82 + 13 * high] * 2, [yy - 1.4, yy + 1.4], color=INK, linewidth=1.4, alpha=d * 0.8)
        ax.text(82, 7.5, "| = y before", fontsize=9, color=MUTED, alpha=d)

    # caption
    scene = next((k for k, (a0, b0) in S.items() if a0 <= t < b0), "hold")
    ax.text(50, 1.0, CAPTION[scene], ha="center", va="bottom", fontsize=13, color=INK, fontweight="bold")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


frames = [frame(i / FPS) for i in range(int(S["hold"][1] * FPS))]
white = Image.new("RGB", frames[0].size, "white")
fade = int(0.5 * FPS)
for k in range(fade):
    frames[-fade + k] = Image.blend(frames[-fade + k], white, (k + 1) / fade)
palette = frames[int(S["test"][1] * FPS)].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
# merge identical consecutive frames ourselves so pauses keep their full length
merged, durations = [frames[0]], [1000 / FPS]
for f in frames[1:]:
    if f.tobytes() == merged[-1].tobytes():
        durations[-1] += 1000 / FPS
    else:
        merged.append(f)
        durations.append(1000 / FPS)
ends = np.round(np.cumsum(durations), -1)                # GIF delays are in steps of 10 ms
durations = np.diff(np.concatenate([[0], ends])).astype(int).tolist()
merged[0].save(OUT, save_all=True, append_images=merged[1:], duration=durations, loop=0,
               optimize=False, disposal=1)
print(OUT, len(merged), "frames", round(sum(durations) / 1000, 2), "s")
