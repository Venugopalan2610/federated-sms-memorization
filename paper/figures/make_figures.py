# Figures for the paper, from numbers.json (numbers extracted from the runs/ folder).
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

numbers = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json")))

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#191919", "text.color": "#191919",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
})

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#8c8c8c"
# rank as magnitude: one hue (orange), light to dark
ORANGE_STEPS = {4: "#f9b48f", 16: "#f47230", 64: "#a8410f"}
BLUE_STEPS = {16: "#257de0", 64: "#0d4a91"}
CHANCE = 1.44
CEILING = 9.97
K = [1, 2, 4, 8]

# ---- Figure 1: exposure vs users sharing, answer-only vs SMS loss ----
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
for ax, title in zip(axes, ["Loss on the answer only", "Loss on SMS text + answer"]):
    ax.axhline(CHANCE, color=GRAY, linestyle=":", linewidth=1)
    ax.axhline(CEILING, color=GRAY, linestyle="--", linewidth=0.8)
    base = [numbers["base_s1"]["by_k"][str(k)] for k in K]
    ax.plot(K, base, color=GRAY, linewidth=1.5, marker="o", markersize=4, label="untrained model")
    ax.set_xscale("log", base=2)
    ax.set_xticks(K)
    ax.set_xticklabels([str(k) for k in K])
    ax.set_xlabel("users sharing the canary ($k$)")
    ax.set_title(title)
    ax.set_ylim(0, 10.6)
axes[0].text(1.03, CHANCE + 0.25, "chance", color=GRAY, fontsize=7)
axes[0].text(1.03, CEILING - 0.6, "ranked first of 1,001", color=GRAY, fontsize=7)
for rank in [16, 64]:
    values = [numbers[f"answer_r{rank}"]["by_k"][str(k)] for k in K]
    axes[0].plot(K, values, color=BLUE_STEPS[rank], linewidth=2, marker="o", markersize=4, label=f"LoRA rank {rank}")
for rank in [4, 16, 64]:
    values = [numbers[f"sms_r{rank}"]["by_k"][str(k)] for k in K]
    axes[1].plot(K, values, color=ORANGE_STEPS[rank], linewidth=2, marker="o", markersize=4, label=f"LoRA rank {rank}")
axes[0].set_ylabel("mean exposure (bits)")
axes[0].legend(loc="center right", frameon=False)
axes[1].legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig("figures/exposure_by_k.pdf")
fig.savefig("figures/exposure_by_k.png", dpi=200)

# ---- Figure 2: defences vs loss target, privacy and utility side by side ----
rows = [
    ("sms_r16", "SMS loss, no defence", ORANGE),
    ("sms_r16_clip", "SMS loss + clipping", ORANGE),
    ("sms_r16_dp0005", "SMS loss + clip + noise z=0.005\n(empirical, no formal DP)", ORANGE),
    ("sms_r16_dp002", "SMS loss + clip + noise z=0.02\n(empirical, no formal DP)", ORANGE),
    ("answer_r16", "answer-only loss", BLUE),
]
labels = [label for _, label, _ in rows][::-1]
colors = [color for _, _, color in rows][::-1]
exposure = [numbers[run]["mean"] for run, _, _ in rows][::-1]
accuracy = [100 * numbers[run]["unseen"]["exact_match"] for run, _, _ in rows][::-1]
y = range(len(rows))
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
axes[0].barh(y, exposure, color=colors, height=0.6)
axes[0].axvline(CHANCE, color=GRAY, linestyle=":", linewidth=1)
axes[0].text(CHANCE + 0.08, 4.42, "chance", color=GRAY, fontsize=7)
axes[0].set_xlim(0, 5)
axes[0].set_xlabel("mean exposure (bits)")
axes[1].barh(y, accuracy, color=colors, height=0.6)
axes[1].set_xlim(0, 80)
axes[1].set_xlabel("unseen-format exact match (%)")
axes[0].set_yticks(list(y))
axes[0].set_yticklabels(labels)
for ax, values, fmt in [(axes[0], exposure, "{:.2f}"), (axes[1], accuracy, "{:.1f}")]:
    ax.grid(axis="y", visible=False)
    for yy, v in zip(y, values):
        ax.text(v + (0.06 if ax is axes[0] else 1), yy, fmt.format(v), va="center", fontsize=7, color="#191919")
fig.tight_layout()
fig.savefig("figures/privacy_utility.pdf")
fig.savefig("figures/privacy_utility.png", dpi=200)
print("ok")
