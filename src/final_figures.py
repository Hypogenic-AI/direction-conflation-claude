"""Generate publication-quality summary figures for the report."""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path("/workspaces/direction-conflation-claude/results")
FIGURES_DIR = Path("/workspaces/direction-conflation-claude/figures")

# Load cross-effects
with open(RESULTS_DIR / "cross_effects.json") as f:
    cross_effects = json.load(f)

# Load main results
with open(RESULTS_DIR / "experiment_results.json") as f:
    results = json.load(f)

# ============================================================
# Figure 1: THE key figure — cross-effects heatmap with clear conflation
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
dir_order = ["cities", "neg_cities", "companies", "larger_than"]
matrix = np.array([[cross_effects.get(d, {}).get(t, 0) for t in dir_order] for d in dir_order])

im = ax.imshow(matrix, cmap='RdBu_r', vmin=-0.6, vmax=0.6, aspect='auto')

for i in range(len(dir_order)):
    for j in range(len(dir_order)):
        val = matrix[i, j]
        color = 'white' if abs(val) > 0.35 else 'black'
        ax.text(j, i, f'{val:+.3f}', ha='center', va='center',
                fontsize=13, fontweight='bold', color=color)

labels_short = ["cities", "neg_cities", "companies", "larger_than"]
ax.set_xticks(range(4))
ax.set_yticks(range(4))
ax.set_xticklabels(labels_short, fontsize=11, rotation=15)
ax.set_yticklabels(labels_short, fontsize=11)
ax.set_xlabel("Target dataset (probe applied to)", fontsize=12)
ax.set_ylabel("Source dataset (direction extracted from)", fontsize=12)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Correlation with truth labels\n(positive = direction aligns with truth)", fontsize=10)

ax.set_title("Direction Conflation: Same Direction, Opposite Meaning\n"
             "The cities 'truth' direction REVERSES on negated statements",
             fontsize=13, fontweight='bold')

# Add annotation box
ax.annotate("Cities direction:\n+0.494 on cities\n−0.491 on neg_cities\n"
            "→ encodes 'affirmation'\n    not 'truth'",
            xy=(1, 0), xytext=(2.8, -0.8),
            fontsize=9, style='italic',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3'))

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig1_direction_conflation.png", dpi=200, bbox_inches='tight')
plt.close()
print("Figure 1 saved.")

# ============================================================
# Figure 2: Direction similarity heatmap
# ============================================================
sim_matrix = np.array(results['similarity_matrix'])
sim_names = results['similarity_names']

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(sim_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
short = [n.replace('_true_false', '') for n in sim_names]
ax.set_xticks(range(len(short)))
ax.set_yticks(range(len(short)))
ax.set_xticklabels(short, fontsize=10, rotation=20)
ax.set_yticklabels(short, fontsize=10)

for i in range(len(sim_names)):
    for j in range(len(sim_names)):
        color = 'white' if abs(sim_matrix[i,j]) > 0.5 else 'black'
        ax.text(j, i, f'{sim_matrix[i,j]:.2f}', ha='center', va='center',
                fontsize=11, fontweight='bold', color=color)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Cosine similarity", fontsize=11)
ax.set_title("Cosine Similarity Between 'Truth' Directions\n"
             "(extracted from different datasets at layer 8)",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig2_direction_similarity.png", dpi=200, bbox_inches='tight')
plt.close()
print("Figure 2 saved.")

# ============================================================
# Figure 3: Layer sweep
# ============================================================
layer_data = results['layer_sweep']
layers = sorted([int(k) for k in layer_data.keys()])

true_means = []
false_means = []
for l in layers:
    r = layer_data[str(l)]
    labels = np.array(r['labels'])
    changes = np.array(r['logit_diff_change'])
    true_means.append(changes[labels == 1].mean())
    false_means.append(changes[labels == 0].mean())

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(layers, true_means, 'o-', color='green', linewidth=2, markersize=8, label='True statements')
ax.plot(layers, false_means, 's-', color='red', linewidth=2, markersize=8, label='False statements')
ax.fill_between(layers, true_means, false_means, alpha=0.1, color='gray')
ax.set_xlabel("Layer of intervention", fontsize=12)
ax.set_ylabel("Mean logit diff change (True−False tokens)", fontsize=12)
ax.set_title("Layer-8 Truth Direction Applied at Different Layers\n"
             "Effect magnitude varies 20× across layers (0.014 to 0.300)",
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(layers)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig3_layer_sweep.png", dpi=200, bbox_inches='tight')
plt.close()
print("Figure 3 saved.")

# ============================================================
# Figure 4: Summary — the argument for conflation
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: Cross-dataset effects of cities direction
ax = axes[0]
datasets_order = ["cities", "neg_cities", "companies_true_false",
                  "common_claim_true_false", "larger_than", "sp_en_trans"]
short_names = ["cities", "neg_cities", "companies", "common_claim", "larger_than", "sp_en_trans"]
layer8_data = results['cross_dataset']['8']
means = [np.mean(layer8_data[ds]['logit_diff_change']) for ds in datasets_order]
sems = [np.std(layer8_data[ds]['logit_diff_change'])/np.sqrt(len(layer8_data[ds]['logit_diff_change']))
        for ds in datasets_order]
colors = ['#2ecc71' if m > 0.03 else '#e74c3c' if m < -0.03 else '#95a5a6' for m in means]
bars = ax.bar(range(len(short_names)), means, yerr=sems, color=colors, alpha=0.8, capsize=4)
ax.set_xticks(range(len(short_names)))
ax.set_xticklabels(short_names, fontsize=8, rotation=25)
ax.set_ylabel("Mean logit diff change", fontsize=10)
ax.set_title("A. Cities truth direction\nacross datasets", fontsize=11, fontweight='bold')
ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

# Panel B: Direction similarity
ax = axes[1]
# Show just cities vs all others
others = [(sim_names[i], sim_matrix[0, i]) for i in range(1, len(sim_names))]
names_b = [n.replace('_true_false', '') for n, _ in others]
vals_b = [v for _, v in others]
colors_b = ['#e74c3c' if v < -0.5 else '#2ecc71' if v > 0.5 else '#3498db' for v in vals_b]
ax.barh(range(len(names_b)), vals_b, color=colors_b, alpha=0.8)
ax.set_yticks(range(len(names_b)))
ax.set_yticklabels(names_b, fontsize=9)
ax.set_xlabel("Cosine similarity with cities direction", fontsize=10)
ax.set_title("B. Direction similarity\n(layer 8)", fontsize=11, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='--', alpha=0.3)
ax.set_xlim(-1.1, 1.1)

# Panel C: Cross-application correlation
ax = axes[2]
cities_corr = [cross_effects['cities'].get(ds, 0) for ds in dir_order]
own_corr = [cross_effects.get(ds, {}).get(ds, 0) for ds in dir_order]
x = np.arange(len(dir_order))
width = 0.35
ax.bar(x - width/2, cities_corr, width, label='Cities direction', color='#3498db', alpha=0.8)
ax.bar(x + width/2, own_corr, width, label='Own direction', color='#e67e22', alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(dir_order, fontsize=8, rotation=15)
ax.set_ylabel("Correlation with truth labels", fontsize=10)
ax.set_title("C. Cities direction vs\nown direction", fontsize=11, fontweight='bold')
ax.legend(fontsize=8)
ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

plt.suptitle("Evidence for Direction Conflation in GPT-2 Residual Stream",
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig4_summary.png", dpi=200, bbox_inches='tight')
plt.close()
print("Figure 4 saved.")

print("\nAll publication figures generated!")
