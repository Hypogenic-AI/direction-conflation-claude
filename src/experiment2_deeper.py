"""
Deeper Direction Conflation Analysis
=====================================
Focus on the strongest conflation signals from experiment 1:
1. The cities truth direction conflates truth with geographic affirmation
2. Finding directions that have opposite effects on different token predictions
3. More sensitive metrics: top-k token changes, actual generation differences
"""

import os
import json
import random
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda:0"
BASE_DIR = Path("/workspaces/direction-conflation-claude")
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

import transformer_lens
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
model.eval()

# Load datasets
DATA_DIR = BASE_DIR / "datasets" / "geometry_of_truth"
cities = pd.read_csv(DATA_DIR / "cities.csv")
neg_cities = pd.read_csv(DATA_DIR / "neg_cities.csv")
companies = pd.read_csv(DATA_DIR / "companies_true_false.csv")
common_claim = pd.read_csv(DATA_DIR / "common_claim_true_false.csv")
larger_than = pd.read_csv(DATA_DIR / "larger_than.csv")

# ============================================================
# Experiment A: What does the "truth direction" actually encode?
# ============================================================
# Find the top tokens whose logits change most when we add the direction

print("="*60)
print("EXPERIMENT A: What does the cities truth direction encode?")
print("="*60)

def get_activations(statements, layer, batch_size=32):
    all_acts = []
    all_last_pos = []
    for i in range(0, len(statements), batch_size):
        batch = statements[i:i+batch_size]
        tokens = model.to_tokens(batch, prepend_bos=True)
        _, cache = model.run_with_cache(tokens, names_filter=f"blocks.{layer}.hook_resid_post")
        acts = cache[f"blocks.{layer}.hook_resid_post"]
        last_pos = (tokens != model.tokenizer.pad_token_id).sum(dim=1) - 1
        batch_acts = acts[torch.arange(len(batch)), last_pos]
        all_acts.append(batch_acts.detach().cpu())
        del cache
        torch.cuda.empty_cache()
    return torch.cat(all_acts, dim=0)

# Extract truth direction from cities at layer 6 (mid-layer, good balance)
layer = 6
true_stmts = cities[cities['label']==1]['statement'].tolist()[:150]
false_stmts = cities[cities['label']==0]['statement'].tolist()[:150]
acts_true = get_activations(true_stmts, layer)
acts_false = get_activations(false_stmts, layer)
truth_dir = (acts_true.mean(0) - acts_false.mean(0))
truth_dir = truth_dir / truth_dir.norm()

# What tokens does this direction promote in the unembedding?
# direction @ W_U gives us the logit change for each token
W_U = model.W_U.detach().cpu()  # [d_model, vocab_size]
logit_effect = truth_dir @ W_U  # [vocab_size]

# Top promoted and suppressed tokens
top_k = 30
top_promoted = logit_effect.topk(top_k)
top_suppressed = logit_effect.topk(top_k, largest=False)

print(f"\nTop {top_k} tokens PROMOTED by truth direction (layer {layer}):")
for i in range(top_k):
    tok_id = top_promoted.indices[i].item()
    tok_str = model.tokenizer.decode([tok_id])
    score = top_promoted.values[i].item()
    print(f"  {score:+.3f}  |{tok_str}|")

print(f"\nTop {top_k} tokens SUPPRESSED by truth direction (layer {layer}):")
for i in range(top_k):
    tok_id = top_suppressed.indices[i].item()
    tok_str = model.tokenizer.decode([tok_id])
    score = top_suppressed.values[i].item()
    print(f"  {score:+.3f}  |{tok_str}|")

# ============================================================
# Experiment B: Actual next-token prediction changes
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT B: How does intervention change actual predictions?")
print("="*60)

def get_prediction_changes(statements, direction, layer, alpha=5.0, n_show=5):
    """Show how top predictions change with intervention."""
    results = []
    direction_dev = direction.to(DEVICE)

    for stmt in statements[:n_show]:
        tokens = model.to_tokens(stmt, prepend_bos=True)
        last_pos = tokens.shape[1] - 1

        # Without intervention
        logits_before = model(tokens)[0, last_pos]
        probs_before = torch.softmax(logits_before, dim=0)
        top5_before = probs_before.topk(5)

        # With intervention
        def hook_fn(activation, hook):
            activation[:, :, :] += alpha * direction_dev
            return activation

        logits_after = model.run_with_hooks(
            tokens, fwd_hooks=[(f"blocks.{layer}.hook_resid_post", hook_fn)]
        )[0, last_pos]
        probs_after = torch.softmax(logits_after, dim=0)
        top5_after = probs_after.topk(5)

        result = {
            'statement': stmt[:80],
            'before': [(model.tokenizer.decode([top5_before.indices[i].item()]),
                       top5_before.values[i].item())
                      for i in range(5)],
            'after': [(model.tokenizer.decode([top5_after.indices[i].item()]),
                      top5_after.values[i].item())
                     for i in range(5)],
        }
        results.append(result)

        print(f"\n  Statement: {stmt[:80]}...")
        print(f"  Before: {', '.join(f'{t}({p:.3f})' for t,p in result['before'][:3])}")
        print(f"  After:  {', '.join(f'{t}({p:.3f})' for t,p in result['after'][:3])}")

    return results

print("\n--- Cities (true statements) ---")
get_prediction_changes(true_stmts[:5], truth_dir, layer)

print("\n--- Cities (false statements) ---")
get_prediction_changes(false_stmts[:5], truth_dir, layer)

print("\n--- Negated cities (true = 'is NOT in wrong country') ---")
neg_true = neg_cities[neg_cities['label']==1]['statement'].tolist()
get_prediction_changes(neg_true[:5], truth_dir, layer)

print("\n--- Companies ---")
comp_true = companies[companies['label']==1]['statement'].tolist()
get_prediction_changes(comp_true[:5], truth_dir, layer)

print("\n--- Larger than ---")
lt_true = larger_than[larger_than['label']==1]['statement'].tolist()
get_prediction_changes(lt_true[:5], truth_dir, layer)

# ============================================================
# Experiment C: Finding a STRONGLY conflated direction
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT C: Sentiment direction applied to factual statements")
print("="*60)

# Create simple sentiment contrast
positive_stmts = [
    "I love this movie, it was absolutely",
    "This is the best day of my life, I feel",
    "The weather is beautiful and I am very",
    "She gave an incredible performance that was",
    "The food was delicious and the service was",
    "I had an amazing experience at the",
    "The sunset was breathtaking and absolutely",
    "This book is wonderful and truly",
    "The team did an outstanding job and",
    "I'm so happy and grateful for this",
] * 5  # Repeat for more stable direction

negative_stmts = [
    "I hate this movie, it was absolutely",
    "This is the worst day of my life, I feel",
    "The weather is terrible and I am very",
    "She gave an awful performance that was",
    "The food was disgusting and the service was",
    "I had a horrible experience at the",
    "The sunset was ugly and absolutely",
    "This book is terrible and truly",
    "The team did a poor job and",
    "I'm so miserable and frustrated with this",
] * 5

# Extract sentiment direction
sent_layer = 6
acts_pos = get_activations(positive_stmts, sent_layer)
acts_neg = get_activations(negative_stmts, sent_layer)
sentiment_dir = (acts_pos.mean(0) - acts_neg.mean(0))
sentiment_dir = sentiment_dir / sentiment_dir.norm()

print(f"\nSentiment direction cosine similarity with truth direction: "
      f"{torch.dot(sentiment_dir, truth_dir).item():.4f}")

# What tokens does the sentiment direction promote?
sent_logit_effect = sentiment_dir @ W_U
top_sent = sent_logit_effect.topk(15)
bot_sent = sent_logit_effect.topk(15, largest=False)

print(f"\nTop tokens PROMOTED by sentiment direction:")
for i in range(15):
    tok_id = top_sent.indices[i].item()
    tok_str = model.tokenizer.decode([tok_id])
    score = top_sent.values[i].item()
    print(f"  {score:+.3f}  |{tok_str}|")

print(f"\nTop tokens SUPPRESSED by sentiment direction:")
for i in range(15):
    tok_id = bot_sent.indices[i].item()
    tok_str = model.tokenizer.decode([tok_id])
    score = bot_sent.values[i].item()
    print(f"  {score:+.3f}  |{tok_str}|")

# Now apply sentiment direction to factual statements
print("\n--- Applying SENTIMENT direction to factual cities statements ---")
get_prediction_changes(true_stmts[:5], sentiment_dir, sent_layer, alpha=8.0)

print("\n--- Applying SENTIMENT direction to larger_than statements ---")
get_prediction_changes(lt_true[:5], sentiment_dir, sent_layer, alpha=8.0)

# ============================================================
# Experiment D: Finding a direction with OPPOSITE effects
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT D: Direction with opposite effects in different contexts")
print("="*60)

# Strategy: Find a direction that correlates with both a geographic feature
# AND something else. For example, directions that correlate with both
# "country" and "language" might push different things in different contexts.

# Create a "geographic knowledge" direction from city-country associations
# vs a "correctness" direction, then look for conflation

# Let's find PCA directions of the truth-labeled activations and see if
# any principal component has opposite correlations with labels in different datasets

from sklearn.decomposition import PCA

# Collect activations from multiple datasets at layer 6
dataset_acts = {}
dataset_labels_arr = {}

for name, df in [("cities", cities), ("neg_cities", neg_cities),
                  ("companies", companies), ("larger_than", larger_than)]:
    stmts = df['statement'].tolist()[:200]
    labels = df['label'].tolist()[:200]
    acts = get_activations(stmts, 6)
    dataset_acts[name] = acts.numpy()
    dataset_labels_arr[name] = np.array(labels)

# For each dataset, find the correlation of each direction with truth labels
# Then look for directions that have OPPOSITE correlations

# Combine all activations and do PCA
all_acts = np.concatenate([dataset_acts[n] for n in dataset_acts])
pca = PCA(n_components=50)
pca_acts = pca.fit_transform(all_acts)

# Split back
idx = 0
pca_by_dataset = {}
for name in dataset_acts:
    n = len(dataset_acts[name])
    pca_by_dataset[name] = pca_acts[idx:idx+n]
    idx += n

# For each PC, compute correlation with labels in each dataset
print("\nPC correlations with truth labels across datasets:")
print(f"{'PC':>4} {'cities':>10} {'neg_cities':>12} {'companies':>12} {'larger_than':>12}")
print("-" * 60)

conflated_pcs = []
for pc in range(20):
    corrs = {}
    for name in pca_by_dataset:
        if len(np.unique(dataset_labels_arr[name])) > 1:
            r, p = stats.pointbiserialr(dataset_labels_arr[name], pca_by_dataset[name][:, pc])
            corrs[name] = r
        else:
            corrs[name] = 0

    # Check for sign disagreement
    signs = [np.sign(corrs[n]) for n in corrs if corrs[n] != 0]
    has_conflict = len(set(signs)) > 1

    marker = " ***CONFLATED***" if has_conflict else ""
    print(f"{pc:>4} {corrs.get('cities',0):>10.3f} {corrs.get('neg_cities',0):>12.3f} "
          f"{corrs.get('companies',0):>12.3f} {corrs.get('larger_than',0):>12.3f}{marker}")

    if has_conflict and max(abs(corrs.get(n, 0)) for n in corrs) > 0.1:
        conflated_pcs.append((pc, corrs))

# ============================================================
# Experiment E: Direct demonstration with carefully chosen contexts
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT E: Constructing contexts where same direction has opposite effects")
print("="*60)

# The strongest finding: cities direction is anti-correlated with neg_cities
# This means the direction encodes "affirmative geographic correctness" not "truth"
# When you negate the statement, the same direction should push OPPOSITE to truth

# More carefully: measure the probe accuracy of the cities truth direction
# on each dataset

def probe_accuracy(acts, labels, direction):
    """Classify using sign of projection onto direction."""
    projs = acts @ direction.numpy()
    preds = (projs > projs.mean()).astype(int)
    acc = (preds == labels).mean()
    # Also try flipped
    acc_flipped = (1 - preds == labels).mean()
    return max(acc, acc_flipped), acc > acc_flipped

print("\nProbe accuracy of cities truth direction on each dataset:")
for name in ["cities", "neg_cities", "companies", "larger_than"]:
    acts = dataset_acts[name]
    labels = dataset_labels_arr[name]
    acc, is_aligned = probe_accuracy(acts, labels, truth_dir)
    alignment = "ALIGNED" if is_aligned else "FLIPPED"
    print(f"  {name:25s}: {acc:.3f} ({alignment})")

# ============================================================
# Experiment F: Intervention with matched vs mismatched directions
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT F: Quantifying intervention effect reversal")
print("="*60)

# Extract direction from each dataset
directions = {}
for name, df in [("cities", cities), ("neg_cities", neg_cities),
                  ("companies", companies), ("larger_than", larger_than)]:
    true_s = df[df['label']==1]['statement'].tolist()[:100]
    false_s = df[df['label']==0]['statement'].tolist()[:100]
    if len(true_s) > 10 and len(false_s) > 10:
        acts_t = get_activations(true_s, 6)
        acts_f = get_activations(false_s, 6)
        d = (acts_t.mean(0) - acts_f.mean(0))
        d = d / d.norm()
        directions[name] = d

# Cross-apply each direction and measure if it pushes correct way
print("\nIntervention effects (positive = pushes toward 'true' label):")
print(f"{'Direction\\Dataset':>25s}", end="")
for target_name in ["cities", "neg_cities", "companies", "larger_than"]:
    print(f" {target_name:>14s}", end="")
print()
print("-" * 85)

cross_effects = {}
for dir_name in directions:
    cross_effects[dir_name] = {}
    print(f"{dir_name:>25s}", end="")
    for target_name, target_df in [("cities", cities), ("neg_cities", neg_cities),
                                     ("companies", companies), ("larger_than", larger_than)]:
        stmts = target_df['statement'].tolist()[:100]
        labels = np.array(target_df['label'].tolist()[:100])
        acts = get_activations(stmts, 6)

        # Project onto direction
        projs = (acts @ directions[dir_name]).numpy()

        # Correlation with labels (positive = aligned with truth)
        if len(np.unique(labels)) > 1:
            r, p = stats.pointbiserialr(labels, projs)
        else:
            r = 0
        cross_effects[dir_name][target_name] = r
        print(f" {r:>14.3f}", end="")
    print()

# Save cross_effects
with open(RESULTS_DIR / "cross_effects.json", 'w') as f:
    json.dump(cross_effects, f, indent=2)

# ============================================================
# Experiment G: Finding a direction conflated between concepts
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT G: Finding directions conflated between geography and size")
print("="*60)

# Create contexts where a geographic direction might interfere with
# number comparison. This is the real test of conflation: a direction
# that means one thing in context A and something different in context B.

# Find the first principal component that has OPPOSITE sign correlations
# between cities and some other dataset. We already found these above.

if conflated_pcs:
    best_pc, best_corrs = conflated_pcs[0]
    print(f"\nMost conflated PC: PC{best_pc}")
    print(f"  Correlations: {best_corrs}")

    # Reconstruct this direction in original space
    conflated_dir = torch.tensor(pca.components_[best_pc], dtype=torch.float32)
    conflated_dir = conflated_dir / conflated_dir.norm()

    # Show what tokens it promotes/suppresses
    conflict_logit = conflated_dir @ W_U
    top_c = conflict_logit.topk(10)
    bot_c = conflict_logit.topk(10, largest=False)

    print(f"\n  Top promoted tokens:")
    for i in range(10):
        tok = model.tokenizer.decode([top_c.indices[i].item()])
        print(f"    {top_c.values[i].item():+.3f} |{tok}|")

    print(f"\n  Top suppressed tokens:")
    for i in range(10):
        tok = model.tokenizer.decode([bot_c.indices[i].item()])
        print(f"    {bot_c.values[i].item():+.3f} |{tok}|")

    # Show intervention effects on specific examples from each dataset
    print("\n  Intervention effects on cities:")
    get_prediction_changes(true_stmts[:3], conflated_dir, 6, alpha=10.0, n_show=3)

    print("\n  Intervention effects on neg_cities:")
    get_prediction_changes(neg_true[:3], conflated_dir, 6, alpha=10.0, n_show=3)

# ============================================================
# Summary visualization
# ============================================================

print("\n\nGenerating summary visualizations...")

# Figure: Cross-effects heatmap
fig, ax = plt.subplots(figsize=(10, 7))
dir_order = ["cities", "neg_cities", "companies", "larger_than"]
matrix = np.array([[cross_effects.get(d, {}).get(t, 0) for t in dir_order] for d in dir_order])

im = ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(dir_order)))
ax.set_yticks(range(len(dir_order)))
labels = [n.replace('_true_false', '') for n in dir_order]
ax.set_xticklabels(labels, fontsize=11)
ax.set_yticklabels(labels, fontsize=11)
ax.set_xlabel('Target dataset', fontsize=12)
ax.set_ylabel('Direction source', fontsize=12)

for i in range(len(dir_order)):
    for j in range(len(dir_order)):
        color = 'white' if abs(matrix[i,j]) > 0.5 else 'black'
        ax.text(j, i, f'{matrix[i,j]:.3f}', ha='center', va='center',
                fontsize=12, fontweight='bold', color=color)

plt.colorbar(im, label='Correlation with truth labels')
ax.set_title('Direction Conflation: Cross-Application of Truth Directions\n'
             '(Positive = direction aligns with truth, Negative = direction opposes truth)',
             fontsize=13)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "cross_effects_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()

# Figure: PC conflation
if conflated_pcs:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart of correlations for top conflated PCs
    ax = axes[0]
    pc_indices = [pc for pc, _ in conflated_pcs[:5]]
    x = np.arange(len(pc_indices))
    width = 0.2
    for i, ds_name in enumerate(["cities", "neg_cities", "companies", "larger_than"]):
        vals = [conflated_pcs[j][1].get(ds_name, 0) for j in range(min(5, len(conflated_pcs)))]
        ax.bar(x + i*width, vals, width, label=ds_name.replace('_true_false', ''))
    ax.set_xticks(x + 1.5*width)
    ax.set_xticklabels([f'PC{pc}' for pc in pc_indices])
    ax.set_ylabel('Correlation with truth labels')
    ax.set_title('Conflated Principal Components\n(opposite correlations across datasets)')
    ax.legend(fontsize=8)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

    # Scatter plot showing conflation for the top PC
    ax = axes[1]
    best_pc_idx = conflated_pcs[0][0]
    for ds_name, color, marker in [("cities", "blue", "o"), ("neg_cities", "red", "s"),
                                    ("companies", "green", "^"), ("larger_than", "purple", "d")]:
        labels = dataset_labels_arr[ds_name]
        projs = pca_by_dataset[ds_name][:, best_pc_idx]
        ax.scatter(projs[labels==1], [ds_name]*sum(labels==1),
                   c=color, marker=marker, alpha=0.3, s=20, label=f'{ds_name} (true)')
        ax.scatter(projs[labels==0], [ds_name]*sum(labels==0),
                   c=color, marker='x', alpha=0.3, s=20)

    ax.set_xlabel(f'Projection onto PC{best_pc_idx}')
    ax.set_title(f'PC{best_pc_idx}: Same direction, different meaning')
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pc_conflation.png", dpi=150, bbox_inches='tight')
    plt.close()

print("All additional visualizations saved.")
print("\n" + "="*60)
print("DEEPER ANALYSIS COMPLETE")
print("="*60)
