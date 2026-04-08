"""
Direction Conflation Experiment
================================
Tests whether directions in the residual stream have different interventional
effects across contexts and layers in GPT-2 small.

Key idea: Extract a "truth" direction from one dataset (cities), then test
if intervening with that direction has consistent effects across other datasets
(negated cities, companies, common claims, larger_than).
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
from tqdm import tqdm
from scipy import stats

# Set seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Paths
BASE_DIR = Path("/workspaces/direction-conflation-claude")
DATA_DIR = BASE_DIR / "datasets" / "geometry_of_truth"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

# ============================================================
# 1. Load datasets
# ============================================================

def load_dataset(name):
    """Load a Geometry of Truth CSV dataset."""
    path = DATA_DIR / f"{name}.csv"
    df = pd.read_csv(path)
    return df

datasets = {}
dataset_names = [
    "cities", "neg_cities", "companies_true_false",
    "common_claim_true_false", "larger_than", "sp_en_trans"
]

for name in dataset_names:
    try:
        df = load_dataset(name)
        datasets[name] = df
        print(f"Loaded {name}: {len(df)} samples, columns: {list(df.columns)}")
    except Exception as e:
        print(f"Failed to load {name}: {e}")

# ============================================================
# 2. Load model with TransformerLens
# ============================================================

import transformer_lens
from transformer_lens import HookedTransformer

print("\nLoading GPT-2 small...")
model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
model.eval()
print(f"Model loaded: {model.cfg.n_layers} layers, d_model={model.cfg.d_model}")

# ============================================================
# 3. Collect residual stream activations
# ============================================================

def get_residual_activations(statements, layer, batch_size=32):
    """Get residual stream activations at a given layer for the last token of each statement."""
    all_acts = []
    for i in range(0, len(statements), batch_size):
        batch = statements[i:i+batch_size]
        tokens = model.to_tokens(batch, prepend_bos=True)
        # Get the position of the last non-padding token
        _, cache = model.run_with_cache(tokens, names_filter=f"blocks.{layer}.hook_resid_post")
        acts = cache[f"blocks.{layer}.hook_resid_post"]
        # Use last token position for each sequence
        last_pos = (tokens != model.tokenizer.pad_token_id).sum(dim=1) - 1
        batch_acts = acts[torch.arange(len(batch)), last_pos]
        all_acts.append(batch_acts.detach().cpu())
        del cache
        torch.cuda.empty_cache()
    return torch.cat(all_acts, dim=0)

def compute_mean_diff_direction(statements_true, statements_false, layer):
    """Compute mean-difference direction: mean(true) - mean(false), normalized."""
    acts_true = get_residual_activations(statements_true, layer)
    acts_false = get_residual_activations(statements_false, layer)
    direction = acts_true.mean(dim=0) - acts_false.mean(dim=0)
    direction = direction / direction.norm()
    return direction

# ============================================================
# 4. Intervention: add direction to residual stream
# ============================================================

def intervention_effect(statements, labels, direction, layer, alpha=4.0):
    """
    Measure the effect of adding alpha * direction to the residual stream at
    the given layer. Returns the change in log-probability of a "true"
    continuation vs "false" continuation for each statement.

    We measure: projection of each statement's activation onto the direction,
    and the logit change after intervention.
    """
    projections = []
    logit_diffs_before = []
    logit_diffs_after = []
    kl_divs = []

    # Tokens for "true" and "false" continuations
    true_token = model.to_single_token(" True")
    false_token = model.to_single_token(" False")
    yes_token = model.to_single_token(" Yes")
    no_token = model.to_single_token(" No")

    direction_device = direction.to(DEVICE)

    for i in range(0, len(statements), 16):
        batch = statements[i:i+16]
        batch_labels = labels[i:i+16]
        tokens = model.to_tokens(batch, prepend_bos=True)
        last_pos = (tokens != model.tokenizer.pad_token_id).sum(dim=1) - 1

        # Forward pass WITHOUT intervention
        logits_before = model(tokens)
        # Get logits at last position
        batch_logits_before = logits_before[torch.arange(len(batch)), last_pos]

        # Forward pass WITH intervention (hook)
        def hook_fn(activation, hook):
            # Add direction to all positions
            activation[:, :, :] += alpha * direction_device
            return activation

        logits_after = model.run_with_hooks(
            tokens,
            fwd_hooks=[(f"blocks.{layer}.hook_resid_post", hook_fn)]
        )
        batch_logits_after = logits_after[torch.arange(len(batch)), last_pos]

        # Compute projections onto direction (from cached activations)
        _, cache = model.run_with_cache(tokens, names_filter=f"blocks.{layer}.hook_resid_post")
        acts = cache[f"blocks.{layer}.hook_resid_post"]
        batch_acts = acts[torch.arange(len(batch)), last_pos]
        proj = (batch_acts @ direction_device).detach().cpu().numpy()
        projections.extend(proj.tolist())

        # Logit differences (True - False tokens)
        ld_before = (batch_logits_before[:, true_token] - batch_logits_before[:, false_token]).detach().cpu().numpy()
        ld_after = (batch_logits_after[:, true_token] - batch_logits_after[:, false_token]).detach().cpu().numpy()
        logit_diffs_before.extend(ld_before.tolist())
        logit_diffs_after.extend(ld_after.tolist())

        # KL divergence
        log_probs_before = torch.log_softmax(batch_logits_before, dim=-1)
        log_probs_after = torch.log_softmax(batch_logits_after, dim=-1)
        probs_before = torch.softmax(batch_logits_before, dim=-1)
        kl = (probs_before * (log_probs_before - log_probs_after)).sum(dim=-1).detach().cpu().numpy()
        kl_divs.extend(kl.tolist())

        del cache, logits_before, logits_after
        torch.cuda.empty_cache()

    return {
        'projections': np.array(projections),
        'logit_diff_before': np.array(logit_diffs_before),
        'logit_diff_after': np.array(logit_diffs_after),
        'logit_diff_change': np.array(logit_diffs_after) - np.array(logit_diffs_before),
        'kl_divergence': np.array(kl_divs),
        'labels': np.array(labels[:len(projections)])
    }

# ============================================================
# 5. Run experiments
# ============================================================

def prepare_dataset(name, df, max_samples=200):
    """Extract statements and labels from dataset."""
    statements = df['statement'].tolist()[:max_samples]
    labels = df['label'].tolist()[:max_samples]
    return statements, labels

# Experiment 1: Extract truth direction from cities at multiple layers
print("\n" + "="*60)
print("EXPERIMENT 1: Truth direction across datasets")
print("="*60)

# Use a subset for efficiency
cities_df = datasets["cities"]
true_cities = cities_df[cities_df['label'] == 1]['statement'].tolist()[:100]
false_cities = cities_df[cities_df['label'] == 0]['statement'].tolist()[:100]

# Extract truth direction at layers 4, 8, and 11 (early, mid, late)
test_layers = [4, 8, 11]
truth_directions = {}

for layer in test_layers:
    print(f"\nExtracting truth direction at layer {layer}...")
    direction = compute_mean_diff_direction(true_cities, false_cities, layer)
    truth_directions[layer] = direction
    print(f"  Direction norm (before normalization): {direction.norm():.4f}")

# Test intervention effects across datasets
print("\n\nTesting intervention effects across datasets...")
all_results = {}

for source_layer in test_layers:
    direction = truth_directions[source_layer]
    all_results[source_layer] = {}

    for ds_name in dataset_names:
        df = datasets[ds_name]
        statements, labels = prepare_dataset(ds_name, df)

        print(f"\n  Layer {source_layer} → {ds_name} ({len(statements)} samples)...")
        results = intervention_effect(statements, labels, direction, source_layer, alpha=4.0)
        all_results[source_layer][ds_name] = results

        # Quick summary
        mean_change = results['logit_diff_change'].mean()
        std_change = results['logit_diff_change'].std()
        mean_kl = results['kl_divergence'].mean()

        # Effect on true vs false statements
        true_mask = results['labels'] == 1
        false_mask = results['labels'] == 0
        if true_mask.any() and false_mask.any():
            change_true = results['logit_diff_change'][true_mask].mean()
            change_false = results['logit_diff_change'][false_mask].mean()
            print(f"    Mean logit diff change: {mean_change:.3f} ± {std_change:.3f}")
            print(f"    Change on TRUE stmts:  {change_true:.3f}")
            print(f"    Change on FALSE stmts: {change_false:.3f}")
            print(f"    Mean KL divergence:    {mean_kl:.3f}")
        else:
            print(f"    Mean logit diff change: {mean_change:.3f} ± {std_change:.3f}")
            print(f"    Mean KL divergence:    {mean_kl:.3f}")

# ============================================================
# Experiment 2: Layer-dependent effects of same direction
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT 2: Same direction, different layers of intervention")
print("="*60)

# Take the truth direction from layer 8, apply it at ALL layers
direction_l8 = truth_directions[8]
layer_sweep_results = {}

# Test on cities dataset
cities_stmts, cities_labels = prepare_dataset("cities", datasets["cities"])

for apply_layer in range(model.cfg.n_layers):
    print(f"  Applying layer-8 direction at layer {apply_layer}...")
    results = intervention_effect(cities_stmts, cities_labels, direction_l8, apply_layer, alpha=4.0)
    layer_sweep_results[apply_layer] = results

    mean_change = results['logit_diff_change'].mean()
    true_mask = results['labels'] == 1
    false_mask = results['labels'] == 0
    if true_mask.any() and false_mask.any():
        change_true = results['logit_diff_change'][true_mask].mean()
        change_false = results['logit_diff_change'][false_mask].mean()
        print(f"    Change: true={change_true:.3f}, false={change_false:.3f}, overall={mean_change:.3f}")

# ============================================================
# Experiment 3: Cross-dataset direction similarity
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT 3: Cross-dataset direction similarity")
print("="*60)

# Extract truth directions from EACH dataset individually
dataset_directions = {}
reference_layer = 8

for ds_name in ["cities", "neg_cities", "companies_true_false", "common_claim_true_false", "larger_than"]:
    df = datasets[ds_name]
    true_stmts = df[df['label'] == 1]['statement'].tolist()[:100]
    false_stmts = df[df['label'] == 0]['statement'].tolist()[:100]

    if len(true_stmts) > 10 and len(false_stmts) > 10:
        direction = compute_mean_diff_direction(true_stmts, false_stmts, reference_layer)
        dataset_directions[ds_name] = direction
        print(f"  Extracted direction from {ds_name}")

# Compute cosine similarities between all pairs
print("\nCosine similarities between truth directions:")
dir_names = list(dataset_directions.keys())
similarity_matrix = np.zeros((len(dir_names), len(dir_names)))

for i, name_i in enumerate(dir_names):
    for j, name_j in enumerate(dir_names):
        cos_sim = torch.dot(dataset_directions[name_i], dataset_directions[name_j]).item()
        similarity_matrix[i, j] = cos_sim
        if i < j:
            print(f"  {name_i} vs {name_j}: {cos_sim:.4f}")

# Now test: apply cities direction to other datasets, compare with their own direction
print("\nCross-application test: cities direction vs own direction")
for ds_name in ["neg_cities", "companies_true_false", "common_claim_true_false", "larger_than"]:
    if ds_name not in dataset_directions:
        continue
    df = datasets[ds_name]
    statements, labels = prepare_dataset(ds_name, df)

    # Effect of cities direction
    cities_effect = intervention_effect(statements, labels, dataset_directions["cities"], reference_layer, alpha=4.0)
    # Effect of own direction
    own_effect = intervention_effect(statements, labels, dataset_directions[ds_name], reference_layer, alpha=4.0)

    cities_mean = cities_effect['logit_diff_change'].mean()
    own_mean = own_effect['logit_diff_change'].mean()
    print(f"\n  {ds_name}:")
    print(f"    Cities direction effect: {cities_mean:.3f}")
    print(f"    Own direction effect:    {own_mean:.3f}")
    print(f"    Ratio: {cities_mean / (own_mean + 1e-8):.3f}")

# ============================================================
# Experiment 4: Context-dependent sign of intervention
# ============================================================

print("\n" + "="*60)
print("EXPERIMENT 4: Does truth direction push cities=true but neg_cities=false?")
print("="*60)

# The key test: cities direction on negated cities should have REVERSED effect
# because negated true statements should be labeled false
direction = truth_directions[8]

for ds_name in ["cities", "neg_cities"]:
    df = datasets[ds_name]
    statements, labels = prepare_dataset(ds_name, df)
    results = intervention_effect(statements, labels, direction, 8, alpha=4.0)

    true_mask = results['labels'] == 1
    false_mask = results['labels'] == 0

    print(f"\n  {ds_name}:")
    print(f"    True statements (label=1): projection mean={results['projections'][true_mask].mean():.3f}")
    print(f"    False statements (label=0): projection mean={results['projections'][false_mask].mean():.3f}")
    print(f"    Intervention on true stmts: logit_diff change={results['logit_diff_change'][true_mask].mean():.3f}")
    print(f"    Intervention on false stmts: logit_diff change={results['logit_diff_change'][false_mask].mean():.3f}")

# ============================================================
# Save results
# ============================================================

print("\n\nSaving results...")

# Convert numpy arrays to lists for JSON serialization
def serialize_results(results_dict):
    serialized = {}
    for key, val in results_dict.items():
        if isinstance(val, dict):
            serialized[str(key)] = serialize_results(val)
        elif isinstance(val, np.ndarray):
            serialized[str(key)] = val.tolist()
        else:
            serialized[str(key)] = val
    return serialized

with open(RESULTS_DIR / "experiment_results.json", 'w') as f:
    json.dump({
        'cross_dataset': serialize_results(all_results),
        'layer_sweep': serialize_results(layer_sweep_results),
        'similarity_matrix': similarity_matrix.tolist(),
        'similarity_names': dir_names,
    }, f, indent=2)

print("Results saved to results/experiment_results.json")

# ============================================================
# Generate visualizations
# ============================================================

print("\nGenerating visualizations...")

# Figure 1: Cross-dataset intervention effects
fig, axes = plt.subplots(1, len(test_layers), figsize=(5*len(test_layers), 5))
for idx, layer in enumerate(test_layers):
    ax = axes[idx]
    ds_names_plot = []
    means = []
    stds = []
    for ds_name in dataset_names:
        if ds_name in all_results[layer]:
            r = all_results[layer][ds_name]
            ds_names_plot.append(ds_name.replace('_true_false', '').replace('_', '\n'))
            means.append(r['logit_diff_change'].mean())
            stds.append(r['logit_diff_change'].std() / np.sqrt(len(r['logit_diff_change'])))

    colors = ['green' if m > 0 else 'red' for m in means]
    ax.bar(range(len(ds_names_plot)), means, yerr=stds, color=colors, alpha=0.7, capsize=3)
    ax.set_xticks(range(len(ds_names_plot)))
    ax.set_xticklabels(ds_names_plot, fontsize=8)
    ax.set_title(f'Truth direction from layer {layer}')
    ax.set_ylabel('Mean logit diff change')
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)

plt.suptitle('Effect of Cities Truth Direction Across Datasets', fontsize=14)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "cross_dataset_effects.png", dpi=150, bbox_inches='tight')
plt.close()

# Figure 2: Layer sweep
fig, ax = plt.subplots(figsize=(10, 5))
layers_list = sorted(layer_sweep_results.keys())
overall_means = [layer_sweep_results[l]['logit_diff_change'].mean() for l in layers_list]

# Split by true/false
true_means = []
false_means = []
for l in layers_list:
    r = layer_sweep_results[l]
    true_mask = r['labels'] == 1
    false_mask = r['labels'] == 0
    true_means.append(r['logit_diff_change'][true_mask].mean() if true_mask.any() else 0)
    false_means.append(r['logit_diff_change'][false_mask].mean() if false_mask.any() else 0)

ax.plot(layers_list, true_means, 'o-', label='True statements', color='green')
ax.plot(layers_list, false_means, 's-', label='False statements', color='red')
ax.plot(layers_list, overall_means, 'd-', label='Overall', color='blue', alpha=0.5)
ax.set_xlabel('Layer of intervention')
ax.set_ylabel('Mean logit diff change (True-False tokens)')
ax.set_title('Layer-8 Truth Direction Applied at Different Layers (cities dataset)')
ax.legend()
ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(layers_list)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "layer_sweep.png", dpi=150, bbox_inches='tight')
plt.close()

# Figure 3: Direction similarity heatmap
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(similarity_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(dir_names)))
ax.set_yticks(range(len(dir_names)))
short_names = [n.replace('_true_false', '').replace('_', '\n') for n in dir_names]
ax.set_xticklabels(short_names, fontsize=9)
ax.set_yticklabels(short_names, fontsize=9)
for i in range(len(dir_names)):
    for j in range(len(dir_names)):
        ax.text(j, i, f'{similarity_matrix[i,j]:.2f}', ha='center', va='center', fontsize=10)
plt.colorbar(im, label='Cosine similarity')
ax.set_title('Cosine Similarity Between Truth Directions\n(extracted from different datasets at layer 8)')
plt.tight_layout()
plt.savefig(FIGURES_DIR / "direction_similarity.png", dpi=150, bbox_inches='tight')
plt.close()

# Figure 4: Projection distributions for cities vs neg_cities
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for idx, ds_name in enumerate(["cities", "neg_cities"]):
    ax = axes[idx]
    r = all_results[8][ds_name]
    true_mask = r['labels'] == 1
    false_mask = r['labels'] == 0
    ax.hist(r['projections'][true_mask], bins=30, alpha=0.6, label='True (label=1)', color='green')
    ax.hist(r['projections'][false_mask], bins=30, alpha=0.6, label='False (label=0)', color='red')
    ax.set_xlabel('Projection onto truth direction')
    ax.set_ylabel('Count')
    ax.set_title(f'{ds_name}: Projections onto cities truth direction')
    ax.legend()

plt.tight_layout()
plt.savefig(FIGURES_DIR / "projection_distributions.png", dpi=150, bbox_inches='tight')
plt.close()

# Figure 5: Cities vs neg_cities intervention comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for idx, ds_name in enumerate(["cities", "neg_cities"]):
    ax = axes[idx]
    r = all_results[8][ds_name]
    true_mask = r['labels'] == 1
    false_mask = r['labels'] == 0
    ax.hist(r['logit_diff_change'][true_mask], bins=30, alpha=0.6, label='True (label=1)', color='green')
    ax.hist(r['logit_diff_change'][false_mask], bins=30, alpha=0.6, label='False (label=0)', color='red')
    ax.set_xlabel('Logit diff change after intervention')
    ax.set_ylabel('Count')
    ax.set_title(f'{ds_name}: Intervention effect')
    ax.legend()
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "intervention_cities_vs_neg.png", dpi=150, bbox_inches='tight')
plt.close()

print("\nAll visualizations saved to figures/")

# ============================================================
# Statistical analysis
# ============================================================

print("\n" + "="*60)
print("STATISTICAL ANALYSIS")
print("="*60)

# Test 1: Is the intervention effect different across datasets?
print("\n1. Cross-dataset effect comparison (layer 8):")
print("-" * 50)

reference_effects = all_results[8]["cities"]['logit_diff_change']
for ds_name in ["neg_cities", "companies_true_false", "common_claim_true_false", "larger_than"]:
    if ds_name in all_results[8]:
        target_effects = all_results[8][ds_name]['logit_diff_change']
        # Two-sample t-test (independent samples since different statements)
        t_stat, p_val = stats.ttest_ind(reference_effects, target_effects)
        effect_size = (reference_effects.mean() - target_effects.mean()) / np.sqrt(
            (reference_effects.std()**2 + target_effects.std()**2) / 2
        )
        print(f"\n  cities vs {ds_name}:")
        print(f"    cities mean: {reference_effects.mean():.3f} ± {reference_effects.std():.3f}")
        print(f"    {ds_name} mean: {target_effects.mean():.3f} ± {target_effects.std():.3f}")
        print(f"    t-statistic: {t_stat:.3f}, p-value: {p_val:.6f}")
        print(f"    Cohen's d: {effect_size:.3f}")
        print(f"    Significant (p<0.05): {'YES' if p_val < 0.05 else 'NO'}")

# Test 2: Does the direction have different effects on true vs false within each dataset?
print("\n\n2. Within-dataset true vs false effect (layer 8):")
print("-" * 50)

for ds_name in dataset_names:
    if ds_name not in all_results[8]:
        continue
    r = all_results[8][ds_name]
    true_mask = r['labels'] == 1
    false_mask = r['labels'] == 0
    if true_mask.any() and false_mask.any():
        true_effects = r['logit_diff_change'][true_mask]
        false_effects = r['logit_diff_change'][false_mask]
        t_stat, p_val = stats.ttest_ind(true_effects, false_effects)
        print(f"\n  {ds_name}:")
        print(f"    True stmts effect: {true_effects.mean():.3f} ± {true_effects.std():.3f}")
        print(f"    False stmts effect: {false_effects.mean():.3f} ± {false_effects.std():.3f}")
        print(f"    t={t_stat:.3f}, p={p_val:.6f}")

# Test 3: Layer-dependent effects
print("\n\n3. Layer-dependent effect analysis:")
print("-" * 50)

layer_effects = [layer_sweep_results[l]['logit_diff_change'].mean() for l in range(model.cfg.n_layers)]
print(f"  Effect range: [{min(layer_effects):.3f}, {max(layer_effects):.3f}]")
print(f"  Effect std across layers: {np.std(layer_effects):.3f}")

# Find sign changes
signs = np.sign(layer_effects)
sign_changes = np.sum(np.diff(signs) != 0)
print(f"  Sign changes: {sign_changes}")

# ANOVA across layers grouped into early/mid/late
early = [layer_sweep_results[l]['logit_diff_change'] for l in range(4)]
mid = [layer_sweep_results[l]['logit_diff_change'] for l in range(4, 8)]
late = [layer_sweep_results[l]['logit_diff_change'] for l in range(8, 12)]
early_flat = np.concatenate(early)
mid_flat = np.concatenate(mid)
late_flat = np.concatenate(late)
f_stat, p_val = stats.f_oneway(early_flat, mid_flat, late_flat)
print(f"  ANOVA (early vs mid vs late): F={f_stat:.3f}, p={p_val:.6f}")

print("\n" + "="*60)
print("EXPERIMENTS COMPLETE")
print("="*60)
