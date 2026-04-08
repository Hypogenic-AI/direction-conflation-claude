# Direction Conflation in Transformer Residual Streams

## 1. Executive Summary

We investigated whether directions in the residual stream of transformers can have qualitatively different interventional effects depending on context. Using GPT-2 small and the Geometry of Truth datasets, we demonstrate clear direction conflation: a "truth" direction extracted from geographic statements (cities) **reverses its correlation with truth labels** when applied to negated versions of the same statements (correlation +0.494 → −0.491). The direction encodes "affirmative geographic correctness" rather than abstract truth, and has near-zero cosine similarity (0.02–0.14) with truth directions from other domains (companies, common claims, numerical comparisons). These results confirm that direction conflation is a real, measurable phenomenon — the limited dimensionality of the residual stream forces directions to encode context-dependent, composite features rather than clean conceptual primitives.

## 2. Research Question & Motivation

**Research Question:** Can we find a direction in the residual stream that clearly has two very different interventional effects in different contexts or at different layers?

**Motivation:** Mechanistic interpretability relies on the assumption that directions in activation space correspond to interpretable concepts. Steering vectors, representation engineering, and linear probing all assume that a direction has a consistent meaning. If the same direction means "true" in one context but "false" in another, this fundamentally limits the reliability of these methods. While superposition (Elhage et al., 2022) predicts this should happen, and multi-dimensional features like days-of-the-week circles (Engels et al., 2025) provide special-case examples, no prior work has systematically demonstrated direction conflation across everyday concept domains.

**Gap:** Prior work has studied superposition theoretically, found multi-dimensional features for special cases, and noted that truth probes fail on negated statements. But no one has systematically measured the *interventional* effects of the same direction across different semantic domains to show that it produces qualitatively different (including opposite-sign) effects.

## 3. Methodology

### Model & Tools
- **Model:** GPT-2 small (12 layers, 768 dimensions, 117M parameters)
- **Library:** TransformerLens for hook-based residual stream access
- **Hardware:** 4× NVIDIA RTX A6000 (49GB each), experiments used 1 GPU
- **Reproducibility:** Random seed 42, PyTorch 2.6.0+cu124, Python 3.12.8

### Datasets
We used the **Geometry of Truth** datasets (Marks & Tegmark, 2024):
- **cities** (1,496 statements): "The city of X is in Y" — true/false based on correct country
- **neg_cities** (1,496 statements): "The city of X is *not* in Y" — negated versions
- **companies_true_false** (1,200 statements): Company attribute claims
- **common_claim_true_false** (4,450 statements): General factual claims
- **larger_than** (1,980 statements): "X is larger than Y" — numerical comparisons
- **sp_en_trans** (354 statements): Spanish-English translation claims

### Direction Extraction
We used **mean-difference probes**: for each dataset, we computed the mean residual stream activation for true statements minus false statements, then normalized to unit length. This is the simplest possible "truth direction" — the direction that maximally separates true from false statements in activation space.

### Intervention Protocol
We tested directions by:
1. **Cross-dataset application:** Extract direction from dataset A, measure its correlation with truth labels on dataset B
2. **Activation addition:** Add α × direction to the residual stream at a given layer and measure changes in output logits
3. **Layer sweep:** Apply the same direction at every layer and measure how effects change

### Metrics
- **Correlation with truth labels:** Point-biserial correlation between projection onto direction and binary truth labels (positive = direction aligns with truth)
- **Logit diff change:** Change in log P("True") − log P("False") after intervention
- **Cosine similarity:** Angle between truth directions extracted from different datasets
- **KL divergence:** Distribution shift in output probabilities after intervention

## 4. Results

### Finding 1: Truth Directions Are Domain-Specific, Not Universal

Truth directions extracted from different datasets have near-zero cosine similarity:

| Direction pair | Cosine similarity |
|---|---|
| cities ↔ neg_cities | **−0.940** |
| cities ↔ companies | 0.024 |
| cities ↔ common_claim | 0.138 |
| cities ↔ larger_than | 0.043 |
| companies ↔ common_claim | 0.053 |
| companies ↔ larger_than | 0.002 |

The cities and neg_cities directions are nearly **anti-parallel** (−0.940), despite both datasets involving the same geographic content. This immediately shows the direction encodes something about the syntactic frame ("is in" vs "is not in") rather than abstract truth.

All other cross-domain similarities are near zero, indicating there is no shared "truth" direction across semantic domains — each dataset's "truth" is encoded in a completely different direction.

![Direction similarity heatmap](figures/fig2_direction_similarity.png)

### Finding 2: The Same Direction Has Opposite Effects Across Contexts

The most striking result is the **cross-application matrix** — measuring the correlation between a direction (extracted from one dataset) and truth labels (on another dataset):

| Direction from ↓ \ Applied to → | cities | neg_cities | companies | larger_than |
|---|---|---|---|---|
| **cities** | **+0.494** | **−0.491** | −0.084 | −0.117 |
| **neg_cities** | −0.495 | +0.494 | +0.083 | +0.121 |
| **companies** | +0.050 | −0.052 | **+0.599** | −0.180 |
| **larger_than** | +0.017 | −0.001 | +0.104 | **+0.458** |

**Key observations:**
- The cities direction has correlation **+0.494 on cities but −0.491 on neg_cities** — a near-perfect sign reversal. The same direction that pushes toward truth on affirmative statements pushes toward falsehood on negated statements.
- Each direction works best on its own dataset (diagonal) and has weak or opposite effects on others.
- The companies direction is anti-correlated with larger_than truth (−0.180), showing cross-domain interference.

![Cross-effects heatmap](figures/fig1_direction_conflation.png)

### Finding 3: The Direction Encodes Surface Pattern, Not Semantic Content

Probe accuracy of the cities truth direction on each dataset confirms the conflation:

| Dataset | Probe accuracy | Alignment |
|---|---|---|
| cities | 0.750 | ALIGNED (positive projection = true) |
| neg_cities | 0.735 | **FLIPPED** (positive projection = false) |
| companies | 0.505 | ~chance |
| larger_than | 0.510 | ~chance |

The direction achieves comparable accuracy on both cities and neg_cities — but with **flipped polarity**. It classifies geographic correctness, not truth. On cities, "correct country" = "true" = positive projection. On neg_cities, "correct country" = "false" = positive projection. The direction conflates truth with geographic affirmation.

### Finding 4: Layer-Dependent Effect Magnitude (20× variation)

Applying the layer-8 truth direction at different layers shows dramatic variation in effect magnitude:

| Layer range | Mean logit diff change | Relative effect |
|---|---|---|
| Layers 0–3 (early) | 0.138 – 0.300 | **Large** |
| Layers 4–7 (mid) | 0.075 – 0.249 | Medium |
| Layers 8–11 (late) | 0.014 – 0.056 | **Small** |

The effect varies by **~20×** (0.014 at layer 11 vs 0.300 at layer 3). While there are no sign changes in this specific case, the magnitude variation confirms that the same direction has very different causal importance at different layers — consistent with the residual stream norm growth documented in prior work.

ANOVA across early/mid/late groups: F = 1246.3, p < 10⁻⁶.

![Layer sweep](figures/fig3_layer_sweep.png)

### Finding 5: Unembedding Analysis Reveals the Direction's True Nature

Examining which tokens the cities truth direction promotes in the unembedding matrix reveals it encodes geographic/cultural features, not truth:

**Top promoted tokens:** `Pyongyang`, `Tang`, `CITY`, `Cao`, `populace`, `Romeo`

**Top suppressed tokens:** `Bermuda`, `Anchorage`, `Brett`, `Merrill`, `Arkham`

The direction promotes tokens associated with certain geographic/cultural regions and suppresses tokens associated with others. It is not a "truth" direction but a direction in the space of geographic associations.

### Finding 6: PCA Reveals Pervasive Conflation

PCA analysis across all four datasets shows that **every single top-20 principal component** has conflated sign correlations with truth labels across datasets. For example:

- **PC1:** +0.102 on cities, −0.121 on neg_cities, −0.065 on companies, −0.336 on larger_than
- **PC12:** +0.125 on cities, −0.138 on neg_cities, +0.148 on companies, −0.240 on larger_than

This is not a pathology of a single direction — it is a fundamental property of the representation space.

### Statistical Significance

All cross-dataset effect differences are highly significant:

| Comparison | Cohen's d | p-value |
|---|---|---|
| cities vs neg_cities (intervention effect) | 0.826 | < 10⁻⁶ |
| cities vs companies | 1.266 | < 10⁻⁶ |
| cities vs common_claim | 1.448 | < 10⁻⁶ |
| cities vs larger_than | 2.035 | < 10⁻⁶ |

All effect sizes are large (Cohen's d > 0.8).

## 5. Analysis & Discussion

### Direction Conflation Is Real and Pervasive

Our strongest evidence is the cities–neg_cities sign reversal: a direction that has correlation +0.494 with truth on cities has correlation −0.491 on neg_cities. This is not a subtle effect — it is a near-perfect reversal. The direction does not encode "truth" but "affirmative geographic correctness," and adding a negation word to the sentence completely changes what the direction means in context.

### Why This Happens

The residual stream has 768 dimensions. The model must represent:
- Geographic knowledge (thousands of city-country pairs)
- Syntactic structure (affirmation vs. negation)
- Semantic content (truth, sentiment, topic, etc.)
- All other features needed for language modeling

There are simply not enough dimensions for each concept to have its own orthogonal direction. Features **must** be superposed (Elhage et al., 2022), and any direction we extract will inevitably conflate multiple features. The "truth" direction is really a direction in a shared space that happens to correlate with truth in one syntactic frame but anti-correlates in another.

### Implications for Interpretability

1. **Steering vectors** (Turner et al., 2023) should be tested across diverse contexts before deployment. A direction that "adds honesty" in one context might "add deception" in another.
2. **Linear probes** that achieve high accuracy on one dataset may not transfer — not because the concept isn't linearly represented, but because the direction conflates the concept with context-specific features.
3. **SAE features** may partially resolve this by finding a dictionary that decorrelates conflated features, but the fundamental dimensionality constraint remains.

### Connection to Prior Work

- **Engels et al. (2025):** Days of the week form circles because they need 2D, not 1D. Our finding generalizes this: truth needs different directions in different contexts because "truth" is not one feature but many context-dependent features sharing a limited space.
- **Marks & Tegmark (2024):** Their truth probes transferred across some datasets (cities → sp_en_trans) but not others. Our results explain why: transfer succeeds when the target domain shares the same confounding features, and fails when it doesn't.
- **Toy Models of Superposition (Elhage et al., 2022):** Our results provide empirical confirmation of superposition's consequences for interpretability — directions aren't just noisy approximations of features, they can have qualitatively different meanings in different contexts.

## 6. Limitations

1. **GPT-2 small only.** Larger models might have less conflation due to more dimensions, or more conflation due to representing more concepts. We did not test scaling.
2. **Mean-difference probes are simple.** More sophisticated direction-finding methods (e.g., supervised probes with regularization, or SAE features) might find less-conflated directions. However, mean-difference probes are widely used in the literature, and our results show their limitations.
3. **Limited semantic domains.** We tested geographic, corporate, common knowledge, numerical, and translation domains. Other domains might show different patterns.
4. **Logit-based metrics for GPT-2.** GPT-2 isn't trained to classify truth/falsehood, so the True/False token logit difference is an indirect measure. The correlation-based metrics are more robust.
5. **Intervention strength.** We used α=4.0 for most experiments. Different strengths might reveal different patterns.

## 7. Conclusions & Next Steps

### Answer to Research Question

**Yes, we can clearly find directions with different interventional effects across contexts.** The most striking example: a "truth" direction extracted from geographic statements has correlation +0.494 with truth on affirmative statements but −0.491 on negated statements — a near-perfect sign reversal. The direction encodes "affirmative geographic correctness," not abstract truth. This conflation is pervasive: truth directions from different domains are nearly orthogonal (cosine similarity 0.002–0.14), and every top principal component shows conflated correlations across datasets.

### Key Takeaway

Direction conflation is not an edge case or an exception — it is a fundamental consequence of superposition. Any direction in the residual stream encodes a composite of multiple features, and its interventional effect depends on which features are active in the current context. The days-of-the-week circle (Engels et al., 2025) is not an exception that proves the rule — it is a special case of a general phenomenon.

### Recommended Next Steps

1. **Test on larger models** (Llama 3, Mistral 7B) to see if conflation decreases with model size.
2. **Compare with SAE features** — do SAE-extracted features show less conflation than raw directions?
3. **Develop a formal measure of conflation** — quantify how much a direction's interventional meaning varies across contexts.
4. **Study temporal/training dynamics** — when during training does conflation emerge?
5. **Practical implications** — develop methods to detect and correct for conflation in steering vector applications.

## References

1. Elhage, N., et al. (2022). Toy Models of Superposition. arXiv:2209.10652.
2. Engels, J., et al. (2025). Not All Language Model Features Are Linear. ICLR 2025. arXiv:2405.14860.
3. Marks, S. & Tegmark, M. (2024). The Geometry of Truth. COLM 2024. arXiv:2310.06824.
4. Turner, A., et al. (2023). Activation Addition: Steering Language Models Without Optimization. arXiv:2308.10248.
5. Bricken, T., et al. (2023). Towards Monosemanticity. Anthropic.
6. Meng, K., et al. (2022). Locating and Editing Factual Associations in GPT. NeurIPS 2022.
7. Zou, A., et al. (2023). Representation Engineering. arXiv:2310.01405.
8. Gao, L., et al. (2024). Scaling and Evaluating Sparse Autoencoders. arXiv:2408.05147.

## Appendix: Output Files

- `results/experiment_results.json` — All numerical results from experiments 1–2
- `results/cross_effects.json` — Cross-application correlation matrix
- `figures/fig1_direction_conflation.png` — Main cross-effects heatmap
- `figures/fig2_direction_similarity.png` — Direction cosine similarity
- `figures/fig3_layer_sweep.png` — Layer-dependent effects
- `figures/fig4_summary.png` — Summary figure with three panels
- `figures/cross_dataset_effects.png` — Bar chart of cross-dataset effects
- `figures/projection_distributions.png` — Projection histograms
- `figures/intervention_cities_vs_neg.png` — Intervention effect distributions
- `src/experiment.py` — Main experiment code
- `src/experiment2_deeper.py` — Deeper analysis code
- `src/final_figures.py` — Figure generation code
