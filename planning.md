# Research Plan: Direction Conflation in Transformer Residual Streams

## Motivation & Novelty Assessment

### Why This Research Matters
Mechanistic interpretability relies on the assumption that directions in activation space correspond to interpretable concepts. If the same direction has fundamentally different interventional effects depending on context or layer, this undermines a core assumption of steering vectors, representation engineering, and linear probing. Understanding direction conflation is essential for building reliable interpretability tools.

### Gap in Existing Work
While superposition (Elhage et al., 2022), multi-dimensional features (Engels et al., 2025), and context-dependent probes have been studied individually, **no paper systematically demonstrates that a single direction produces qualitatively different interventional effects across contexts**. The closest work — Engels et al. on circular features for days of the week — is acknowledged by the research question submitter as an "exception that proves the rule." We need clear, non-trivial examples.

### Our Novel Contribution
We directly test whether directions found via standard methods (mean-difference probes) have context-dependent interventional effects. We measure this across (1) different semantic domains, (2) different layers, and (3) different syntactic structures. This provides the first systematic evidence for or against direction conflation as a general phenomenon.

### Experiment Justification
- **Experiment 1 (Truth direction across domains)**: The "truth" direction from cities should work on cities but may conflate with geographic knowledge. Testing on companies, common claims, and larger_than reveals if the direction captures "truth" or "geographic correctness."
- **Experiment 2 (Layer-dependent effects)**: The same direction applied at different layers should have different effects if direction meaning is layer-dependent.
- **Experiment 3 (Negation conflation)**: Truth direction on negated vs. non-negated statements — the direction should flip or fail on negated statements if it conflates truth with surface patterns.

## Research Question
Can we find directions in the residual stream of a transformer that have clearly different interventional effects depending on context or layer?

## Hypothesis Decomposition
1. A "truth" direction extracted from one dataset (cities) will have inconsistent causal effects when applied to structurally different datasets (negated cities, companies, larger_than).
2. The same direction applied at different layers will produce qualitatively different effects on model outputs.
3. Directions found via mean-difference probes will conflate multiple concepts that happen to correlate in the training distribution.

## Proposed Methodology

### Approach
Use GPT-2 small with TransformerLens. Extract directions via mean-difference probes on Geometry of Truth datasets. Apply directional interventions (activation addition) across different contexts and layers. Measure changes in model output (logit differences, next-token probabilities, KL divergence).

### Experimental Steps
1. Load GPT-2 small, collect residual stream activations on all Geometry of Truth datasets
2. Compute mean-difference "truth" directions from cities dataset at each layer
3. Apply truth direction interventions across all other datasets, measuring effect on model outputs
4. Vary the layer of intervention to test layer-dependent effects
5. Compare intervention effects across contexts using statistical tests
6. Visualize effect patterns to identify clear conflation examples

### Baselines
- Random direction interventions (same norm)
- Directions extracted from each dataset individually (non-transferred baselines)

### Evaluation Metrics
- Logit difference on true/false completions before/after intervention
- KL divergence of output distribution before/after intervention
- Effect sign consistency (does the direction always push toward "true"?)
- Effect magnitude variance across contexts

### Statistical Analysis Plan
- Paired t-tests for within-context intervention effects
- ANOVA for cross-context effect differences
- Cohen's d for effect sizes
- Bootstrap confidence intervals

## Expected Outcomes
- The truth direction from cities will have strong effects on cities/neg_cities but weak or reversed effects on common_claim/larger_than (evidence FOR conflation)
- Layer-dependent effects will show qualitative changes (direction promotes truth at some layers, inhibits at others)
- If conflation is NOT found, this would suggest the linear representation hypothesis is more robust than expected

## Timeline
- Phase 1-2: Setup & data loading (done)
- Phase 3: Implementation (~60 min)
- Phase 4: Experiments (~60 min)
- Phase 5: Analysis (~30 min)
- Phase 6: Documentation (~20 min)

## Potential Challenges
- GPT-2 small may not have strong enough truth representations for clear effects
- Intervention effects may be noisy, requiring many samples
- The "right" layer for intervention is dataset-dependent

## Success Criteria
- Find at least one direction where the intervention effect clearly differs (sign or magnitude >2x) across contexts
- Statistical significance (p < 0.05) for cross-context effect differences
- Clear visualizations showing the conflation phenomenon
