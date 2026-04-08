# Mechanistic Interpretability Research Code

Reference implementations and toolkits cloned for direction conflation research.
All repositories are shallow clones (--depth 1). Dependencies are NOT installed.

---

## 1. TransformerLens

- **URL:** https://github.com/TransformerLensOrg/TransformerLens.git
- **Purpose:** Core mechanistic interpretability library for GPT-2 style language models. Loads 50+ open-source models and exposes all internal activations via hook points. Supports caching, editing, removing, and replacing activations during forward passes.
- **Key files/entry points:**
  - `transformer_lens/HookedTransformer.py` -- Main model wrapper class; use `HookedTransformer.from_pretrained()` to load models
  - `transformer_lens/hook_points.py` -- Hook point infrastructure for intercepting activations
  - `transformer_lens/ActivationCache.py` -- Cache object returned by `run_with_cache()`
  - `transformer_lens/patching.py` -- Activation patching utilities
  - `transformer_lens/components/` -- Individual transformer component implementations (attention, MLP, etc.)
  - `transformer_lens/SVDInterpreter.py` -- SVD-based interpretation of weight matrices
- **Relevance to direction conflation:** Primary tool for extracting model activations at every layer and component. Essential for probing whether a single "truth direction" or "sentiment direction" actually conflates multiple independent features. Use `run_with_cache()` to collect residual stream activations for linear probe analysis.

---

## 2. SAELens

- **URL:** https://github.com/jbloomAus/SAELens.git
- **Purpose:** Train and analyze sparse autoencoders (SAEs) on transformer activations. SAEs decompose dense activation vectors into sparse, interpretable features, providing a finer-grained decomposition than single linear probes.
- **Key files/entry points:**
  - `sae_lens/saes/` -- SAE model definitions and architectures
  - `sae_lens/training/` -- Training loops and configuration for SAE training
  - `sae_lens/analysis/` -- Tools for analyzing trained SAEs
  - `sae_lens/cache_activations_runner.py` -- Cache model activations for SAE training
  - `sae_lens/config.py` -- Configuration classes
  - `tutorials/` -- Jupyter notebooks for loading pre-trained SAEs, training new ones, and logit lens analysis
- **Relevance to direction conflation:** Directly tests the conflation hypothesis. If a single "direction" found by a linear probe actually encodes multiple concepts, an SAE should decompose it into multiple distinct sparse features. Comparing SAE features against probe directions can reveal whether probes conflate semantically distinct phenomena.

---

## 3. Geometry of Truth

- **URL:** https://github.com/saprmarks/geometry-of-truth.git
- **Purpose:** Investigates emergent linear structure in LLM representations of true/false statements. Demonstrates that truth has a linear "direction" in activation space that generalizes across datasets. Associated paper: "The Geometry of Truth" (Marks & Tegmark, 2023).
- **Key files/entry points:**
  - `generate_acts.py` -- Generate and cache model activations for true/false datasets
  - `probes.py` -- Linear probe definitions (mass-mean, logistic regression, CCS)
  - `generalization.ipynb` -- Train probes on one dataset, test generalization to another
  - `interventions.py` -- Causal intervention experiments (adding/subtracting truth direction)
  - `dataexplorer.ipynb` -- Visualizations of truth direction structure
  - `patching.py` / `patching.ipynb` -- Activation patching experiments
  - `datasets/` -- True/false statement datasets (cities, companies, etc.)
- **Relevance to direction conflation:** This is a primary subject of the conflation analysis. The paper claims a single linear "truth direction" generalizes across datasets. Direction conflation research asks: does this direction actually encode truth per se, or does it conflate truth with correlated features like familiarity, frequency, or semantic category? The probe and intervention code here is the baseline to test against.

---

## 4. nnsight

- **URL:** https://github.com/ndif-team/nnsight.git
- **Purpose:** Python library for interpreting and intervening on deep learning model internals using a deferred execution tracing system. Supports accessing, modifying, and computing gradients of activations at any layer. Works with any PyTorch model locally or remotely via NDIF infrastructure.
- **Key files/entry points:**
  - `src/nnsight/modeling/base.py` -- `NNsight` base wrapper class
  - `src/nnsight/modeling/language.py` -- `LanguageModel` class for HuggingFace models
  - `src/nnsight/intervention/envoy.py` -- Core Envoy module wrapper
  - `src/nnsight/intervention/interleaver.py` -- Execution interleaving engine
  - `NNsight_Walkthrough.ipynb` -- Main tutorial notebook
- **Relevance to direction conflation:** Provides a clean API for activation patching and causal interventions. Useful for testing whether removing or modifying a proposed "conflated direction" has the expected causal effect on model behavior, or whether the effect decomposes into multiple independent components.

---

## 5. pyvene

- **URL:** https://github.com/stanfordnlp/pyvene.git
- **Purpose:** Library for causal interventions on PyTorch model internals. Interventions are first-class objects that can be composed, serialized, and shared. Supports arbitrary intervention types (activation replacement, addition, rotation) on any model architecture.
- **Key files/entry points:**
  - `pyvene/__init__.py` -- Main entry point; `import pyvene as pv`
  - `pyvene/models/` -- Intervention-aware model wrappers
  - `pyvene/analyses/` -- Analysis tools for intervention results
  - `pyvene/data_generators/` -- Synthetic data generators for controlled experiments
- **Relevance to direction conflation:** Enables systematic causal intervention experiments. Can test whether steering along a single "direction" produces effects attributable to one concept or multiple conflated concepts. Supports interchange interventions (swapping activations between inputs) which are key for testing whether directions encode single vs. multiple features.

---

## 6. Representation Engineering

- **URL:** https://github.com/andyzoujm/representation-engineering.git
- **Purpose:** Official code for "Representation Engineering: A Top-Down Approach to AI Transparency" (Zou et al., 2023). Implements RepReading (reading off concepts from representations) and RepControl (steering model behavior by adding/subtracting direction vectors). Covers truthfulness, fairness, harmlessness, emotions, and more.
- **Key files/entry points:**
  - `repe/rep_readers.py` -- RepReading: extract concept directions from model representations
  - `repe/rep_reading_pipeline.py` -- HuggingFace pipeline for reading representations
  - `repe/rep_control_pipeline.py` -- HuggingFace pipeline for controlling representations
  - `repe/rep_control_reading_vec.py` -- Reading vector computation for control
  - `repe/rep_control_contrast_vec.py` -- Contrastive vector computation
  - `examples/honesty/` -- Honesty/truthfulness direction experiments
  - `examples/primary_emotions/` -- Emotion direction experiments
  - `examples/memorization/` -- Memorization detection experiments
- **Relevance to direction conflation:** A primary target for conflation analysis. RepE extracts single direction vectors for high-level concepts (honesty, harmlessness, emotions). The conflation hypothesis asks whether these directions genuinely isolate single concepts or inadvertently capture correlated features. For instance, does the "honesty direction" also encode confidence, fluency, or stylistic features? The RepReading code provides the baseline direction extraction to decompose and test.

---

## Cross-Cutting Usage Notes

- **TransformerLens + SAELens** integrate closely: SAELens can hook into TransformerLens models via `HookedSAETransformer`.
- **nnsight + pyvene** are alternative intervention frameworks; nnsight uses deferred tracing while pyvene uses explicit intervention objects.
- **geometry-of-truth + representation-engineering** both extract linear directions from activations; the conflation question applies to both.
- For direction conflation experiments, a typical workflow would be:
  1. Extract activations using TransformerLens or nnsight
  2. Find "directions" using probes (geometry-of-truth) or RepReading (representation-engineering)
  3. Decompose directions using SAEs (SAELens)
  4. Test causal effects of directions using interventions (nnsight or pyvene)
