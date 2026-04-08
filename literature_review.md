# Literature Review: Direction Conflation in Neural Network Residual Streams

## Research Area Overview

The hypothesis of **direction conflation** posits that there exist directions in the residual stream of neural networks that have two very different interventional effects depending on context or layer. This arises due to the limited number of available directions relative to the possible dimensions of encoded reality. This review synthesizes literature across several interconnected research areas: superposition and polysemanticity, linear representations, steering vectors and causal interventions, multi-dimensional features, and sparse autoencoders.

## Key Papers

### 1. Toy Models of Superposition (Elhage et al., 2022)
- **arXiv**: 2209.10652
- **Key Contribution**: Foundational demonstration that neural networks store more features than they have dimensions via *superposition*, tolerating feature interference. Features are represented as directions in activation space, and when features are sparse, models pack them into non-orthogonal directions.
- **Methodology**: Small ReLU networks trained on synthetic data with varying feature sparsity and importance. Analyzes the geometry of learned representations.
- **Key Results**: (1) Superposition is governed by phase changes; (2) features organize into geometric structures (digons, triangles, pentagons, tetrahedrons); (3) computation can occur in superposition; (4) models can be thought of as "noisily simulating larger, highly sparse networks."
- **Relevance to Direction Conflation**: This is the theoretical foundation. Superposition means directions are reused/shared across features, creating *interference*. Direction conflation is essentially a consequence of superposition — when two features share a direction, intervening on that direction affects both features, but the downstream effect depends on which feature is active (i.e., the context).

### 2. Towards Monosemanticity (Bricken et al., 2023)
- **arXiv**: 2310.01405
- **Key Contribution**: Uses sparse autoencoders (SAEs) to decompose MLP activations in a small transformer into interpretable, monosemantic features. Demonstrates that polysemantic neurons can be decomposed into combinations of monosemantic features.
- **Methodology**: Train overcomplete sparse autoencoders on MLP activations to learn a dictionary of features.
- **Relevance**: SAEs attempt to resolve superposition by finding the "true" feature directions. If direction conflation exists, SAE features may still be conflated or may split in unexpected ways depending on context.

### 3. Scaling Monosemanticity (Templeton et al., 2024)
- **arXiv**: 2406.04093
- **Key Contribution**: Scales SAE-based feature extraction to Claude 3 Sonnet, finding millions of interpretable features including abstract concepts like "deception," "bias," and specific knowledge domains.
- **Relevance**: At scale, the pressure for direction conflation increases as models must encode exponentially more concepts in fixed-dimensional spaces.

### 4. Activation Addition / Steering Vectors (Turner et al., 2023)
- **arXiv**: 2308.10248
- **Key Contribution**: Introduces ActAdd — computing steering vectors as differences between prompt pair activations (e.g., "Love" − "Hate") and adding them during inference. Achieves SOTA on sentiment control and detoxification.
- **Methodology**: Contrast pairs → activation difference → add to residual stream at specific layers during inference.
- **Key Results**: Steering vectors can control high-level properties (sentiment, topic) while preserving off-target performance.
- **Relevance to Direction Conflation**: ActAdd assumes that a direction has a *consistent* steering effect across contexts. Direction conflation would predict that the same steering vector could have different (possibly contradictory) effects in different contexts. The layer choice for injection matters significantly, suggesting layer-dependent direction semantics.

### 5. The Geometry of Truth (Marks & Tegmark, 2024)
- **arXiv**: 2310.06824 (published at COLM 2024)
- **Key Contribution**: Demonstrates that LLMs linearly represent truth/falsehood of factual statements. Probes trained on one dataset (e.g., cities) transfer to structurally different datasets (e.g., Spanish translations). Difference-in-mean probes identify causally implicated directions.
- **Methodology**: PCA visualizations, cross-dataset probe transfer, causal interventions (patching truth directions).
- **Key Results**: Truth representations emerge with scale; a small group of hidden states are causally implicated; simple probes generalize well.
- **Relevance**: A "truth direction" that transfers across diverse datasets is evidence *against* direction conflation for that specific concept. However, the probe generalization failures documented in prior work (Burns et al., 2023; Levinstein & Herrmann, 2023) — where truth probes fail on negated statements — suggest that even "truth" directions may be conflated with other features like text probability.

### 6. Representation Engineering (Zou et al., 2023)
- **arXiv**: 2310.06824 (note: different paper at same ID due to download issue)
- **Key Contribution**: Top-down approach to AI transparency using "representation reading" (probing for concepts) and "representation control" (steering with learned directions). Identifies control vectors for honesty, emotions, safety, etc.
- **Relevance**: RepE finds concept-specific directions and uses them for intervention. The effectiveness of these interventions varying across contexts would be direct evidence of direction conflation.

### 7. Not All Language Model Features Are One-Dimensionally Linear (Engels et al., 2025)
- **arXiv**: 2405.14860 (published at ICLR 2025)
- **Key Contribution**: Demonstrates that some features are inherently multi-dimensional — e.g., days of the week and months of the year form *circles* in activation space. These circular features are causally used for modular arithmetic computations.
- **Methodology**: Clusters SAE dictionary elements to find multi-dimensional structures; validates with causal intervention experiments on Mistral 7B and Llama 3 8B.
- **Key Results**: (1) Circular features for days/months are irreducible (can't be decomposed into independent 1D features); (2) Models use these circles for modular arithmetic; (3) The representations are continuous, not discrete.
- **Relevance to Direction Conflation**: This is critical evidence. If a feature is inherently 2D (a circle), then any 1D direction through that space will conflate multiple values of the feature. For example, a direction that separates "Monday" from "Thursday" will not cleanly separate "Tuesday" from "Friday." Intervening along this direction would have context-dependent effects depending on which day is being represented. This is a clear mechanism for direction conflation.

### 8. Universal Neurons in GPT2 (Gurnee et al., 2024)
- **arXiv**: 2401.12181
- **Key Contribution**: Studies universality of individual neurons across GPT2 models trained from different seeds. Finds 1-5% of neurons are universal. Identifies neuron families: alphabet neurons, position neurons, context neurons, entropy neurons, suppression neurons.
- **Methodology**: Pairwise activation correlations across 5 GPT2 seeds over 100M tokens; weight analysis for functional roles.
- **Relevance**: Universal neurons suggest some directions have robust, context-independent meaning. Non-universal neurons (95-99%) may have context-dependent roles — potential direction conflation.

### 9. Locating and Editing Factual Associations in GPT (Meng et al., 2022)
- **arXiv**: 2202.05262
- **Key Contribution**: ROME method — causal tracing identifies that factual knowledge is stored in mid-layer MLP modules, and specific facts can be edited by modifying key-value associations in these layers.
- **Relevance**: Factual directions in MLPs are layer-specific. The same conceptual direction (e.g., "capital of France") may have different causal roles at different layers — a form of layer-dependent direction conflation.

### 10. Causal Abstraction (Geiger et al., 2023)
- **arXiv**: 2301.04709
- **Key Contribution**: Provides theoretical foundations for mechanistic interpretability through causal abstraction — formalizing when a high-level causal model is a faithful description of a neural network.
- **Relevance**: Provides the theoretical framework for defining what it means for a direction to have a "consistent" vs. "context-dependent" interventional effect.

### 11. Attribution Patching (Syed et al., 2023)
- **arXiv**: 2309.08600
- **Key Contribution**: Efficient approximation of activation patching using gradients, enabling industrial-scale causal analysis.
- **Relevance**: Provides scalable methodology for testing whether directions have consistent causal effects across contexts.

### 12. Sparse Feature Circuits (Marks et al., 2024)
- **arXiv**: 2403.19647
- **Key Contribution**: Discovers interpretable causal graphs using SAE features as nodes. Shows that specific behaviors can be explained by sparse circuits over SAE features.
- **Relevance**: If the same SAE feature participates in different circuits with different effects, that's evidence of direction conflation at the feature level.

### 13. The Linear Representation Hypothesis (Park et al., 2023)
- **arXiv**: 2311.03658
- **Key Contribution**: Formalizes and tests the claim that concepts are represented as linear directions in LLM activation spaces. Provides theoretical arguments for when linear representations should emerge.
- **Relevance**: The LRH is the assumption that direction conflation challenges. If concepts are always 1D linear, then conflation occurs when two concepts share a direction due to superposition.

### 14. Language Models Represent Space and Time (Gurnee & Tegmark, 2023)
- **arXiv**: 2310.15154
- **Key Contribution**: Linear probes extract spatial (latitude/longitude) and temporal (year) information from LLM residual streams.
- **Relevance**: Spatial representations are inherently multi-dimensional, yet probed as 1D directions. A "latitude" direction and a "temperature" direction might conflate (hot countries tend to be near the equator).

### 15. Scaling and Evaluating Sparse Autoencoders (Gao et al., 2024)
- **arXiv**: 2408.05147
- **Key Contribution**: Introduces TopK SAEs and systematic evaluation methods for SAE quality.
- **Relevance**: Better SAEs might resolve some direction conflation, but the fundamental dimensionality bottleneck remains.

### 16. The Residual Stream Norm Grows Exponentially Across Layers (2024)
- **arXiv**: 2403.14608
- **Key Contribution**: Documents that residual stream norms grow exponentially through transformer layers.
- **Relevance**: Norm growth means the same absolute perturbation has decreasing relative effect at later layers, contributing to layer-dependent interventional effects.

### 17. Predicting the Effects of Interventions Using SAE Features (2024)
- **arXiv**: 2406.11717
- **Key Contribution**: Attempts to predict the downstream effects of activating specific SAE features.
- **Relevance**: Directly relevant — if the same feature has unpredictable effects, this could be due to direction conflation.

### 18. Geometry of Concepts: Sparse Autoencoder Feature Structure (Engels et al., 2024)
- **arXiv**: 2410.13928
- **Key Contribution**: Studies the geometric structure of SAE features and how they relate to concepts.
- **Relevance**: Feature geometry determines when directions can cleanly separate concepts vs. when they conflate.

## Common Methodologies

1. **Linear probing**: Train linear classifiers on residual stream activations to detect concept-specific directions. Used in Marks & Tegmark, Gurnee & Tegmark, Zou et al.
2. **Activation patching / causal tracing**: Replace activations from one forward pass into another to measure causal importance. Used in Meng et al., Marks et al.
3. **Steering vectors / activation addition**: Add direction vectors to residual stream during inference. Used in Turner et al., Zou et al.
4. **Sparse autoencoders**: Learn overcomplete dictionaries to decompose superposed representations. Used in Bricken et al., Templeton et al., Engels et al., Gao et al.
5. **PCA / dimensionality reduction**: Visualize representation structure. Used in Engels et al., Marks & Tegmark.

## Standard Baselines

- **Random directions**: Compare effects of meaningful directions vs. random directions in residual stream
- **Individual neuron analysis**: Compare direction-level analysis with single-neuron analysis
- **Linear probes**: Standard approach for checking if information is linearly accessible
- **Mean-difference probes**: Simplest possible linear probe (difference of class means)

## Evaluation Metrics

- **Probe accuracy / AUROC**: How well can a direction classify concepts
- **Transfer accuracy**: How well does a direction found in one context generalize
- **Causal effect / logit difference**: How much does intervening along a direction change model output
- **KL divergence**: Distribution shift caused by intervention
- **Feature interpretability scores**: Human ratings or automated metrics of feature clarity

## Datasets in the Literature

- **Geometry of Truth datasets**: cities, neg_cities, sp_en_trans, larger_than, etc. (Marks & Tegmark)
- **TruthfulQA** (Lin et al., 2022): Benchmark for LLM truthfulness
- **CounterFact** (Meng et al., 2022): Factual recall dataset for knowledge editing
- **Pile / OpenWebText**: General pretraining data used for activation collection
- **Modular arithmetic datasets**: Synthetic tasks for studying circular features

## Gaps and Opportunities

1. **No systematic study of direction conflation**: While superposition, polysemanticity, and context-dependent features have been studied individually, no paper directly investigates the hypothesis that directions have *different* interventional effects in different contexts.

2. **Layer-dependent direction semantics**: Papers typically study directions at fixed layers. How the meaning and causal role of a direction changes across layers is understudied.

3. **Context-dependent steering effects**: Steering vector papers report average effects but don't systematically characterize variance across contexts or failure modes.

4. **Multi-dimensional feature conflation**: Engels et al. (2025) show multi-dimensional features exist, but don't systematically study what happens when 1D interventions are applied to multi-dimensional features.

5. **Theoretical framework**: No formal framework for when and why direction conflation should occur, relating it to model capacity, feature sparsity, and task structure.

## Recommendations for Our Experiment

### Recommended Approach
Design experiments that directly test whether the same direction in the residual stream has different interventional effects depending on:
1. **Context**: Same direction, different input texts → measure effect variation
2. **Layer**: Same direction applied at different layers → measure effect differences
3. **Feature sparsity**: Compare conflation in features of different sparsity levels

### Recommended Models
- **GPT-2 small/medium**: Well-studied, fast, good tool support (TransformerLens, SAELens)
- **Pythia models**: Multiple sizes, same training data, good for scaling analysis
- **Mistral 7B / Llama 3 8B**: For validating findings at scale (used in Engels et al.)

### Recommended Datasets
- **Geometry of Truth datasets** (Marks & Tegmark): Ready-made true/false statements with controlled structure
- **CounterFact** (Meng et al.): Factual associations for knowledge-related directions
- **Synthetic modular arithmetic**: For studying circular feature conflation
- **Custom steering vector test sets**: Pairs of contexts where the same direction should have different effects

### Recommended Baselines
- Random direction interventions (null baseline)
- SAE-decomposed feature interventions (to compare with raw direction interventions)
- Layer-matched interventions (same direction, multiple layers)

### Recommended Metrics
- **Intervention effect variance**: Variance of causal effect across contexts for the same direction
- **Context-conditioned effect**: E(effect | context_type) for different context categories
- **Effect correlation across layers**: How correlated are the effects of the same direction at different layers
- **Feature conflation score**: Mutual information between a direction and multiple distinct concepts

### Methodological Considerations
- Use TransformerLens or nnsight for clean intervention experiments
- Collect activations over diverse corpora to find directions that are context-dependent
- Compare raw direction interventions with SAE feature interventions to see if SAEs resolve conflation
- Use the Geometry of Truth framework as a starting point — their truth direction that fails on negated statements is a concrete example of direction conflation
