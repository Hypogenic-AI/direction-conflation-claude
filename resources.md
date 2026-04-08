# Resources Catalog

## Summary
This document catalogs all resources gathered for the Direction Conflation research project. The hypothesis is that directions in neural network residual streams can have different interventional effects depending on context or layer, due to limited dimensionality relative to encoded concepts.

## Papers
Total papers downloaded: 26

| Title | Authors | Year | File | Key Relevance |
|-------|---------|------|------|---------------|
| Toy Models of Superposition | Elhage et al. | 2022 | papers/2209.10652_*.pdf | Foundation: superposition causes direction sharing |
| Towards Monosemanticity | Bricken et al. | 2023 | papers/2310.01405_*.pdf | SAEs decompose polysemantic neurons |
| Scaling Monosemanticity | Templeton et al. | 2024 | papers/2406.04093_*.pdf | SAEs at scale |
| Activation Addition | Turner et al. | 2023 | papers/2308.10248_*.pdf | Steering vectors assume consistent direction effects |
| Geometry of Truth | Marks & Tegmark | 2024 | papers/2310.06824_*.pdf | Truth directions with cross-dataset transfer |
| Not All Features Linear | Engels et al. | 2025 | papers/2405.14860_*.pdf | Multi-D circular features that 1D conflates |
| ROME | Meng et al. | 2022 | papers/2202.05262_*.pdf | Layer-specific factual directions |
| Causal Abstraction | Geiger et al. | 2023 | papers/2301.04709_*.pdf | Theoretical framework for interventions |
| Universal Neurons | Gurnee et al. | 2024 | papers/2401.12181_*.pdf | 1-5% neurons universal; rest context-dependent |
| Linear Representation Hypothesis | Park et al. | 2023 | papers/2311.03658_*.pdf | Formalizes linearity assumption |
| Space and Time | Gurnee & Tegmark | 2023 | papers/2310.15154_*.pdf | Multi-D spatial features as 1D probes |
| Attribution Patching | Syed et al. | 2023 | papers/2309.08600_*.pdf | Scalable causal methods |
| Sparse Feature Circuits | Marks et al. | 2024 | papers/2403.19647_*.pdf | SAE features in circuits |
| Scaling SAEs | Gao et al. | 2024 | papers/2408.05147_*.pdf | TopK SAEs |
| Residual Stream Norm | Various | 2024 | papers/2403.14608_*.pdf | Norm growth across layers |
| + 11 additional papers | Various | 2022-2025 | papers/*.pdf | Supporting literature |

See papers/README.md for detailed descriptions.

## Datasets
Total datasets downloaded: 4 (with sub-datasets)

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| Geometry of Truth | Marks & Tegmark | 11 files, ~23K statements | True/false classification | datasets/geometry_of_truth/ | Key for testing truth direction conflation |
| CounterFact | Meng et al. | 21,919 entries | Factual knowledge | datasets/counterfact.json | 44MB, git-excluded |
| Modular Arithmetic | Generated | 97 examples | Day/month addition | datasets/modular_arithmetic/ | For circular feature conflation |
| OpenWebText (remote) | HuggingFace | Large | Activation collection | Use HuggingFace streaming | Not downloaded locally |

See datasets/README.md for detailed descriptions and download instructions.

## Code Repositories
Total repositories cloned: 6

| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| TransformerLens | github.com/TransformerLensOrg/TransformerLens | Primary interpretability toolkit | code/TransformerLens/ |
| SAELens | github.com/jbloomAus/SAELens | Sparse autoencoder training & analysis | code/SAELens/ |
| geometry-of-truth | github.com/saprmarks/geometry-of-truth | Truth direction probing code | code/geometry-of-truth/ |
| nnsight | github.com/ndif-team/nnsight | Neural network intervention library | code/nnsight/ |
| pyvene | github.com/stanfordnlp/pyvene | Causal intervention framework | code/pyvene/ |
| representation-engineering | github.com/andyzoujm/representation-engineering | RepE control vectors | code/representation-engineering/ |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
1. Used Semantic Scholar API for initial paper discovery (20 papers from superposition/interpretability queries)
2. Curated 19 additional key papers from domain knowledge of the mechanistic interpretability field
3. Searched arXiv API for supplementary papers (rate-limited, relied primarily on curated list)
4. Downloaded all 26 papers from arXiv PDF endpoints

### Selection Criteria
Papers were selected based on:
- Direct relevance to direction-level representations and interventions in transformers
- Foundation papers on superposition and polysemanticity
- Methods papers for causal interventions (activation patching, steering vectors)
- Papers showing context-dependent or multi-dimensional features
- Evaluation methodologies for SAE features and linear probes

### Challenges Encountered
- Semantic Scholar API rate limiting (429 errors) after first query batch
- arXiv API also rate-limited
- Some arXiv IDs mapped to different papers than expected (2310.06816 → embedding inversion, 2312.03812 → histopathology)
- wget not available, used Python requests for downloads

### Gaps and Workarounds
- Could not find papers explicitly studying "direction conflation" — this appears to be a novel framing
- The closest existing work is on multi-dimensional features (Engels et al.) and context-dependent probes
- Supplemented with domain knowledge to curate the most relevant papers

## Recommendations for Experiment Design

### Primary Experiment: Context-Dependent Direction Effects
1. **Find directions**: Use linear probes or mean-difference to find concept directions (truth, sentiment, geography) in GPT-2/Pythia
2. **Intervene across contexts**: Apply the same directional intervention in diverse contexts
3. **Measure effect variance**: If a direction truly represents one concept, its interventional effect should be consistent; high variance = conflation
4. **Compare with SAE features**: Do SAE features have more consistent effects than raw directions?

### Primary Dataset(s)
- **Geometry of Truth** for truth direction conflation (cities vs neg_cities)
- **Modular arithmetic** for circular feature conflation
- **OpenWebText subset** for activation collection

### Baseline Methods
- Random direction interventions
- Individual neuron interventions
- SAE feature interventions (should be less conflated)

### Evaluation Metrics
- Effect variance across contexts (lower = less conflation)
- Effect correlation across layers (higher = more consistent)
- Classification of intervention effects by context type

### Code to Adapt/Reuse
- **TransformerLens**: Hook-based activation access, perfect for residual stream interventions
- **SAELens**: Pre-trained SAEs for GPT-2 and other models
- **geometry-of-truth**: Probing and intervention code for truth directions
- **nnsight/pyvene**: Alternative intervention frameworks
