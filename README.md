# Direction Conflation in Transformer Residual Streams

Investigating whether the same direction in a transformer's residual stream can have qualitatively different interventional effects depending on context — demonstrating that "truth directions" are actually context-dependent composite features.

## Key Findings

- **Sign reversal across contexts:** A "truth" direction from geographic statements has correlation +0.494 with truth on affirmative statements but **-0.491 on negated statements** — the direction encodes "affirmative geographic correctness," not abstract truth.
- **Domain-specific directions:** Truth directions from different domains (cities, companies, numbers) have near-zero cosine similarity (0.002-0.14), showing there is no universal truth direction.
- **Pervasive conflation:** Every top-20 principal component of the activation space shows conflated (opposite-sign) correlations with truth labels across datasets.
- **20x layer variation:** The same direction has dramatically different causal effect magnitude depending on which layer it's applied at (0.014 to 0.300).

## How to Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
uv pip install transformer-lens pandas numpy matplotlib scipy scikit-learn tqdm jaxtyping einops

# Run experiments
python src/experiment.py        # Main experiments (cross-dataset, layer sweep)
python src/experiment2_deeper.py # Deeper analysis (projections, PCA, cross-effects)
python src/final_figures.py     # Generate publication figures
```

Requires GPU. Tested on NVIDIA RTX A6000.

## Project Structure

```
├── REPORT.md                    # Full research report with results
├── planning.md                  # Research plan
├── literature_review.md         # Literature review
├── src/
│   ├── experiment.py            # Main experiment (cross-dataset, layer sweep)
│   ├── experiment2_deeper.py    # Deeper analysis (projections, PCA, cross-effects)
│   └── final_figures.py         # Publication-quality figures
├── results/                     # JSON results files
├── figures/                     # Generated visualizations
├── datasets/geometry_of_truth/  # Geometry of Truth datasets
└── papers/                      # Downloaded reference papers
```

See [REPORT.md](REPORT.md) for full methodology, results, and discussion.
