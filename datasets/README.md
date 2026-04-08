# Datasets for Direction Conflation Research

This directory contains datasets for studying direction conflation in neural network residual streams.

## Dataset 1: Geometry of Truth (Marks & Tegmark, 2024)

### Overview
- **Source**: https://github.com/saprmarks/geometry-of-truth
- **Size**: ~23K total statements across 11 datasets
- **Format**: CSV
- **Task**: True/false classification of factual statements
- **License**: MIT

### Datasets
| File | Rows | Description |
|------|------|-------------|
| cities.csv | 1496 | "The city of [city] is in [country]." |
| neg_cities.csv | 1496 | Negations with "not" |
| sp_en_trans.csv | 354 | "The Spanish word '[word]' means '[English word]'." |
| neg_sp_en_trans.csv | 354 | Negations with "not" |
| larger_than.csv | 1980 | "x is larger than y." |
| smaller_than.csv | 1980 | "x is smaller than y." |
| cities_cities_conj.csv | 1498 | Conjunctions with "and" |
| cities_cities_disj.csv | 1498 | Disjunctions with "or" |
| companies_true_false.csv | 1200 | Claims about companies |
| common_claim_true_false.csv | 4450 | Various claims |
| likely.csv | 9674 | Nonfactual text with likely/unlikely tokens |

### Why This Dataset
The truth direction that transfers across `cities` and `sp_en_trans` but may fail on `neg_cities` is a concrete example of potential direction conflation — the "truth direction" may actually be conflated with a "text probability" direction.

### Loading
```python
import pandas as pd
df = pd.read_csv("datasets/geometry_of_truth/cities.csv")
```

## Dataset 2: CounterFact (Meng et al., 2022)

### Overview
- **Source**: https://rome.baulab.info/data/dsets/counterfact.json
- **Size**: 21,919 factual association entries
- **Format**: JSON
- **Task**: Factual knowledge editing and probing

### Download Instructions
```bash
curl -o datasets/counterfact.json https://rome.baulab.info/data/dsets/counterfact.json
```

### Loading
```python
import json
with open("datasets/counterfact.json") as f:
    data = json.load(f)
```

### Notes
- Large file (~44MB), excluded from git
- Each entry contains: prompt template, target, paraphrase prompts, neighborhood prompts

## Dataset 3: Modular Arithmetic (Synthetic)

### Overview
- **Source**: Generated for this project
- **Size**: 49 day addition + 48 month addition examples
- **Format**: JSON
- **Task**: Testing circular feature conflation

### Files
- `modular_arithmetic/day_addition.json`: "If today is Monday, then 3 days from now it will be Thursday"
- `modular_arithmetic/month_addition.json`: Similar for months
- `modular_arithmetic/conflation_test_pairs.json`: Pairs designed to test specific conflation hypotheses

### Why This Dataset
Days of the week form circular (2D) features in GPT-2 and Mistral 7B (Engels et al., 2025). A 1D direction through this circle conflates different days — intervening along it has context-dependent effects depending on which day is currently represented.

## Dataset 4: Pile/OpenWebText (via HuggingFace)

### Overview
- **Source**: HuggingFace (`monology/pile-uncopyrighted` or `openwebtext`)
- **Size**: Large (download subset as needed)
- **Task**: General activation collection for finding directions

### Download Instructions
```python
from datasets import load_dataset
dataset = load_dataset("stas/openwebtext-10k")  # Small subset for quick experiments
```

### Notes
- Not downloaded locally — use HuggingFace streaming
- Used for collecting activations over diverse text to find context-dependent directions
