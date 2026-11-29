# Binary Classifier Validation

A small, dependency-light toolkit for validating a binary classifier's performance overall and across subgroups, with 95% confidence intervals on each metric.

> **Independence requirement:** `y_true`, `y_pred`, `y_prob`, and `subgroup` must come from a held-out test/validation set that was **not** used to train or tune the model. That independence is what makes the resulting metrics valid evidence of real-world performance — this is the core claim the notebook is meant to demonstrate.

## What it computes

For the overall dataset and for each subgroup:

- **Sensitivity** (recall), **specificity**, **precision** — each with a 95% Wilson score interval.
- **F1** — point estimate only (not a simple proportion, so no Wilson CI; a revl interval would need bootstrapping).
- **AUC** — with a Wilson-style interval, treating AUC as the probability that a random positive scores higher than a random negative, over all positive/negative pairs. This is a simplifying approximation (it ignores correlation between pairs), not an exact method like DeLong's — noted in the code where it's computed.

Results are returned as a nested dict: `{"overall": {...}, "subgroups": {group_value: {...}, ...}}`, and can be rendered as a grouped bar chart with CI error bars via `plot_results`.

## Repo contents

| File | Purpose |
|---|---|
| `validate_classifier.py` | The module: `wilson_ci`, `compute_metrics`, `validate_binary_classifier`, `plot_results`. |
| `generate_synthetic_data.py` | Generates the synthetic example data (stand-in for a real held-out test set). |
| `data/synthetic_test_data.csv` | Synthetic `y_true`, `y_pred`, `y_prob`, `subgroup` columns produced by the script above. |
| `validate_classifier_demo.ipynb` | Self-contained, sectioned notebook (intro, data dictionary, module, configuration, data checks, metrics, results table, plot, observations). |
| `requirements.txt` | Python dependencies. |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Usage

Open and run `validate_classifier_demo.ipynb` top to bottom — it doesn't need `validate_classifier.py` on disk since the module is pasted directly into Section 3.

### Naming your own subgroups

The subgroup category is not hardcoded — it's just whatever column you point at:

- In `validate_classifier_demo.ipynb`, the **Configuration** section (Section 4) has `SUBGROUP_COLUMN = "sex"` along with `DATA_PATH` and `METRICS_TO_SHOW`. Change `SUBGROUP_COLUMN` to the name of your own subgroup column (e.g. `"age_group"`, `"site"`, `"ethnicity"`) — no other cell needs to change.
- In `generate_synthetic_data.py`, edit `SUBGROUP_COL` and `SUBGROUP_VALUES` at the top of the file (e.g. `SUBGROUP_COL = "age_group"`, `SUBGROUP_VALUES = ["Under 65", "65 and over"]`), then rerun it to regenerate the CSV with your chosen category and labels.

To use with your own real data, either:
- replace `data/synthetic_test_data.csv` with a CSV containing `y_true`, `y_pred`, `y_prob`, and a subgroup column named to match `SUBGROUP_COLUMN`, or
- `import validate_classifier` in your own script and call `validate_binary_classifier(y_true, y_pred, y_prob, subgroup_labels)` directly, passing any array of subgroup names you like.

To regenerate the synthetic dataset:

```bash
python generate_synthetic_data.py
```
