"""
Generates a synthetic held-out test set for the validate_classifier demo.

This stands in for a real held-out test set: data that was never used to
train or tune the model. Run this once to (re)create data/synthetic_test_data.csv.
"""

import numpy as np
import pandas as pd

OUTPUT_PATH = "data/synthetic_test_data.csv"

# Enter your own subgroup category name and its values here, e.g.
#   subgroup_col="age_group", subgroup_values=["Under 65", "65 and over"]
SUBGROUP_COL = "sex"
SUBGROUP_VALUES = ["Male", "Female"]


def make_synthetic_test_set(n=300, seed=42, subgroup_col=SUBGROUP_COL, subgroup_values=SUBGROUP_VALUES):
    rng = np.random.default_rng(seed)

    y_true = rng.integers(0, 2, n)
    y_prob = np.clip(y_true * 0.5 + rng.normal(0.4, 0.25, n), 0, 1)
    y_pred = (y_prob >= 0.5).astype(int)
    subgroup = rng.choice(subgroup_values, size=n)

    return pd.DataFrame(
        {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob, subgroup_col: subgroup}
    )


if __name__ == "__main__":
    df = make_synthetic_test_set()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH} (subgroup column: '{SUBGROUP_COL}')")
