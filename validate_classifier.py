"""
Simple validation toolkit for a binary classifier, with subgroup breakdown.

IMPORTANT: y_true, y_pred, y_prob, and subgroup_labels must come from a
held-out test/validation set that was NOT used to train or tune the model.
Validity of these metrics as evidence of real-world performance depends on
that independence.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt

Z_95 = 1.96  # z-score for a 95% confidence interval

# Colorblind-safe qualitative palette (Okabe-Ito), cycled across groups.
GROUP_COLORS = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#D55E00",  # vermillion
    "#CC79A7",  # pink
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]


def wilson_ci(successes, n, z=Z_95):
    """95% Wilson score interval for a proportion successes/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return ((center - margin) / denom, (center + margin) / denom)


def _auc_ci(y_true, y_prob):
    """AUC with a Wilson-style CI, treating AUC as P(pos score > neg score)
    over all positive/negative pairs. This ignores pair correlation, so it's
    an approximation rather than an exact method (e.g. DeLong), but it's
    simple and gives a reasonable interval for quick validation checks."""
    y_true = np.asarray(y_true)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return {"value": np.nan, "ci": (np.nan, np.nan)}
    auc = roc_auc_score(y_true, y_prob)
    successes = auc * n_pos * n_neg
    ci = wilson_ci(successes, n_pos * n_neg)
    return {"value": auc, "ci": ci}


def compute_metrics(y_true, y_pred, y_prob):
    """Sensitivity, specificity, precision, F1, and AUC for one dataset.

    Each metric is returned as {"value": ..., "ci": (low, high)}, with
    Wilson 95% CIs for the proportion-based metrics. F1 has ci=None since
    it isn't a simple proportion (a real CI would need bootstrapping).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else np.nan
    )

    return {
        "n": len(y_true),
        "sensitivity": {"value": sensitivity, "ci": wilson_ci(tp, tp + fn)},
        "specificity": {"value": specificity, "ci": wilson_ci(tn, tn + fp)},
        "precision": {"value": precision, "ci": wilson_ci(tp, tp + fp)},
        "f1": {"value": f1, "ci": None},
        "auc": _auc_ci(y_true, y_prob),
    }


def validate_binary_classifier(y_true, y_pred, y_prob, subgroup_labels=None):
    """Validate a binary classifier overall and per subgroup.

    y_true, y_pred, y_prob, subgroup_labels must all come from a held-out
    test set independent of model training/tuning.

    Returns {"overall": {...}, "subgroups": {group_value: {...}, ...}}.
    """
    results = {"overall": compute_metrics(y_true, y_pred, y_prob), "subgroups": {}}

    if subgroup_labels is not None:
        subgroup_labels = np.asarray(subgroup_labels)
        for group in np.unique(subgroup_labels):
            mask = subgroup_labels == group
            results["subgroups"][group] = compute_metrics(
                np.asarray(y_true)[mask], np.asarray(y_pred)[mask], np.asarray(y_prob)[mask]
            )

    return results


def plot_results(results, metrics=("sensitivity", "specificity", "precision", "f1", "auc"), colors=GROUP_COLORS):
    """Grouped bar chart of metrics for 'overall' plus each subgroup, with
    95% CI error bars where available. Colors cycle through a colorblind-safe
    palette so groups stay distinguishable."""
    groups = ["overall"] + list(results["subgroups"].keys())
    x = np.arange(len(metrics))
    width = 0.8 / len(groups)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, group in enumerate(groups):
        data = results["overall"] if group == "overall" else results["subgroups"][group]
        values = [data[m]["value"] for m in metrics]
        errors = [
            (data[m]["value"] - data[m]["ci"][0], data[m]["ci"][1] - data[m]["value"])
            if data[m]["ci"] is not None
            else (0, 0)
            for m in metrics
        ]
        lo = [e[0] for e in errors]
        hi = [e[1] for e in errors]
        ax.bar(
            x + i * width,
            values,
            width,
            label=str(group),
            yerr=[lo, hi],
            capsize=3,
            color=colors[i % len(colors)],
        )

    ax.set_xticks(x + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Metric value, 0-1 scale (95% CI)")
    ax.set_title("Classifier performance: overall vs. subgroups")
    ax.legend(title="Group")
    fig.tight_layout()
    return fig
