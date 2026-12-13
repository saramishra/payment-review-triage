import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from transactions import DAY, ID, TARGET


def rank_transactions(frame, scores):
    if np.shape(scores) != (len(frame),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per transaction.")
    ranked = frame.assign(fraud_score=scores).sort_values(
        [DAY, "fraud_score", ID], ascending=[True, False, True]
    ).reset_index(drop=True)
    ranked["review_rank"] = ranked.groupby(DAY, sort=False).cumcount() + 1
    return ranked


def review_metrics(ranked, budget):
    reviewed = ranked.loc[ranked["review_rank"] <= budget]
    caught = int(reviewed[TARGET].sum())
    total = int(ranked[TARGET].sum())
    return {
        "daily_budget": budget,
        "reviews": len(reviewed),
        "fraud_caught": caught,
        "fraud_total": total,
        "precision_at_budget": caught / len(reviewed),
        "recall_at_budget": caught / total,
    }


def evaluate(frame, scores, budget):
    ranked = rank_transactions(frame[[ID, DAY, TARGET]], scores)
    summary = {"average_precision": float(average_precision_score(frame[TARGET], scores)),
               **review_metrics(ranked, budget)}
    curves = [review_metrics(ranked, size) for size in sorted({10, 25, 50, 100, 150, 200, 300, budget})]
    return summary, pd.DataFrame(curves)
