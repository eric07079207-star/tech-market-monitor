"""Paired historical diagnostics, never a model promotion criterion."""
import pandas as pd


def paired_comparison(incumbent, challenger):
    keys = ["symbol", "date", "target_date"]
    required = keys + ["label", "predicted_label"]
    if not all(set(required).issubset(frame.columns) for frame in (incumbent, challenger)):
        return {"status": "missing_comparison_columns"}
    frames = []
    for frame in (incumbent, challenger):
        frame = frame[required].copy()
        for column in ["date", "target_date"]:
            frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
        frame = frame.dropna()
        if frame.duplicated(keys).any():
            return {"status": "duplicate_keys"}
        frames.append(frame)
    joined = frames[0].merge(frames[1], on=keys, suffixes=("_old", "_new"), validate="one_to_one")
    if joined.empty:
        return {"status": "no_common_samples"}
    if not joined.label_old.eq(joined.label_new).all():
        return {"status": "conflicting_labels"}
    old = joined.predicted_label_old.eq(joined.label_old).mean()
    new = joined.predicted_label_new.eq(joined.label_old).mean()
    return {
        "status": "paired_retrospective_not_fresh_oos",
        "rows": len(joined), "signal_dates": joined.date.nunique(),
        "incumbent_accuracy": float(old), "challenger_accuracy": float(new),
        "accuracy_difference": float(new - old),
        "challenger_up_rate": float(joined.predicted_label_new.mean()),
        "always_up_accuracy": float(joined.label_old.mean()),
        "always_down_accuracy": float(1 - joined.label_old.mean()),
    }
