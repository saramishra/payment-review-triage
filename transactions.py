import numpy as np
import pandas as pd


ID = "TransactionID"
TIME = "TransactionDT"
TARGET = "isFraud"
DAY = "review_day"
DAY_SECONDS = 86_400
SIX_HOURS = 21_600
ULB_COMPONENTS = tuple(f"V{i}" for i in range(1, 29))
NUMERIC = (
    "TransactionAmt", "dist1", "dist2",
    *(f"C{i}" for i in range(1, 15)),
    *(f"D{i}" for i in range(1, 16)),
)
CATEGORICAL = (
    "ProductCD", *(f"card{i}" for i in range(1, 7)), "addr1", "addr2",
    "P_emaildomain", "R_emaildomain", *(f"M{i}" for i in range(1, 10)),
)


def read_transactions(source, *, labeled=False, features=None, layout="ieee"):
    if layout == "ulb":
        expected = {"Time", "Amount", *ULB_COMPONENTS}
        if labeled:
            expected.add("Class")
        raw = pd.read_csv(source, usecols=lambda column: column in expected)
        if missing := expected.difference(raw.columns):
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}.")
        if labeled:
            raw = raw.drop_duplicates()
        frame = raw.rename(columns={"Time": TIME, "Amount": "TransactionAmt", "Class": TARGET}).copy()
        frame[ID] = np.arange(1, len(frame) + 1)
        return validate_transactions(frame, labeled=labeled, window_seconds=SIX_HOURS)

    required = [ID, TIME, *(features or ())]
    if labeled:
        required.extend([TARGET, "TransactionAmt"])
    allowed = set(required if features is not None else (*required, *NUMERIC, *CATEGORICAL))
    frame = pd.read_csv(source, usecols=lambda column: column in allowed,
                        dtype={column: "string" for column in CATEGORICAL})
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}.")
    return validate_transactions(frame, labeled=labeled, window_seconds=DAY_SECONDS)


def validate_transactions(frame, *, labeled, window_seconds):
    if frame.empty:
        raise ValueError("The CSV has no transactions.")
    for column in (ID, TIME):
        values = pd.to_numeric(frame[column], errors="coerce")
        if not (values.notna() & (values >= 0) & (values < 2**53) & (values % 1 == 0)).all():
            raise ValueError(f"{column} must contain nonnegative whole numbers below 2^53.")
        frame[column] = values.astype("int64")
    if frame[ID].duplicated().any():
        raise ValueError("TransactionID must be unique within the CSV.")
    for column in (set((*NUMERIC, *ULB_COMPONENTS)) & set(frame.columns)):
        values = pd.to_numeric(frame[column], errors="coerce")
        if (frame[column].notna() & (~np.isfinite(values) | (values.abs() > np.finfo(np.float32).max))).any():
            raise ValueError(f"{column} must contain finite numbers or blank cells.")
        frame[column] = values.astype("float32")
    if labeled and not frame[TARGET].isin([0, 1]).all():
        raise ValueError("isFraud must contain only 0 and 1.")
    frame[DAY] = frame[TIME] // window_seconds
    return frame


def chronological_splits(frame, *, min_windows=10):
    days = np.sort(frame[DAY].unique())
    if len(days) < min_windows:
        raise ValueError(f"Training requires at least {min_windows} distinct review windows.")
    groups = np.split(days, [int(0.6 * len(days)), int(0.8 * len(days))])
    splits = {}
    for name, group in zip(("train", "validation", "test"), groups, strict=True):
        part = frame.loc[frame[DAY].isin(group)].sort_values([TIME, ID]).reset_index(drop=True)
        if part[TARGET].nunique() != 2:
            raise ValueError(f"The {name} window must contain both label classes.")
        splits[name] = part
    return splits


def fit_preprocessing(frame):
    numeric = {}
    categories = {}
    for column in (*NUMERIC, *ULB_COMPONENTS):
        if column in frame and frame[column].notna().any():
            values = frame[column].dropna().astype("float64")
            scale = float(values.std(ddof=0))
            numeric[column] = {"median": float(values.median()), "scale": scale or 1.0}
    for column in CATEGORICAL:
        if column in frame:
            counts = frame[column].value_counts()
            frequent = sorted(counts[counts >= 10].index.tolist())
            if frequent:
                categories[column] = {value: index for index, value in enumerate(frequent, start=2)}
    if not numeric:
        raise ValueError("Training requires at least one populated numeric feature.")
    return {"numeric": numeric, "categories": categories}


def transform(frame, schema):
    numeric = frame[list(schema["numeric"])].astype("float64")
    medians = pd.Series({key: value["median"] for key, value in schema["numeric"].items()})
    scales = pd.Series({key: value["scale"] for key, value in schema["numeric"].items()})
    standardized = numeric.fillna(medians).sub(medians).div(scales).clip(-20, 20)
    neural = {"numeric": np.concatenate([standardized, numeric.isna()], axis=1).astype("float32")}
    tree = numeric.astype("float32")
    for index, (column, vocabulary) in enumerate(schema["categories"].items()):
        values = frame[column]
        # 0 is missing, 1 is rare or unseen, and the remaining codes are learned from training.
        codes = values.map(vocabulary).fillna(1).where(values.notna(), 0).to_numpy(dtype="int32")
        tree[column] = codes
        neural[f"category_{index}"] = codes.reshape(-1, 1)
    return tree, neural


