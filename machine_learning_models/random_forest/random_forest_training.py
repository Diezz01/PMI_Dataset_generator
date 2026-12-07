"""Train a random forest to estimate the postmortem interval (PMI) in hours.

Run python random_forest_training.py from src/models.
Each CSV row represents an independent case.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline, FeatureUnion


DATASET_PATH = Path(__file__).resolve().parents[2] / "output" / "pmi_dataset.csv"
OUTPUT_DIR = DATASET_PATH.parent / "random_forest"

TARGET = "pmi_hours"
THERMAL_FEATURES = [
    "body_mass_kg",
    "rectal_temp_C",
    "ambient_temp_C",
    "cf",
]
BIOCHEMICAL_FEATURES = [
    "potassium_mmol/L",
    "hypoxantine_mmol/L",
    "albumin",
    "urea",
    "ammonium",
]
FEATURES = THERMAL_FEATURES + BIOCHEMICAL_FEATURES
SIGNAL_FEATURES = ["rectal_temp_C", *BIOCHEMICAL_FEATURES]

# Use the same feature subsets for masking and evaluation.
SCENARIOS = {
    "All available inputs": FEATURES,
    "Thermal features": THERMAL_FEATURES,
    "Biochemical features": BIOCHEMICAL_FEATURES,
    "Rectal temperature only": ["rectal_temp_C"],
    "Potassium only": ["potassium_mmol/L"],
    "Hypoxanthine only": ["hypoxantine_mmol/L"],
    "Albumin only": ["albumin"],
    "Urea only": ["urea"],
    "Ammonium only": ["ammonium"],
}
MASKING_PROFILES = [cols for cols in SCENARIOS.values() if cols != FEATURES]

KEEP_PROBABILITY = 0.5
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_SPLITS = 5
N_ESTIMATORS = 100
MIN_SAMPLES_LEAF = 3

# Enable this only after selecting the models for the final comparison.
EVALUATE_TEST = False


def prepare_dataset(df):
    required = [TARGET, *THERMAL_FEATURES, *BIOCHEMICAL_FEATURES[:-2],
                "u_amm_type", "u_amm_value"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    df = df.copy()
    kind = df["u_amm_type"].astype("string").str.strip().str.lower()
    value = pd.to_numeric(df["u_amm_value"], errors="raise")
    invalid = kind.notna() & ~kind.isin(["urea", "ammonium"])
    if invalid.any() or (kind.notna() != value.notna()).any():
        raise ValueError("Check the u_amm_type and u_amm_value pairs in the CSV file.")

    df["urea"] = value.where(kind == "urea")
    df["ammonium"] = value.where(kind == "ammonium")
    X = df[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    y = pd.to_numeric(df[TARGET], errors="raise").astype(float)

    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("PMI values must be finite and nonnegative.")
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Measurements cannot be infinite.")
    if X[SIGNAL_FEATURES].isna().all(axis=1).any():
        raise ValueError("Each case must include a rectal temperature or at least one biochemical marker.")
    return X, y


def split_dataset(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)


def augment_training_data(X_train, y_train, seed):
    """Add two masked versions of each case and preserve the corresponding targets."""
    rng = np.random.default_rng(seed)
    available = X_train.notna().to_numpy()
    signals = X_train.columns.isin(SIGNAL_FEATURES)

    # Choose a masking profile that retains at least one available signal.
    masks = np.array([X_train.columns.isin(profile) for profile in MASKING_PROFILES])
    valid = np.column_stack([(available & mask & signals).any(axis=1) for mask in masks])
    if not valid.any(axis=1).all():
        raise ValueError("Each training case must contain at least one signal feature.")
    scores = rng.random(valid.shape)
    scores[~valid] = -1
    selected = scores.argmax(axis=1)
    X_profile = X_train.where(masks[selected])

    # For the second version, keep each measurement with probability KEEP_PROBABILITY.
    keep = rng.random(X_train.shape) < KEEP_PROBABILITY
    empty = ~(keep & available & signals).any(axis=1)
    for row in np.flatnonzero(empty):
        candidates = np.flatnonzero(available[row] & signals)
        keep[row, rng.choice(candidates)] = True
    X_random = X_train.where(keep)
    X_aug = pd.concat([X_train, X_profile, X_random], ignore_index=True)
    y_aug = pd.concat([y_train] * 3, ignore_index=True)
    return X_aug, y_aug


def build_pipeline(seed):
    preprocessing = FeatureUnion([
        ("values", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("missing", MissingIndicator(features="all", sparse=False)),
    ])
    forest = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline([("preprocessing", preprocessing), ("forest", forest)])


def predict_scenarios(model, X, y, baseline, fold):
    """Use the same model for all scenarios and set excluded features to NaN."""
    frames = []
    for scenario, columns in SCENARIOS.items():
        inputs = X[columns].reindex(columns=FEATURES)
        inputs = inputs.dropna(how="all", subset=SIGNAL_FEATURES)
        if inputs.empty:
            continue
        actual = y.loc[inputs.index].to_numpy()
        predicted = model.predict(inputs)
        frames.append(pd.DataFrame({
            "case_id": inputs.index, "fold": fold, "scenario": scenario,
            "pmi_hours": actual, "prediction_h": predicted,
            "error_h": predicted - actual, "baseline_h": baseline,
        }))
    return pd.concat(frames, ignore_index=True)


def summarize(predictions, group_columns):
    rows = []
    for key, group in predictions.groupby(group_columns, sort=False, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        actual = group["pmi_hours"]
        predicted = group["prediction_h"]
        rows.append({
            **dict(zip(group_columns, key)),
            "n": len(group),
            "mae_h": mean_absolute_error(actual, predicted),
            "rmse_h": np.sqrt(mean_squared_error(actual, predicted)),
            "bias_h": group["error_h"].mean(),
            "baseline_mae_h": mean_absolute_error(actual, group["baseline_h"]),
        })
    return pd.DataFrame(rows)


def fit_model(X_train, y_train, seed):
    """Apply masking only to the training cases for this model."""
    X_aug, y_aug = augment_training_data(X_train, y_train, seed)
    model = build_pipeline(seed)
    model.fit(X_aug, y_aug)
    return model


def cross_validate(X_dev, y_dev):
    kfold = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    predictions = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_dev), start=1):
        X_train, y_train = X_dev.iloc[train_idx], y_dev.iloc[train_idx]
        X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

        print(f"Training fold {fold}/{N_SPLITS}...", flush=True)
        model = fit_model(X_train, y_train, RANDOM_STATE + fold)

        if fold == 1:
            processed = model.named_steps["preprocessing"].transform(X_val)
            print(f"Preprocessing: {X_val.shape} -> {processed.shape}")
            print(f"Missing values after preprocessing: {np.isnan(processed).sum()}")

        # Compute the baseline from the training targets in the current fold.
        result = predict_scenarios(model, X_val, y_val, y_train.median(), fold)
        predictions.append(result)

    return pd.concat(predictions, ignore_index=True)


def save_results(predictions, prefix):
    # Pool predictions before computing metrics because the number of eligible
    # cases for a given scenario can vary across folds.
    metrics = summarize(predictions, ["scenario"])
    metrics.to_csv(OUTPUT_DIR / f"{prefix}_scenarios.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / f"{prefix}_predictions.csv", index=False)
    print(metrics.round(3).to_string(index=False))
    print(f"Mean MAE across evaluated scenarios: {metrics['mae_h'].mean():.3f} hours")


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH, sep=",", encoding="utf-8-sig",
                     decimal=".", engine="python")
    X, y = prepare_dataset(df)
    X_dev, X_test, y_dev, y_test = split_dataset(X, y)
    print(f"Development cases: {len(X_dev)} | Test cases: {len(X_test)}", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Validate each development case once per applicable scenario.
    oof = cross_validate(X_dev, y_dev)
    fold_metrics = summarize(oof, ["fold", "scenario"])
    fold_metrics.to_csv(OUTPUT_DIR / "cv_folds.csv", index=False)
    print("\nCross-validation results in hours")
    save_results(oof, "cv")

    # Case IDs are zero-based row positions in the original CSV file.
    folds = oof.drop_duplicates("case_id").set_index("case_id")["fold"]
    split = pd.DataFrame({"case_id": X.index})
    split["subset"] = np.where(split["case_id"].isin(X_test.index), "test", "development")
    split["validation_fold"] = split["case_id"].map(folds).astype("Int64")
    split.to_csv(OUTPUT_DIR / "split.csv", index=False)

    print("\nTraining the final model on all development cases...", flush=True)
    model = fit_model(X_dev, y_dev, RANDOM_STATE)
    joblib.dump(model, OUTPUT_DIR / "rf_pmi.joblib", compress=3)

    if EVALUATE_TEST:
        print("\nTest set results in hours")
        predictions = predict_scenarios(model, X_test, y_test, y_dev.median(), "test")
        save_results(predictions, "test")
    else:
        print("Test set reserved for the final comparison.")

    print(f"Model and results saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
