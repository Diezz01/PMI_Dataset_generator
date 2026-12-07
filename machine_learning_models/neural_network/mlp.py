import numpy as np
import pandas as pd
import joblib
import sklearn

from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATASET_PATH = Path(__file__).resolve().parents[2] / "output" / "pmi_dataset.csv"

OUTPUT_DIR = DATASET_PATH.parent / "mlp"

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

# Dataset splitting configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_SPLITS = 5

# Data augmentation configuration
KEEP_PROBABILITY = 0.5

# Neural network architecture
HIDDEN_LAYER_SIZES = (64, 32)
ACTIVATION = "relu"

# Optimization hyperparameters
SOLVER = "adam"
LEARNING_RATE_INIT = 0.001
BATCH_SIZE = 128
ALPHA = 0.0001

# Early stopping configuration
MAX_EPOCHS = 300
VALIDATION_SIZE = 0.1
PATIENCE = 15
MIN_DELTA = 0.001

# Enable only for the final model comparison
EVALUATE_TEST = False

# Cross-validation execution
RUN_CROSS_VALIDATION = False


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

    rng = np.random.default_rng(seed)

    available = X_train.notna().to_numpy()
    signals = X_train.columns.isin(SIGNAL_FEATURES)

    # Structured masking
    masks = np.array([
        X_train.columns.isin(profile)
        for profile in MASKING_PROFILES
    ])

    valid = np.column_stack([
        (available & mask & signals).any(axis=1)
        for mask in masks
    ])

    if not valid.any(axis=1).all():
        raise ValueError(
            "Each training case must contain at least one signal feature."
        )

    scores = rng.random(valid.shape)
    scores[~valid] = -1

    selected = scores.argmax(axis=1)

    X_profile = X_train.where(masks[selected])

    # Random masking
    keep = rng.random(X_train.shape) < KEEP_PROBABILITY

    empty = ~(keep & available & signals).any(axis=1)

    for row in np.flatnonzero(empty):

        candidates = np.flatnonzero(
            available[row] & signals
        )

        keep[row, rng.choice(candidates)] = True

    X_random = X_train.where(keep)

    # Dataset augmentation
    X_aug = pd.concat(
        [X_train, X_profile, X_random],
        ignore_index=True
    )

    y_aug = pd.concat(
        [y_train] * 3,
        ignore_index=True
    )

    return X_aug, y_aug

def split_internal_validation(X_train, y_train, seed):

    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=seed,
        shuffle=True
    )

    return X_fit, X_stop, y_fit, y_stop

def build_preprocessing():

    # Numerical feature preprocessing
    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Missing value indicators
    missing_indicator = MissingIndicator(
        features="all",
        sparse=False
    )

    # Combine numerical features and missing indicators
    preprocessing = FeatureUnion([
        ("values", numerical_pipeline),
        ("missing", missing_indicator)
    ])

    return preprocessing

def preprocess_training_data(X_train, y_train):

    # Feature preprocessing
    preprocessing = build_preprocessing()

    X_processed = preprocessing.fit_transform(
        X_train
    )

    # Target standardization
    target_scaler = StandardScaler()

    y_scaled = target_scaler.fit_transform(
        y_train.to_numpy().reshape(-1, 1)
    ).ravel()

    return X_processed, y_scaled, preprocessing, target_scaler

def inverse_transform_target(y_scaled, target_scaler):

    y_original = target_scaler.inverse_transform(
        np.asarray(y_scaled).reshape(-1, 1)
    ).ravel()

    return y_original

def build_mlp(seed):

    model = MLPRegressor(
        hidden_layer_sizes=HIDDEN_LAYER_SIZES,
        activation=ACTIVATION,
        solver=SOLVER,
        alpha=ALPHA,
        batch_size=BATCH_SIZE,
        learning_rate_init=LEARNING_RATE_INIT,
        shuffle=True,
        random_state=np.random.RandomState(seed),
        early_stopping=False
    )

    return model

def evaluate_validation_scenarios(
    model,
    X_stop,
    y_stop,
    preprocessing,
    target_scaler
):

    scenario_maes = {}

    for scenario, columns in SCENARIOS.items():

        # Select the available features for the current scenario
        X_scenario = X_stop[columns].reindex(
            columns=FEATURES
        )

        # Remove observations without informative features
        X_scenario = X_scenario.dropna(
            how="all",
            subset=SIGNAL_FEATURES
        )

        if X_scenario.empty:
            continue

        # Select the corresponding target values
        y_scenario = y_stop.loc[X_scenario.index]

        # Feature preprocessing
        X_processed = preprocessing.transform(
            X_scenario
        )

        # Standardized predictions
        y_pred_scaled = model.predict(
            X_processed
        )

        # Restore predictions to hours
        y_pred = inverse_transform_target(
            y_pred_scaled,
            target_scaler
        )

        # Scenario evaluation
        mae = mean_absolute_error(
            y_scenario,
            y_pred
        )

        scenario_maes[scenario] = mae

    if not scenario_maes:
        raise ValueError(
            "No validation scenarios could be evaluated."
        )

    # Compute the mean MAE across scenarios
    macro_mae = np.mean(
        list(scenario_maes.values())
    )

    return macro_mae, scenario_maes

def find_best_epoch(
    X_processed,
    y_scaled,
    X_stop,
    y_stop,
    preprocessing,
    target_scaler,
    seed
):

    # Initialize the neural network
    model = build_mlp(seed)

    # Early stopping initialization
    best_mae = np.inf
    best_epoch = 0
    reference_mae = np.inf
    patience_counter = 0

    # Training history
    history = []

    # Training loop
    for epoch in range(1, MAX_EPOCHS + 1):

        # Train the network for one epoch
        model.partial_fit(
            X_processed,
            y_scaled
        )

        # Retrieve training loss
        training_loss = model.loss_

        # Evaluate internal validation scenarios
        validation_mae, scenario_maes = (
            evaluate_validation_scenarios(
                model,
                X_stop,
                y_stop,
                preprocessing,
                target_scaler
            )
        )

        # Store training history
        history.append({
            "epoch": epoch,
            "training_loss": training_loss,
            "validation_macro_mae": validation_mae,
            **scenario_maes
        })

        # Track the lowest observed validation MAE
        if validation_mae < best_mae:

            best_mae = validation_mae
            best_epoch = epoch

        # Check for significant improvement
        if validation_mae < reference_mae - MIN_DELTA:

            reference_mae = validation_mae
            patience_counter = 0

        else:

            patience_counter += 1

        # Display training progress
               
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
                f"Loss: {training_loss:.6f} | "
                f"Validation Macro MAE: {validation_mae:.4f} h | "
                f"Best MAE: {best_mae:.4f} h | "
                f"Patience: {patience_counter}/{PATIENCE}"
            )

        # Early stopping condition
        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # Convert training history to DataFrame
    history = pd.DataFrame(history)

    return best_epoch, best_mae, history

def fit_model(X_train, y_train, epochs, seed):

    # Data augmentation
    X_aug, y_aug = augment_training_data(
        X_train,
        y_train,
        seed
    )

    # Training data preprocessing
    X_processed, y_scaled, preprocessing, target_scaler = (
        preprocess_training_data(
            X_aug,
            y_aug
        )
    )

    # Initialize a new neural network
    model = build_mlp(seed)

    # Train for the selected number of epochs
    for epoch in range(1, epochs + 1):

        model.partial_fit(
            X_processed,
            y_scaled
        )

        # Display training progress
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:

            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Training loss: {model.loss_:.6f}"
            )

    return model, preprocessing, target_scaler

def predict_model(
    model,
    X,
    preprocessing,
    target_scaler
):

    # Feature preprocessing
    X_processed = preprocessing.transform(X)

    # Standardized predictions
    y_pred_scaled = model.predict(
        X_processed
    )

    # Restore predictions to hours
    y_pred = inverse_transform_target(
        y_pred_scaled,
        target_scaler
    )

    return y_pred

def compute_metrics(y_true, y_pred, baseline):

    # Mean Absolute Error
    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    # Root Mean Squared Error
    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    # Mean prediction bias
    bias = np.mean(
        y_pred - np.asarray(y_true)
    )

    # Baseline predictions
    baseline_predictions = np.full(
        len(y_true),
        baseline
    )

    # Baseline Mean Absolute Error
    baseline_mae = mean_absolute_error(
        y_true,
        baseline_predictions
    )

    return {
        "n": len(y_true),
        "mae_h": mae,
        "rmse_h": rmse,
        "bias_h": bias,
        "baseline_mae_h": baseline_mae
    }

def predict_scenarios(
    model,
    X,
    y,
    preprocessing,
    target_scaler,
    baseline,
    fold
):

    predictions = []

    for scenario, columns in SCENARIOS.items():

        # Select features for the current scenario
        X_scenario = X[columns].reindex(
            columns=FEATURES
        )

        # Remove observations without informative features
        X_scenario = X_scenario.dropna(
            how="all",
            subset=SIGNAL_FEATURES
        )

        if X_scenario.empty:
            continue

        # Select corresponding target values
        y_scenario = y.loc[X_scenario.index]

        # Generate raw predictions
        y_pred = predict_model(
            model,
            X_scenario,
            preprocessing,
            target_scaler
        )

        # Apply non-negative prediction constraint
        y_pred_clipped = np.maximum(
            y_pred,
            0.0
        )

        # Store scenario predictions
        scenario_results = pd.DataFrame({
            "case_id": X_scenario.index,
            "fold": fold,
            "scenario": scenario,
            "pmi_hours": y_scenario.to_numpy(),
            "prediction_h": y_pred,
            "prediction_clipped_h": y_pred_clipped,
            "error_h": y_pred - y_scenario.to_numpy(),
            "absolute_error_h": np.abs(
                y_pred - y_scenario.to_numpy()
            ),
            "negative_prediction": y_pred < 0,
            "baseline_h": baseline
        })

        predictions.append(scenario_results)

    if not predictions:
        raise ValueError(
            "No scenarios could be evaluated."
        )

    return pd.concat(
        predictions,
        ignore_index=True
    )

def summarize(predictions, group_columns):

    rows = []

    for key, group in predictions.groupby(
        group_columns,
        sort=False,
        observed=True
    ):

        if not isinstance(key, tuple):
            key = (key,)

        # Extract actual and predicted values
        actual = group["pmi_hours"]
        predicted = group["prediction_h"]
        clipped = group["prediction_clipped_h"]

        # Compute evaluation metrics
        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        bias = group["error_h"].mean()

        median_ae = group["absolute_error_h"].median()

        baseline_mae = mean_absolute_error(
            actual,
            group["baseline_h"]
        )

        # Evaluate non-negative predictions
        clipped_mae = mean_absolute_error(
            actual,
            clipped
        )

        # Count negative predictions
        negative_count = group["negative_prediction"].sum()

        negative_percentage = (
            negative_count / len(group)
        ) * 100

        # Store aggregated metrics
        rows.append({
            **dict(zip(group_columns, key)),
            "n": len(group),
            "mae_h": mae,
            "rmse_h": rmse,
            "bias_h": bias,
            "median_ae_h": median_ae,
            "baseline_mae_h": baseline_mae,
            "clipped_mae_h": clipped_mae,
            "negative_count": negative_count,
            "negative_percentage": negative_percentage
        })

    return pd.DataFrame(rows)

def cross_validate(X_dev, y_dev):

    # Initialize cross-validation
    kfold = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Initialize result containers
    all_predictions = []
    all_histories = []
    fold_summaries = []

    # Cross-validation loop
    for fold, (train_idx, val_idx) in enumerate(
        kfold.split(X_dev),
        start=1
    ):

        print("\n" + "=" * 70)
        print(f"CROSS-VALIDATION FOLD {fold}/{N_SPLITS}")
        print("=" * 70)

        # Select training and validation observations
        X_train = X_dev.iloc[train_idx]
        y_train = y_dev.iloc[train_idx]

        X_val = X_dev.iloc[val_idx]
        y_val = y_dev.iloc[val_idx]

        # Fold-specific random seed
        seed = RANDOM_STATE + fold

        # Internal validation splitting
        X_fit, X_stop, y_fit, y_stop = split_internal_validation(
            X_train,
            y_train,
            seed
        )

        # Data augmentation
        X_aug, y_aug = augment_training_data(
            X_fit,
            y_fit,
            seed
        )

        # Training data preprocessing
        X_processed, y_scaled, preprocessing, target_scaler = (
            preprocess_training_data(
                X_aug,
                y_aug
            )
        )

        print("\nEARLY STOPPING TRAINING")
        print("Training samples:", len(X_processed))
        print("Internal validation samples:", len(X_stop))

        # Find the optimal number of epochs
        best_epoch, best_mae, history = find_best_epoch(
            X_processed,
            y_scaled,
            X_stop,
            y_stop,
            preprocessing,
            target_scaler,
            seed
        )

        print(f"\nBest epoch: {best_epoch}")

        print(
            f"Best internal validation Macro MAE: "
            f"{best_mae:.4f} hours"
        )

        # Store fold training history
        history.insert(0, "fold", fold)

        all_histories.append(history)

        # Retrain on the full training fold
        print("\nFULL FOLD TRAINING")

        model, preprocessing, target_scaler = fit_model(
            X_train,
            y_train,
            best_epoch,
            seed
        )

        # Evaluate all scenarios
        print("\nEXTERNAL VALIDATION")

        predictions = predict_scenarios(
            model=model,
            X=X_val,
            y=y_val,
            preprocessing=preprocessing,
            target_scaler=target_scaler,
            baseline=y_train.median(),
            fold=fold
        )

        # Store predictions
        all_predictions.append(predictions)

        # Compute fold metrics
        metrics = summarize(
            predictions,
            ["scenario"]
        )

        # Verify scenario coverage
        if len(metrics) != len(SCENARIOS):
            raise ValueError(
                f"Missing evaluation scenarios in fold {fold}."
            )

        macro_mae = metrics["mae_h"].mean()

        clipped_macro_mae = metrics["clipped_mae_h"].mean()

        # Store fold summary
        fold_summaries.append({
            "fold": fold,
            "training_samples": len(X_train),
            "validation_samples": len(X_val),
            "total_epochs": len(history),
            "best_epoch": best_epoch,
            "internal_macro_mae_h": best_mae,
            "external_macro_mae_h": macro_mae,
            "clipped_macro_mae_h": clipped_macro_mae,
            "negative_predictions": predictions[
                "negative_prediction"
            ].sum()
        })

        # Display fold summary
        print(f"\nFOLD {fold} SUMMARY")
        print(f"Best epoch: {best_epoch}")

        print(
            f"External Macro MAE: "
            f"{macro_mae:.4f} hours"
        )

        print(
            f"Clipped Macro MAE: "
            f"{clipped_macro_mae:.4f} hours"
        )

    # Combine cross-validation results
    all_predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    all_histories = pd.concat(
        all_histories,
        ignore_index=True
    )

    fold_summaries = pd.DataFrame(
        fold_summaries
    )

    return all_predictions, all_histories, fold_summaries

def verify_cross_validation(predictions, X_dev, X_test):

    # Select predictions with all available inputs
    complete_predictions = predictions[
        predictions["scenario"] == "All available inputs"
    ]

    # Verify development set coverage
    if set(complete_predictions["case_id"]) != set(X_dev.index):

        raise ValueError(
            "Incomplete development set coverage."
        )

    # Verify that each case is evaluated once per scenario
    if predictions.duplicated(
        subset=["case_id", "scenario"]
    ).any():

        raise ValueError(
            "Duplicated cross-validation predictions."
        )

    # Verify test set isolation
    if predictions["case_id"].isin(X_test.index).any():

        raise ValueError(
            "Test set leakage detected."
        )

    # Verify prediction validity
    if not np.isfinite(
        predictions["prediction_h"]
    ).all():

        raise ValueError(
            "Non-finite predictions detected."
        )

    # Verify fold consistency
    if predictions.groupby("case_id")["fold"].nunique().gt(1).any():

        raise ValueError(
            "A case appears in multiple validation folds."
        )

    print("\nCROSS-VALIDATION VERIFICATION")
    print("Development set coverage: PASSED")
    print("Duplicate prediction check: PASSED")
    print("Test set isolation: PASSED")
    print("Prediction validity: PASSED")
    print("Fold consistency: PASSED")

def select_final_epochs(fold_summaries):

    # Retrieve the best epoch from each fold
    best_epochs = fold_summaries["best_epoch"]

    # Select the median number of epochs
    final_epochs = int(
        np.median(best_epochs)
    )

    return final_epochs

def train_final_model(X_dev, y_dev, fold_summaries):

    # Select the final number of training epochs
    final_epochs = select_final_epochs(
        fold_summaries
    )

    print("\n" + "=" * 70)
    print("FINAL MODEL TRAINING")
    print("=" * 70)

    print("Original training samples:", len(X_dev))
    print("Augmented training samples:", len(X_dev) * 3)
    print("Selected epochs:", final_epochs)
    print("Hidden layer sizes:", HIDDEN_LAYER_SIZES)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE_INIT)

    # Train a new model on the entire development set
    model, preprocessing, target_scaler = fit_model(
        X_dev,
        y_dev,
        final_epochs,
        RANDOM_STATE
    )

    print("\nFinal model training completed.")

    return model, preprocessing, target_scaler, final_epochs

def save_model(
    model,
    preprocessing,
    target_scaler,
    final_epochs,
    X_dev,
    X_test
):

    # Create the model bundle
    model_bundle = {

        # Trained components
        "model": model,
        "preprocessing": preprocessing,
        "target_scaler": target_scaler,

        # Feature configuration
        "features": FEATURES,
        "signal_features": SIGNAL_FEATURES,
        "target": TARGET,

        # Training configuration
        "hidden_layer_sizes": HIDDEN_LAYER_SIZES,
        "activation": ACTIVATION,
        "solver": SOLVER,
        "learning_rate": LEARNING_RATE_INIT,
        "batch_size": BATCH_SIZE,
        "alpha": ALPHA,
        "epochs": final_epochs,
        "random_state": RANDOM_STATE,

        # Dataset information
        "development_ids": X_dev.index.to_numpy(),
        "test_ids": X_test.index.to_numpy(),
        "keep_probability": KEEP_PROBABILITY,

        # Software version
        "sklearn_version": sklearn.__version__,

        # Prediction postprocessing
        "clip_negative_predictions": True
    }

    # Define model output path
    model_path = OUTPUT_DIR / "mlp_pmi.joblib"

    # Save model and preprocessing components
    joblib.dump(
        model_bundle,
        model_path,
        compress=3
    )

    print("\nMODEL SAVING")
    print("Model saved successfully.")
    print("Model path:", model_path)

    return model_path

def save_dataset_split(X, X_test, predictions):

    # Retrieve the validation fold for each observation
    folds = (
        predictions
        .drop_duplicates("case_id")
        .set_index("case_id")["fold"]
    )

    # Initialize dataset split information
    split = pd.DataFrame({
        "case_id": X.index
    })

    # Assign development and test subsets
    split["subset"] = np.where(
        split["case_id"].isin(X_test.index),
        "test",
        "development"
    )

    # Assign validation folds
    split["validation_fold"] = (
        split["case_id"]
        .map(folds)
        .astype("Int64")
    )

    # Save dataset split
    split.to_csv(
        OUTPUT_DIR / "split.csv",
        index=False
    )

    print("Dataset split saved successfully.")

def main():

    # Dataset loading
    df = pd.read_csv(
        DATASET_PATH,
        sep=",",
        encoding="utf-8-sig",
        decimal=".",
        engine="python"
    )

    # Dataset preparation
    X, y = prepare_dataset(df)

    # Dataset splitting
    X_dev, X_test, y_dev, y_test = split_dataset(X, y)

    print("Development cases:", len(X_dev))
    print("Test cases:", len(X_test))

    # Create output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    
    # Run cross-validation or load previous results
    if RUN_CROSS_VALIDATION:

        predictions, histories, fold_summaries = cross_validate(
            X_dev,
            y_dev
        )

    else:

        print("\nLoading existing cross-validation results...")

        predictions = pd.read_csv(
            OUTPUT_DIR / "cv_predictions.csv"
        )

        histories = pd.read_csv(
            OUTPUT_DIR / "training_history.csv"
        )

        fold_summaries = pd.read_csv(
            OUTPUT_DIR / "fold_summaries.csv"
        )

        print("Cross-validation results loaded successfully.")

    # Verify cross-validation results
    verify_cross_validation(
        predictions,
        X_dev,
        X_test
    )

    # Compute aggregated scenario metrics
    scenario_metrics = summarize(
        predictions,
        ["scenario"]
    )

    # Compute individual fold metrics
    fold_metrics = summarize(
        predictions,
        ["fold", "scenario"]
    )

    # Display aggregated results
    print("\n" + "=" * 70)
    print("COMPLETE CROSS-VALIDATION RESULTS")
    print("=" * 70)

    print(
        scenario_metrics[
            [
                "scenario",
                "n",
                "mae_h",
                "rmse_h",
                "bias_h",
                "median_ae_h",
                "baseline_mae_h"
            ]
        ].round(4).to_string(index=False)
    )

    # Compute overall macro MAE
    macro_mae = scenario_metrics["mae_h"].mean()

    clipped_macro_mae = scenario_metrics[
        "clipped_mae_h"
    ].mean()

    print(f"\nMacro MAE: {macro_mae:.4f} hours")

    print(
        f"Clipped Macro MAE: "
        f"{clipped_macro_mae:.4f} hours"
    )

    # Display negative prediction analysis
    print("\nNEGATIVE PREDICTION ANALYSIS")

    print(
        scenario_metrics[
            [
                "scenario",
                "negative_count",
                "negative_percentage",
                "mae_h",
                "clipped_mae_h"
            ]
        ].round(4).to_string(index=False)
    )

    # Display fold summaries
    print("\nFOLD SUMMARIES")

    print(
        fold_summaries.round(4).to_string(index=False)
    )

    # Best epoch statistics
    print("\nBEST EPOCH STATISTICS")

    print(
        fold_summaries["best_epoch"].describe().round(2)
    )

    # Cross-validation stability
    print("\nCROSS-VALIDATION STABILITY")

    print(
        "Mean fold Macro MAE:",
        round(
            fold_summaries["external_macro_mae_h"].mean(),
            4
        )
    )

    print(
        "Standard deviation:",
        round(
            fold_summaries["external_macro_mae_h"].std(),
            4
        )
    )

    # Save cross-validation results
    predictions.to_csv(
        OUTPUT_DIR / "cv_predictions.csv",
        index=False
    )

    histories.to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False
    )

    fold_summaries.to_csv(
        OUTPUT_DIR / "fold_summaries.csv",
        index=False
    )

    scenario_metrics.to_csv(
        OUTPUT_DIR / "cv_scenarios.csv",
        index=False
    )

    fold_metrics.to_csv(
        OUTPUT_DIR / "cv_folds.csv",
        index=False
    )

    print("\nCross-validation completed successfully.")
    print("Results saved to:", OUTPUT_DIR)

        # Save dataset split
    save_dataset_split(
        X,
        X_test,
        predictions
    )

    # Train the final model
    model, preprocessing, target_scaler, final_epochs = (
        train_final_model(
            X_dev,
            y_dev,
            fold_summaries
        )
    )

    # Save the final model
    model_path = save_model(
        model,
        preprocessing,
        target_scaler,
        final_epochs,
        X_dev,
        X_test
    )

    print("\n" + "=" * 70)
    print("MLP TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("Final training epochs:", final_epochs)
    print("Development samples:", len(X_dev))
    print("Reserved test samples:", len(X_test))
    print("Output directory:", OUTPUT_DIR)

    print("\nTest set reserved for the final comparison.")


if __name__ == "__main__":
    main()