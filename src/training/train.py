import logging
import numpy as np
import pandas as pd
import sklearn.pipeline as pipeline

from src.data_validation.checks import check_dataframe
from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.core.config import TARGET_COLUMN,RANDOM_STATE,N_JOBS
from src.release.reproducibility import set_seed
from src.workflows.pipeline import build_model_pipeline
from threadpoolctl import threadpool_limits

from src.data_preparation.dataset import prepare_dataset
from src.registry.model_io import load_model, save_model
from src.core.get_data_hash import get_data_hash, verify_data_integrity



logger = logging.getLogger(__name__)

def train_model(train_df: pd.DataFrame,classifier = None):

    check_dataframe(train_df)
    if train_df.empty:
        logger.error("Model training dataset is empty")
        raise ValueError("Model traning dataset is empty")

    # check if target columns and feature columns exist 
    required_columns = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing_columns = required_columns - set(train_df.columns)

    if missing_columns:
        logger.error(f"Missing training columns : {missing_columns}")
        raise ValueError(f"Missing columns during training:{missing_columns}")

    X_train = train_df[list(FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN]

    # validate targets 
    if y_train.isna().any():
        logger.error("Target column has missing values")
        raise ValueError("Target columns contains missing values")

    if not y_train.isin([0,1]).all():
        logger.error("Target variables are not binary")
        raise ValueError("Target column has values other than 0and 1")

    if y_train.nunique() != 2:
        logger.error("Training requires both target classes")
        raise ValueError("Training requires both target classes")

    #making sure y is int 
    y_train = y_train.astype(int)
    
    # setting seed before training
    set_seed(RANDOM_STATE)

    #building model pipeline
    model = build_model_pipeline(
        classifier = classifier
    )

    logger.info(f"starting training | "
                f"Records: {len(X_train)}|"
                f" Training Features = {X_train.shape[1]}")

    # training 
    with threadpool_limits(limits=N_JOBS):
        model.fit(X_train,y_train)

    logger.info("Model trained successfully")

    return model


def main ():
    logging.basicConfig(level=logging.INFO)

    if not verify_data_integrity():
        logger.error(f"Historical dataset integrity verification failed")
        raise RuntimeError("Historical dataset integrity verification failed")
    # Retrieve dataset version
    data_hash = get_data_hash()
    logger.info(f"Training dataset version: {data_hash}")

    ### prepare the historical dataset
    train_df,validation_df,test_df = prepare_dataset()

    print("\n========== Dataset Information ==========")
    print("Training shape:", train_df.shape)
    print("Validation shape:", validation_df.shape)
    print("Testing shape:", test_df.shape)

    model = train_model(train_df= train_df)

    classifier = model.named_steps["classifier"]
    print("\n========== Model Information ==========")

    print("Classifier:", classifier.__class__.__name__)
    print("Random state:", classifier.random_state)
    print("Classes:", classifier.classes_)
    print("Coefficient shape:", classifier.coef_.shape)
    print("Intercept:", classifier.intercept_)
    print("Iterations:", classifier.n_iter_)

    # prepare Validation 
    X_validation = validation_df[list(FEATURE_COLUMNS)]
    # Generate predictions
    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)

    # Verify predictions
    assert predictions.shape == (len(validation_df),)
    assert probabilities.shape == (len(validation_df), 2)
    assert np.isin(predictions, [0, 1]).all()
    assert np.isfinite(probabilities).all()

    assert ((probabilities >= 0) &(probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1),1.0)

    results = validation_df[
        ["vehicle_id", "date", TARGET_COLUMN]
    ].copy()

    results["predicted_class"] = predictions

    results["repair_probability"] = probabilities[:, 1]

    print("\n========== Validation Predictions ==========")

    print(results.head(20).to_string(index=False))

    print("\n========== Prediction Distribution ==========")

    print(pd.Series(predictions).value_counts())

    print("\nAll historical model training checks passed.")

    # Save the fitted baseline
    model_path = save_model(model)

    print("\n========== Model Serialization ==========")

    print("Saved model:", model_path)

    print("Artifact size:", model_path.stat().st_size, "bytes")

    # Reload the saved model
    loaded_model = load_model(model_path)

    # Compare predictions
    loaded_probabilities = loaded_model.predict_proba(
        X_validation
    )

    loaded_predictions = loaded_model.predict(
        X_validation
    )

    np.testing.assert_allclose(
        probabilities,
        loaded_probabilities,
        rtol=1e-10,
        atol=1e-12
    )

    np.testing.assert_array_equal(
        predictions,
        loaded_predictions
    )

    print("Model serialization verification passed.")


if __name__ == "__main__":

    main()

    


    