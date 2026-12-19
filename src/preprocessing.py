import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)

from src.config import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

from src.features import (
    engineer_features,
    ENGINEERED_FEATURES
)


# ==========================================
# Combined Numerical Features
# ==========================================

ALL_NUMERICAL_FEATURES = (
    NUMERICAL_FEATURES + ENGINEERED_FEATURES
)


# ==========================================
# Reusable Preprocessing Pipeline
# ==========================================

def build_preprocessor(scale_numeric=False):

    # Step 1: Impute temperature before feature engineering
    temperature_imputer = ColumnTransformer(
        transformers=[
            (
                "temperature",
                SimpleImputer(strategy="median"),
                ["avg_temp_c"]
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False
    ).set_output(transform="pandas")


    # Step 2: Feature engineering
    feature_transformer = FunctionTransformer(
        engineer_features,
        validate=False
    )


    # Step 3: Numerical preprocessing
    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )


    # Step 4: Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )


    # Step 5: Combine numerical and categorical preprocessing
    column_transformer = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                ALL_NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )


    # Step 6: Complete preprocessing pipeline
    preprocessor = Pipeline(
        steps=[
            ("temperature_imputer", temperature_imputer),
            ("feature_engineering", feature_transformer),
            ("column_transformer", column_transformer)
        ]
    )

    return preprocessor


# ==========================================
# Complete Model Pipeline
# ==========================================

def build_pipeline(model, scale_numeric=False):

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    scale_numeric=scale_numeric
                )
            ),
            ("model", model)
        ]
    )


# ==========================================
# Module Verification
# ==========================================

if __name__ == "__main__":

    from src.data_loader import (
        load_data,
        split_data,
        get_test_features
    )

    train, test = load_data()

    (
        X_train,
        X_val,
        y_reg_train,
        y_reg_val,
        y_clf_train,
        y_clf_val
    ) = split_data(train)

    X_test, test_ids = get_test_features(test)

    # Test both scaled and unscaled preprocessing
    for scale in [False, True]:

        preprocessor = build_preprocessor(
            scale_numeric=scale
        )

        # Learn preprocessing parameters from training only
        X_train_processed = preprocessor.fit_transform(
            X_train
        )

        # Apply the learned parameters to unseen data
        X_val_processed = preprocessor.transform(X_val)

        X_test_processed = preprocessor.transform(X_test)

        print("\n--- PREPROCESSING VERIFICATION ---")

        print("Scaling enabled:", scale)

        print("Training shape:", X_train_processed.shape)

        print("Validation shape:", X_val_processed.shape)

        print("Testing shape:", X_test_processed.shape)

        print(
            "Training missing values:",
            np.isnan(X_train_processed).sum()
        )

        print(
            "Validation missing values:",
            np.isnan(X_val_processed).sum()
        )

        print(
            "Testing missing values:",
            np.isnan(X_test_processed).sum()
        )

        feature_names = (
            preprocessor
            .named_steps["column_transformer"]
            .get_feature_names_out()
        )

        print("Total output features:", len(feature_names))

        # Verify output integrity
        assert np.isfinite(X_train_processed).all()

        assert np.isfinite(X_val_processed).all()

        assert np.isfinite(X_test_processed).all()

        assert (
            X_train_processed.shape[1]
            == X_val_processed.shape[1]
            == X_test_processed.shape[1]
        )

        print("Verification passed.")

    print("\nAll preprocessing checks passed.")