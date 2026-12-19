import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold

from src.config import (
    TRAIN_PATH,
    TEST_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS
)


# ==========================================
# Load and Validate Datasets
# ==========================================

def load_data():

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    validate_data(train, test)

    return train, test


def validate_data(train, test):

    expected_train = FEATURE_COLUMNS + TARGET_COLUMNS + [ID_COLUMN]
    expected_test = FEATURE_COLUMNS + [ID_COLUMN]

    missing_train = set(expected_train) - set(train.columns)
    missing_test = set(expected_test) - set(test.columns)

    if missing_train:
        raise ValueError(f"Missing training columns: {missing_train}")

    if missing_test:
        raise ValueError(f"Missing testing columns: {missing_test}")

    if train[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate IDs found in training data")

    if test[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate IDs found in testing data")

    if train[ID_COLUMN].isna().any() or test[ID_COLUMN].isna().any():
        raise ValueError("Missing record IDs found")

    if train[TARGET_COLUMNS].isna().any().any():
        raise ValueError("Missing target values found")

    if set(train[CLASSIFICATION_TARGET].unique()) != {0, 1}:
        raise ValueError("Classification target must contain both 0 and 1")

    if (train[REGRESSION_TARGET] < 0).any():
        raise ValueError("Negative energy consumption found")

    if set(train[ID_COLUMN]) & set(test[ID_COLUMN]):
        raise ValueError("Overlapping training and testing IDs found")


# ==========================================
# Separate Input Features and Targets
# ==========================================

def get_features_and_targets(train):

    X = train[FEATURE_COLUMNS].copy()

    y_reg = train[REGRESSION_TARGET].copy()

    y_clf = train[CLASSIFICATION_TARGET].copy()

    return X, y_reg, y_clf


# ==========================================
# Create Common Train-Validation Split
# ==========================================

def split_data(train):

    X, y_reg, y_clf = get_features_and_targets(train)

    return train_test_split(
        X,
        y_reg,
        y_clf,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_clf
    )


# ==========================================
# Generate Common Cross-Validation Folds
# ==========================================

def get_cv_splits(X_train, y_clf_train):

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    return list(cv.split(X_train, y_clf_train))


# ==========================================
# Prepare Official Test Features
# ==========================================

def get_test_features(test):

    X_test = test[FEATURE_COLUMNS].copy()

    test_ids = test[ID_COLUMN].copy()

    return X_test, test_ids


# ==========================================
# Module Verification
# ==========================================

if __name__ == "__main__":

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

    folds = get_cv_splits(X_train, y_clf_train)

    print("\n--- DATASET VALIDATION PASSED ---")

    print("\n--- DATASET SHAPES ---")
    print("Raw training:", train.shape)
    print("Raw testing:", test.shape)
    print("Training features:", X_train.shape)
    print("Validation features:", X_val.shape)
    print("Test features:", X_test.shape)

    print("\n--- TARGET SHAPES ---")
    print("Regression training:", y_reg_train.shape)
    print("Regression validation:", y_reg_val.shape)
    print("Classification training:", y_clf_train.shape)
    print("Classification validation:", y_clf_val.shape)

    print("\n--- CLASS DISTRIBUTION ---")
    print("Training:")
    print(y_clf_train.value_counts(normalize=True))

    print("\nValidation:")
    print(y_clf_val.value_counts(normalize=True))

    print("\n--- CROSS-VALIDATION ---")

    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        print(
            f"Fold {fold}: "
            f"Train={len(train_idx)}, "
            f"Validation={len(val_idx)}"
        )

    print("\nData loader verification successful.")