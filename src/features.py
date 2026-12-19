import numpy as np
import pandas as pd

from src.config import (
    REFERENCE_YEAR,
    COOLING_BASE_TEMP,
    FEATURE_COLUMNS
)


# ==========================================
# Engineered Feature Names
# ==========================================

ENGINEERED_FEATURES = [
    "building_age",
    "cooling_degrees",
    "cooling_degrees_squared",
    "area_per_floor",
    "occupied_area_m2",
    "is_weekend",
    "office_weekend"
]


# ==========================================
# Reusable Feature Engineering
# ==========================================

def engineer_features(X):

    df = X.copy()

    # Building age
    df["building_age"] = (
        REFERENCE_YEAR - df["year_built"]
    )

    # Cooling demand above the base temperature
    df["cooling_degrees"] = (
        df["avg_temp_c"] - COOLING_BASE_TEMP
    ).clip(lower=0)

    # Non-linear cooling demand
    df["cooling_degrees_squared"] = (
        df["cooling_degrees"] ** 2
    )

    # Average area per floor
    df["area_per_floor"] = (
        df["floor_area_m2"]
        / df["floors"].replace(0, np.nan)
    )

    # Estimated occupied building area
    df["occupied_area_m2"] = (
        df["floor_area_m2"]
        * df["occupancy_pct"] / 100
    )

    # Weekend indicator
    df["is_weekend"] = (
        df["day_type"].isin(["Saturday", "Sunday"])
    ).astype(int)

    # Office and weekend interaction
    df["office_weekend"] = (
        (df["building_type"] == "Office")
        & (df["is_weekend"] == 1)
    ).astype(int)

    return df


# ==========================================
# Module Verification
# ==========================================

if __name__ == "__main__":

    from src.data_loader import load_data, split_data

    train, test = load_data()

    X_train, X_val, _, _, _, _ = split_data(train)

    X_engineered = engineer_features(X_train)

    print("\n--- FEATURE ENGINEERING ---")

    print("Original features:", X_train.shape)

    print("Engineered features:", X_engineered.shape)

    print("\n--- NEW FEATURES ---")

    print(
        X_engineered[ENGINEERED_FEATURES].head()
    )

    print("\n--- MISSING VALUES ---")

    print(
        X_engineered[ENGINEERED_FEATURES].isnull().sum()
    )

    # Verify that original features remain unchanged
    assert list(X_train.columns) == FEATURE_COLUMNS

    pd.testing.assert_frame_equal(
        X_train,
        X_engineered[FEATURE_COLUMNS]
    )

    assert X_engineered.shape[1] == 22

    print("\nFeature engineering verification successful.")