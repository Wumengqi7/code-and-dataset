"""
SFRC Fatigue-Life Prediction: Core Modeling Reference

This script provides a concise overview of the main modeling
methodology developed in this study.

Core workflow:
StandardScaler -> KNN Imputation -> TabICLv2 Baseline Prediction
-> T1-M1 Physical Consistency Correction.

The implementation illustrates the principal algorithmic
steps but does not include the complete experimental pipeline,
dataset preparation, result generation, or visualization routines.

See README.md for further details.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.impute import KNNImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLRegressor


FEATURES = ("S", "Vf", "L/d", "fc", "W/C", "R", "Frequency")


@dataclass
class MethodSettings:
    """
    High-level method settings.

    The reference states the stress-grid resolution used to explain T1-M1.
    The full experimental configuration and evaluation schedule are not
    reproduced in this public-facing reference.
    """
    stress_grid_nodes: int = 31
    imputation_neighbors: int = 5


class SFRCFatigueModel:
    """
    Baseline TabICLv2 model and the conceptual T1-M1 correction.

    Notes
    -----
    * The target supplied to fit() is log10(Nf).
    * Preprocessing is fitted on training data only.
    * The stress grid is defined from the imputed training partition.
    * T1-M1 holds the non-stress inputs fixed while probing stress response.
    """

    def __init__(
        self,
        features: Sequence[str] = FEATURES,
        settings: MethodSettings | None = None,
    ):
        self.features = tuple(features)
        if not self.features or self.features[0] != "S":
            raise ValueError("Stress level S must be the first model feature.")

        self.settings = settings or MethodSettings()
        self.preprocessing = Pipeline([
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(
                n_neighbors=self.settings.imputation_neighbors,
                weights="distance",
                keep_empty_features=True,
            )),
        ])
        self.regressor = TabICLRegressor()
        self.stress_grid_ = None
        self.training_features_ = None
        self.is_fitted_ = False

    def fit(self, x_train, y_train):
        """
        Fit preprocessing and TabICLv2 using the training partition.

        x_train must contain the seven model features in FEATURES order;
        y_train must contain log10 fatigue life.
        """
        x_train = np.asarray(x_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float).reshape(-1)

        if x_train.ndim != 2 or x_train.shape[1] != len(self.features):
            raise ValueError("Unexpected training feature dimensions.")
        if len(x_train) != len(y_train):
            raise ValueError("Feature and target row counts do not match.")

        x_processed = self.preprocessing.fit_transform(x_train)

        # Recover the imputed values in the original feature scale. The stress
        # grid is therefore expressed in the same units as the original S input.
        x_imputed_original_scale = self.preprocessing.named_steps[
            "scaler"
        ].inverse_transform(x_processed)

        if not np.isfinite(x_imputed_original_scale).all():
            raise ValueError("Training data contain unresolved non-finite values.")

        self.training_features_ = x_imputed_original_scale
        self.stress_grid_ = np.linspace(
            np.min(x_imputed_original_scale[:, 0]),
            np.max(x_imputed_original_scale[:, 0]),
            self.settings.stress_grid_nodes,
        )

        self.regressor.fit(x_processed, y_train)
        self.is_fitted_ = True
        return self

    def _transform(self, x):
        if not self.is_fitted_:
            raise RuntimeError("Fit the model before requesting predictions.")

        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != len(self.features):
            raise ValueError("Unexpected query feature dimensions.")

        x_processed = self.preprocessing.transform(x)
        x_original_scale = self.preprocessing.named_steps[
            "scaler"
        ].inverse_transform(x_processed)

        if not np.isfinite(x_original_scale).all():
            raise ValueError("Query data contain unresolved non-finite values.")

        return x_processed, x_original_scale

    def predict_baseline(self, x):
        """Return the uncorrected TabICLv2 prediction on the log10(Nf) scale."""
        x_processed, _ = self._transform(x)
        return np.asarray(self.regressor.predict(x_processed), dtype=float).reshape(-1)

    def predict_t1m1(self, x, batch_size=32):
        """
        Apply the T1-M1 correction to query samples.

        For each query:
        1. Obtain the baseline prediction at its observed stress level.
        2. Generate virtual queries over the training-derived stress grid,
           keeping the remaining input variables unchanged.
        3. Predict the discrete stress-response profile with the baseline model.
        4. Insert the observed-stress prediction as an anchor.
        5. Apply a non-increasing isotonic fit to the assembled response.
        6. Return the corrected value at the anchor location.

        This function exposes the central algorithmic idea. The complete
        research implementation's experiment orchestration, caching,
        diagnostics, and result-export workflow are intentionally omitted.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        x_processed, x_original = self._transform(x)
        corrected_predictions = []

        for start in range(0, len(x_processed), batch_size):
            processed_block = x_processed[start:start + batch_size]
            original_block = x_original[start:start + batch_size]

            baseline_at_observed_stress = np.asarray(
                self.regressor.predict(processed_block), dtype=float
            ).reshape(-1)

            # Construct stress-grid queries in the original feature scale,
            # then transform them with the already-fitted preprocessing steps.
            virtual_queries = np.repeat(
                original_block, self.settings.stress_grid_nodes, axis=0
            )
            virtual_queries[:, 0] = np.tile(
                self.stress_grid_, len(original_block)
            )
            virtual_processed = self.preprocessing.transform(virtual_queries)

            stress_profiles = np.asarray(
                self.regressor.predict(virtual_processed), dtype=float
            ).reshape(len(original_block), self.settings.stress_grid_nodes)

            for query, anchor, profile in zip(
                original_block, baseline_at_observed_stress, stress_profiles
            ):
                # Add the observed stress to the grid and retain its baseline
                # prediction as an explicit anchor in the correction profile.
                nodes = np.unique(np.append(self.stress_grid_, query[0]))
                anchor_index = int(np.searchsorted(nodes, query[0]))

                assembled_profile = np.interp(
                    nodes, self.stress_grid_, profile
                )
                assembled_profile[anchor_index] = anchor

                corrected_profile = IsotonicRegression(
                    increasing=False,
                    out_of_bounds="clip",
                ).fit_transform(nodes, assembled_profile)

                corrected_predictions.append(
                    float(corrected_profile[anchor_index])
                )

        return np.asarray(corrected_predictions)


def load_study_dataset(source):
    """
    Dataset interface placeholder.

    The public reference does not include the study's curated data, complete
    source-screening decisions, data validation rules, or workbook structure.
    Implementing this adapter requires a separately prepared and documented
    input table. Supplying a raw database alone is not sufficient to recreate
    the study's full analysis workflow.
    """
    raise NotImplementedError(
        "The study-specific dataset preparation and loading procedure "
        "is intentionally not distributed in this reference."
    )


def describe_evaluation_branches():
    """
    Return a high-level description of the study's separate evaluation tasks.

    This is descriptive metadata, not an executable reproduction protocol.
    """
    return {
        "predictive_performance": (
            "Compare baseline and T1-M1 predictions using regression metrics "
            "over repeated train/test partitions."
        ),
        "physical_consistency": (
            "Probe stress-response curves with other inputs fixed and assess "
            "upward steps before and after correction."
        ),
        "conformal_uncertainty": (
            "Use separate fitting, calibration, and test subsets to assess "
            "prediction-interval coverage and width."
        ),
        "model_interpretation": (
            "Use a model-agnostic SHAP analysis across independent fitted "
            "models to examine feature contributions."
        ),
    }


if __name__ == "__main__":
    print(
        "SFRC methodological reference loaded. "
        "This is not a turnkey reproduction pipeline; see README.md."
    )
