"""Tabular preprocessing that cannot see the validation or test rows.

Everything that learns a statistic — medians, category levels, means and standard
deviations — is fitted on the training frame only. `transform` is a pure function of
the fitted state, so applying it to a newer block cannot leak newer information
backwards. There is a test that checks a transform on one row returns the same values
whether or not the later rows exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import CATEGORICAL, NUMERIC


class TabularPreprocessor:
    def __init__(self, scale: bool = True, numeric: list[str] | None = None,
                 categorical: list[str] | None = None):
        self.scale = scale
        self.numeric = list(NUMERIC if numeric is None else numeric)
        self.categorical = list(CATEGORICAL if categorical is None else categorical)
        self.medians_: dict[str, float] = {}
        self.levels_: dict[str, list[str]] = {}
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.columns_: list[str] = []

    def fit(self, frame: pd.DataFrame) -> "TabularPreprocessor":
        for col in self.numeric:
            self.medians_[col] = float(frame[col].median())
        for col in self.categorical:
            self.levels_[col] = sorted(frame[col].dropna().unique().tolist())
        self.columns_ = self.numeric + [
            f"{col}={level}" for col in self.categorical for level in self.levels_[col]
        ]
        raw = self._raw(frame)
        self.mean_ = raw.mean(axis=0)
        std = raw.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)
        return self

    def _raw(self, frame: pd.DataFrame) -> np.ndarray:
        num = np.column_stack(
            [frame[col].astype(float).fillna(self.medians_[col]).to_numpy()
             for col in self.numeric]
        )
        cat = np.column_stack(
            [
                (frame[col] == level).to_numpy(dtype=float)
                for col in self.categorical
                for level in self.levels_[col]
            ]
        )
        return np.hstack([num, cat])

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("call fit before transform")
        out = self._raw(frame)
        if self.scale:
            out = (out - self.mean_) / self.std_
        return out.astype(np.float64)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)

    def feature_names(self) -> list[str]:
        return list(self.columns_)

    def state(self) -> dict:
        """Everything learned in `fit`, in a JSON-friendly form."""
        return {
            "scale": self.scale,
            "numeric": self.numeric,
            "categorical": self.categorical,
            "medians": self.medians_,
            "levels": self.levels_,
            "columns": self.columns_,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict) -> "TabularPreprocessor":
        pre = cls(scale=state["scale"], numeric=state["numeric"],
                  categorical=state["categorical"])
        pre.medians_ = {k: float(v) for k, v in state["medians"].items()}
        pre.levels_ = {k: list(v) for k, v in state["levels"].items()}
        pre.columns_ = list(state["columns"])
        pre.mean_ = np.asarray(state["mean"], dtype=float)
        pre.std_ = np.asarray(state["std"], dtype=float)
        return pre


def select_features(frame: pd.DataFrame) -> pd.DataFrame:
    """The model input contract: observable-at-creation columns only."""
    from data import FEATURES

    return frame[FEATURES].copy()
