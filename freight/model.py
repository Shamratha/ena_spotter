"""Hybrid model: structural log-linear regression + gradient-boosted residual correction.

log(rate) = A(x) + B(x)

A: ridge regression with terms that extrapolate in time (linear trend, quarter-end ramp,
   market index) plus smooth distance / weight / geography effects.
B: LightGBM fitted to A's residuals, using only features whose Nov-Dec values lie inside the
   training range. It picks up non-linearities and interactions (weight steps, lane effects).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import TARGET, label_outlier_mask
from .features import GBM_FEATURES, base_features, linear_design

LGB_PARAMS = dict(
    objective="huber", alpha=0.08, learning_rate=0.03, n_estimators=600, num_leaves=15,
    min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0,
)


@dataclass
class HybridRateModel:
    use_trend: bool = True
    use_ramp: bool = True
    use_gbm: bool = True
    trim: float = 0.20  # drop training rows whose |log residual| exceeds this (corrupted labels)
    lgb_params: dict = field(default_factory=lambda: dict(LGB_PARAMS))

    def _design(self, f):
        return linear_design(f, self.use_trend, self.use_ramp)

    def fit(self, df: pd.DataFrame) -> "HybridRateModel":
        df = df[~label_outlier_mask(df)]
        f, y = base_features(df), np.log(df[TARGET])
        keep = pd.Series(True, index=df.index)
        for _ in range(2):  # fit -> trim on residuals -> refit
            self.linear_ = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(self._design(f[keep]), y[keep])
            resid = y - self.linear_.predict(self._design(f))
            keep = resid.abs() < self.trim
        self.n_trimmed_ = int((~keep).sum())
        self.n_train_ = int(keep.sum())
        if self.use_gbm:
            self.gbm_ = lgb.LGBMRegressor(**self.lgb_params).fit(f.loc[keep, GBM_FEATURES], resid[keep])
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        f = base_features(df)
        out = self.linear_.predict(self._design(f))
        if self.use_gbm:
            out = out + self.gbm_.predict(f[GBM_FEATURES])
        return out

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df))

    def linear_coefficients(self, df: pd.DataFrame) -> pd.Series:
        """Coefficients on the original feature scale (for the report)."""
        cols = self._design(base_features(df.head(5))).columns
        scaler, ridge = self.linear_.named_steps["standardscaler"], self.linear_.named_steps["ridge"]
        return pd.Series(ridge.coef_ / scaler.scale_, index=cols)
