"""SRBench wrapper for beamfeat (https://github.com/LD-Shell/beamfeat).

beamfeat fits a linear model on standardised constructed features. ``model``
undoes the standardisation and returns the whole equation, coefficients and
intercept included, at full precision and in the dataset's feature names, so
the string evaluates to what ``predict`` returns.

Two differences from calling ``BeamFeatRegressor`` directly, both here:

- A row on which a fitted expression is undefined (log or sqrt of a negative
  value, say, on a test row outside the training range) is predicted as NaN
  by beamfeat, which would make the harness's scorers raise. ``predict``
  returns the training-target mean on such rows instead.
- beamfeat has no time-limit parameter. Its fits take seconds to minutes, far
  inside the harness's limit; a fit that ran longer would be stopped by the
  harness's SIGALRM.
"""

from typing import Any

import numpy as np
import sympy as sp
from beamfeat import BeamFeatRegressor


class BeamFeatSRBench(BeamFeatRegressor):
    def fit(self, X, y):
        # beamfeat calls predict inside fit (its holdout check), where the
        # fallback must not apply, so it is set only once fit has finished.
        self.y_mean_ = None
        super().fit(X, y)
        self.y_mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        prediction = super().predict(X)
        if getattr(self, "y_mean_", None) is None:
            return prediction
        return np.where(np.isfinite(prediction), prediction, self.y_mean_)


est = BeamFeatSRBench(random_state=0)

# SRBench's tuning step picks one of these or the defaults (added by the
# harness) by 3-fold cross-validated R^2 on the training rows. A deeper search
# finds products of three inputs that depth 2 cannot build; a wider beam keeps
# more partial candidates. The screen's FDR level is not tuned.
hyper_params: list[dict[str, Any]] = [
    {"max_depth": [3]},
    {"max_depth": [3], "beam_width": [100]},
]

# beamfeat applies log, sqrt, powers and fitted shifts to the inputs, so the
# inputs must keep their raw values and signs (standardising X makes most of
# them negative) and the reported equation must be in the data's units. It
# standardises its constructed features internally. With an array input it
# names the columns x0, x1, ..., which ``model`` maps to the dataset's names.
eval_kwargs = {"scale_x": False, "scale_y": False, "use_dataframe": False}


def model(est, X=None):
    """The fitted equation as a sympy-parseable string in X's feature names."""
    intercept = float(est.intercept_)
    if est.model_ is None:  # no feature selected: a constant model
        return str(sp.Float(intercept, 17))
    n = est.n_features_in_
    names = (
        [str(c) for c in X.columns] if X is not None else ["x%d" % i for i in range(n)]
    )
    scale = np.where(est.scaler_.scale_ == 0, 1.0, est.scaler_.scale_)
    coefficients = np.asarray(est.coef_, dtype=float).ravel() / scale
    constant = intercept - float(np.sum(coefficients * est.scaler_.mean_))
    expression = sp.Float(constant, 17)
    for coefficient, feature in zip(coefficients, est.to_sympy()):
        if coefficient != 0:
            expression += sp.Float(float(coefficient), 17) * feature
    # beamfeat's symbols are named x0, x1, ...; rename all at once, so a
    # dataset whose own columns are called x1, x2, ... is not renamed twice.
    rename = {s: sp.Symbol(names[int(s.name[1:])]) for s in expression.free_symbols}
    return str(expression.xreplace(rename))
