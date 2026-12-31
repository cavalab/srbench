"""SRBench wrapper for beamfeat (https://github.com/LD-Shell/beamfeat).

beamfeat fits a linear model on constructed features. ``model`` returns the
whole equation, coefficients and intercept included, on the raw inputs, at
full precision and in the dataset's feature names.

What this wrapper adds to ``BeamFeatRegressor``, and one note:

- A row on which a fitted expression is undefined (log or sqrt of a negative
  value, say, on a test row outside the training range) is predicted as NaN
  by beamfeat, which would make the harness's scorers raise. ``predict``
  returns the training-target mean on such rows instead.
- ``categorical_columns="auto"`` (a tuning option, below) names for beamfeat
  the columns that look like category codes, found on the rows being fitted:
  whole numbers with 3 to 20 values and, on average, at least 10 rows per
  value. beamfeat then adds one indicator [x = c] per value beside the
  column. Whether to use it is left to the tuning step's cross-validation.
- beamfeat has no time-limit parameter. Its fits take seconds to minutes, far
  inside the harness's limit; a fit that ran longer would be stopped by the
  harness's SIGALRM.
"""

from typing import Any

import numpy as np
import sympy as sp
from beamfeat import BeamFeatRegressor
from beamfeat.search import DEFAULT_FITTED


def category_columns(X, max_levels=20, min_rows_per_level=10):
    """Positions of the columns that look like category codes: whole numbers,
    3 to max_levels values, and on average at least min_rows_per_level rows
    per value. A column with 2 values is its own indicator and is left out."""
    X = np.asarray(X, dtype=float)
    found = []
    for j in range(X.shape[1]):
        column = X[:, j][np.isfinite(X[:, j])]
        levels = np.unique(column)
        if (
            np.all(column == np.round(column))
            and 3 <= len(levels) <= max_levels
            and len(column) >= min_rows_per_level * len(levels)
        ):
            found.append(j)
    return found


class BeamFeatSRBench(BeamFeatRegressor):
    categorical_columns: Any  # a list of positions, None, or "auto" (here)

    def fit(self, X, y):
        # beamfeat calls predict inside fit (its holdout check), where the
        # fallback must not apply, so it is set only once fit has finished.
        self.y_mean_ = None
        # beamfeat reads categorical_columns only while fitting: "auto" is
        # replaced by the columns found on these rows for this fit, and the
        # parameter keeps its value.
        spec = self.categorical_columns
        if isinstance(spec, str) and spec == "auto":
            self.categorical_columns_found_ = category_columns(X)
            self.categorical_columns = self.categorical_columns_found_ or None
        try:
            super().fit(X, y)
        finally:
            self.categorical_columns = spec
        self.y_mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        prediction = super().predict(X)
        if getattr(self, "y_mean_", None) is None:
            return prediction
        return np.where(np.isfinite(prediction), prediction, self.y_mean_)


# The defaults search to depth 2 and fit constants in exp(a*x), x^a, 1/(x + a)
# and log(x + a). Depth 3 also reaches products of three inputs, and these
# operators add sin(a*x) and cos(a*x). The FDR level is beamfeat's default.
WITH_TRIG = (*DEFAULT_FITTED, "sin_scaled", "cos_scaled")

est = BeamFeatSRBench(max_depth=3, fitted_ops=WITH_TRIG, random_state=0)

# SRBench's tuning step (optimize_model.py on the srbench_2025 branch) picks one
# of these or est's own settings, which it adds, by 3-fold cross-validated R^2 on
# the training rows. All of these leave out sin and cos; they vary the depth, the
# number of partial candidates kept (beam_width), and indicators for columns that
# look like category codes (on data without such columns, the same fit as the
# entry without them).
PLAIN: dict[str, Any] = {"fitted_ops": [tuple(DEFAULT_FITTED)]}
hyper_params: list[dict[str, Any]] = [
    {**PLAIN, "max_depth": [3]},
    {**PLAIN, "max_depth": [3], "beam_width": [100]},
    {**PLAIN, "max_depth": [2], "categorical_columns": ["auto"]},
    {**PLAIN, "max_depth": [3], "categorical_columns": ["auto"]},
    {
        **PLAIN,
        "max_depth": [3],
        "beam_width": [100],
        "categorical_columns": ["auto"],
    },
    {**PLAIN, "max_depth": [2]},
]

# beamfeat applies log, sqrt, powers and fitted shifts to the inputs, so the
# inputs must keep their raw values and signs (standardising X makes most of
# them negative) and the reported equation must be in the data's units. It
# standardises its constructed features internally. With an array input it
# names the columns x0, x1, ..., which ``model`` maps to the dataset's names.
eval_kwargs = {"scale_x": False, "scale_y": False, "use_dataframe": False}


def model(est, X=None):
    """The fitted equation as a sympy-parseable string in X's feature names."""
    expression = est.sympy_equation(simplify=True)
    names = (
        [str(c) for c in X.columns]
        if X is not None
        else ["x%d" % i for i in range(est.n_features_in_)]
    )
    # beamfeat's symbols are named x0, x1, ...; rename all at once, so a
    # dataset whose own columns are called x1, x2, ... is not renamed twice.
    rename = {s: sp.Symbol(names[int(s.name[1:])]) for s in expression.free_symbols}
    return str(expression.xreplace(rename))
