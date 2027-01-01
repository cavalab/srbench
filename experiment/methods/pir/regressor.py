"""
SRBench method: PIR (Physics Intermediate Representation) — classical engine.

Importable module for the SRBench harness (imported as `methods.pir`).
Wraps the public, pip-installable classical PIR engine (installed via
algorithms/pir/install.sh) in the interface SRBench expects:

    est                    a scikit-learn-compatible Regressor instance
    model(est, X=None)     returns a sympy-parseable string for the fitted model
    complexity(est)        returns an integer complexity count for the model
    eval_kwargs            method-specific args forwarded to evaluate_model.py

No neural components. Classical PIR engine (unchanged vanilla configuration
below), followed since pir-engine 3.6.0 by its built-in fallback gates
(gates="all"), tried in a fixed order only when the engine's model is not
already exact:

    rational  y = P(x)/Q(x), low-degree polynomials   (accepted only if exact)
    exp       y = C*exp(sum of monomials)              (accepted only if exact)
    noisy     y = C*prod x_j**(p/q), exponents snapped to simple fractions
              (accepted only if its training MSE <= the engine's)

A gate's model replaces the engine's only when it passes its test; any error
inside a gate keeps the engine's model. Thresholds are fixed in the engine.

Since pir-engine 3.7.0, a safeguard (safeguard=True) then compares the final
formula with a ridge-regression linear model and the mean of y: a formula with
training R^2 >= 0.999 is always kept; otherwise the linear model replaces it
only if its 5-fold cross-validated R^2 is higher by more than 0.05, and the
mean is returned if both are below 0. Rules are fixed in the engine.

Since pir-engine 3.8.0, a separability stage (separability=True) runs after
the engine and before the gates, only when the engine's model is not exact: a
deterministic cross-term test looks for a split of the inputs with
y = g(A)*h(B), the parts are solved separately (at most 4 attempts, each on a
fixed 5,000-row subsample), and the product is accepted only if it reproduces
all training rows exactly (max relative error < 1e-6) and beats the engine.
Since 3.9.0 it also handles targets that change sign and, in a late pass after
the gates, factors that are roots or sin/cos terms; acceptance is still exact.

Since pir-engine 3.10.0, a noise-tolerant stage (noise_tolerant=True) runs
after the late separability pass and before the safeguard, only when no model
so far is exact and there are at least 2,000 training rows. It fits separable,
power-law-times-exp and short rational forms on 75% of (at most 20,000) rows,
snaps exponents and coefficient ratios to simple fractions within 3 standard
errors, accepts a form only if it predicts the other 25% within 5% of a
flexible reference model, and replaces the current model only if it predicts
those rows better. Rules are fixed in the engine.

Since pir-engine 3.11.0, a composition family (composition=True) adds laws of
the form C*M(A)*g(k*u): a monomial times one function g of a monomial u, with g
from a fixed library (exp(+-u), 1/(exp(u)-1), 1/(exp(u)+exp(-u)), sin(u),
sin(u)**2, cos(u), arcsin(u), arccos(u), log(u), 1/(1+u), tanh(u),
1/sqrt(1-u**2)) and exponents snapped to simple fractions. On exact data it is
tried only when nothing so far is exact; on noisy data it runs inside the
noise-tolerant stage with the same validated acceptance, and replaces another
accepted form only if its held-out error is at least 2% lower. Rules are fixed
in the engine.

Since pir-engine 3.12.0, four further settings are on: sum_terms (exact laws
that are a sum of 2 to 4 monomials, in y or y**2), dim_groups (dimensionless
groups found from the data; the reduced problem y/M = f(groups) is fitted by
the same engine; exact use only), root_merge (square-root factors in a product
merged into one root; output form only) and comp_nondegenerate (on noisy data a
composition form replaces another accepted form only if it beats the best
single power law on held-out rows by a paired z-score >= 3). sum_terms and
dim_groups need at least 2,000 training rows. Rules are fixed in the engine.

Since pir-engine 3.13.0, two further settings are on: noisy_sums (sums of 2 to
4 monomials on noisy data) and noisy_groups (dimensionless groups found on
noisy data; y/M = f(groups) fitted with the noise-tolerant stages). Both are
fallbacks: tried only when no other noise-tolerant family accepted a form, and
kept only if better on held-out rows by a paired z-score >= 3; both need at
least 2,000 training rows. Rules are fixed in the engine.

Engine: https://github.com/Qazi-pk/physics-engine (MIT, tag v3.13.0)
Software DOI: https://doi.org/10.5281/zenodo.25841283
Paper: https://doi.org/10.5281/zenodo.21351039
"""

import re

import numpy as np

# The classical engine. algorithms/pir/install.sh pip-installs this from the
# public repo at tag v3.13.0.
from physics_engine.sklearn_adapter import PIRRegressor
from sklearn.base import BaseEstimator, RegressorMixin

# --- Vanilla engine config (unchanged since v3.4) -----------------------------
_PIR_VANILLA_CONFIG = dict(
    enforce_dimensions=False,  # blind sweep ran with dim-filter OFF
    allowed_powers=[1, 2],  # powers 1,2 only (structural cap)
    include_pairwise_products=True,  # pairwise on; no 3-var assembly
    use_ransac=True,
    use_residual=True,
    use_sparse=True,
    use_ot_loss=False,
    add_physics_features=False,
)


class PIRClassicRegressor(BaseEstimator, RegressorMixin):
    """Thin sklearn wrapper around the classical PIRRegressor.

    Adds a `random_state` attribute and a guaranteed-valid fallback model so
    that model() never raises even if the inner fit fails. Timeout
    enforcement is left entirely to SRBench's own outer alarm: signal.alarm
    is process-global, so a second SIGALRM set here would silently overwrite
    SRBench's own timeout handler (per gAldeia's review on PR #210). The
    `max_time` constructor kwarg is still accepted, for API compatibility
    with the harness's test_params override, but is currently unused.
    `gates` (pir-engine >= 3.6.0), `safeguard` (>= 3.7.0), `separability`
    (>= 3.8.0), `noise_tolerant` (>= 3.10.0), `composition` (>= 3.11.0),
    `sum_terms`, `dim_groups`, `root_merge`, `comp_nondegenerate` (>= 3.12.0) and
    `noisy_sums`, `noisy_groups` (>= 3.13.0) are
    passed to the engine; they are explicit constructor arguments so that they are
    recorded by get_params().
    """

    def __init__(
        self,
        max_time=3600,
        random_state=None,
        gates="all",
        safeguard=True,
        separability=True,
        noise_tolerant=True,
        composition=True,
        sum_terms=True,
        dim_groups=True,
        root_merge=True,
        comp_nondegenerate=True,
        noisy_sums=True,
        noisy_groups=True,
        **pir_kwargs,
    ):
        self.max_time = max_time
        self.random_state = random_state
        self.gates = gates
        self.safeguard = safeguard
        self.separability = separability
        self.noise_tolerant = noise_tolerant
        self.composition = composition
        self.sum_terms = sum_terms
        self.dim_groups = dim_groups
        self.root_merge = root_merge
        self.comp_nondegenerate = comp_nondegenerate
        self.noisy_sums = noisy_sums
        self.noisy_groups = noisy_groups
        self.pir_kwargs = {**_PIR_VANILLA_CONFIG, **pir_kwargs}

    def _build(self):
        kw = dict(
            self.pir_kwargs,
            gates=self.gates,
            safeguard=self.safeguard,
            separability=self.separability,
            noise_tolerant=self.noise_tolerant,
            composition=self.composition,
            sum_terms=self.sum_terms,
            dim_groups=self.dim_groups,
            root_merge=self.root_merge,
            comp_nondegenerate=self.comp_nondegenerate,
            noisy_sums=self.noisy_sums,
            noisy_groups=self.noisy_groups,
        )
        seed = 0 if self.random_state is None else self.random_state
        try:
            return PIRRegressor(random_state=seed, **kw)
        except TypeError:
            # Engine may not accept random_state; harmless to omit.
            return PIRRegressor(**kw)

    def fit(self, X, y):
        # Guarantee a valid model exists before risking a timeout:
        # constant = mean(y). evaluate_model.py can always score this.
        y_arr = np.asarray(y, dtype=float).ravel()
        self._fallback_expr_ = repr(float(np.mean(y_arr))) if y_arr.size else "0.0"
        self.expr_ = self._fallback_expr_
        self._inner = self._build()

        # No process-level alarm here — SRBench's own outer timeout
        # enforces max_time; see class docstring.
        try:
            self._inner.fit(X, y)
            if hasattr(self._inner, "model"):
                self.expr_ = self._inner.model()
            elif hasattr(self._inner, "expr_"):
                self.expr_ = str(self._inner.expr_)
        except Exception:
            # Keep the constant fallback already stored in self.expr_.
            pass
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if hasattr(self, "_inner") and hasattr(self._inner, "predict"):
            try:
                return self._inner.predict(X)
            except Exception:
                pass
        # Fallback: constant prediction matching the fallback expression.
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        try:
            val = float(self._fallback_expr_)
        except (TypeError, ValueError):
            val = 0.0
        return np.full(n, val, dtype=float)

    def model(self):
        return self.expr_


# The estimator SRBench will fit.
est = PIRClassicRegressor(max_time=3600, random_state=None)


def model(est, X=None):
    """Return a sympy-parseable model string with symbols matching X.columns.

    If the engine already emits dataset column names, the string is returned
    unchanged. Otherwise generic positional names (x_0, x0, X0, ...) are
    remapped to the dataset columns.
    """
    expr = est.model() if hasattr(est, "model") else str(getattr(est, "expr_", "0.0"))

    if X is None or not hasattr(X, "columns"):
        return expr

    cols = list(X.columns)

    # Word-boundary match, not substring: a column literally named "co"
    # must not match inside "cos(x_0)" (per gAldeia's review on PR #210).
    def _col_appears(col_name, s):
        return re.search(r"\b" + re.escape(str(col_name)) + r"\b", s) is not None

    # If any real column name already appears, assume names are correct.
    if any(_col_appears(c, expr) for c in cols):
        return expr

    # Remap generic positional names -> dataset columns.
    # reversed() so 'x_1' doesn't clobber the prefix of 'x_10'.
    for prefix in ("x_", "x", "X_", "X"):
        if re.search(rf"\b{prefix}\d+\b", expr):
            mapping = {f"{prefix}{i}": str(k) for i, k in enumerate(cols)}
            for k, v in reversed(list(mapping.items())):
                expr = re.sub(rf"\b{re.escape(k)}\b", v, expr)
            break
    return expr


def complexity(est):
    """Integer complexity of the fitted model.

    Counts nodes in the expression by splitting on operators and separators,
    following the convention used by other SRBench methods (e.g. gplearn).
    SRBench normally uses SymPy's own complexity first; this is only a
    fallback, but the operator count is included so the fallback is as
    accurate as possible (per gAldeia's review on PR #210).
    """
    expr = model(est)
    if not expr:
        return 0
    # Count operand-like tokens and add back the operators the split removed.
    tokens = re.split(r"[\s\(\),\+\-\*\/\^]+", expr)
    operand_count = len([t for t in tokens if t])
    operator_count = len(re.findall(r"[\+\-\*\/\^]", expr))
    return operand_count + operator_count


# --- forwarded to evaluate_model.py ------------------------------------------
# CRITICAL: scale_x/scale_y MUST be False. SRBench StandardScales X and y by
# default, which destroys the units and exact coefficients PIR depends on.
# `test_params` shortens run-time during CI smoke tests (master-branch signature).
eval_kwargs = {
    "scale_x": False,
    "scale_y": False,
    "test_params": {"max_time": 60},
}
