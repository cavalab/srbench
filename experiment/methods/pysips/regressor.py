from __future__ import annotations

from pysips import PysipsRegressor
from symbolic_utils import complexity as expression_complexity
from sympy import Symbol, sympify


class BenchmarkPysipsRegressor(PysipsRegressor):
    max_time: float | None

    def fit(self, X, y):
        fit_budget = self.max_time
        if fit_budget is None:
            return super().fit(X, y)

        # Leave time for the sampler to finish its current work and select a model.
        self.max_time = 0.75 * fit_budget
        try:
            return super().fit(X, y)
        finally:
            self.max_time = fit_budget

    @property
    def phis_(self):
        return self._smc_phis

    @phis_.setter
    def phis_(self, values):
        self._smc_phis = values
        # PySIPS 0.3.0 assigns phis_ after sampling, before model selection.
        if values is not None:
            print("SMC sampling finished", flush=True)
            print(f"SMC tempering steps: {len(values) - 1}", flush=True)
            print(f"SMC phi values: {values.tolist()}", flush=True)


est = BenchmarkPysipsRegressor(
    operators=["+", "-", "*", "/", "sin", "exp", "log", "sqrt"],
    num_particles=1000,
    num_mcmc_samples=10,
    target_ess=0.80,
    crossover_pool_size=1000,
    model_selection="mode",
    prior="uniform",
    max_complexity=48,
    opt_restarts=1,
    max_time=3600,
    show_progress_bar=False,
)

hyper_params: list[dict] = []


def complexity(est):
    return expression_complexity(sympify(est.get_expression()))


def model(est, X=None):
    variables = (
        {f"X{i}": Symbol(name) for i, name in enumerate(X.columns)}
        if X is not None
        else {}
    )
    return str(sympify(est.get_expression(), locals=variables))


eval_kwargs = {
    "test_params": {
        "max_complexity": 8,
        "num_particles": 12,
        "num_mcmc_samples": 1,
        "crossover_pool_size": 12,
    }
}
