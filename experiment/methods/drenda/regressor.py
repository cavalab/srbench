from drenda_leis import DrendaRegressor

# The harness sets max_time from its time limit. Drenda needs no hyperparameter tuning.
est = DrendaRegressor(max_time=8 * 60 * 60, random_state=0)


def model(est, X=None):
    """sympy-compatible string, using the column names of X (DrendaRegressor already maps them)."""
    return est.model_


def complexity(est):
    import sympy

    return sum(1 for _ in sympy.preorder_traversal(sympy.sympify(est.model_)))


# Drenda recovers exact constants, so it must see the data unscaled.
eval_kwargs = {"scale_x": False, "scale_y": False}
