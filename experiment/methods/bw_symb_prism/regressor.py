from bw_symb_prism import BWSymbPrismRegressor

est = BWSymbPrismRegressor(
    max_time=30.0,
    max_terms=7,
    random_state=42,
)

hyper_params = [
    {"max_terms": 6, "max_time": 25.0},
    {"max_terms": 7, "max_time": 30.0},
    {"max_terms": 8, "max_time": 35.0},
]


def model(est, X=None):
    feature_names = list(X.columns) if hasattr(X, "columns") else None
    return est.get_model_string(feature_names)


eval_kwargs = {
    "test_params": {
        "max_time": 2.0,
        "max_terms": 5,
    }
}
