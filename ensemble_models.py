"""Сетки гиперпараметров ансамблевых моделей."""

from sklearn.ensemble import (
    BaggingRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)

ENSEMBLE_MODELS = {
    'RandomForest': (
        RandomForestRegressor,
        dict(
            n_estimators=[50, 100],
            max_depth=[5, 10, None],
            min_samples_leaf=[1, 4],
            random_state=[42],
            n_jobs=[1]
        )
    ),
    'Bagging': (
        BaggingRegressor,
        dict(n_estimators=[30, 80], max_samples=[.7, 1.], random_state=[42], n_jobs=[1])
    ),
    'GradientBoosting': (
        GradientBoostingRegressor,
        dict(
            n_estimators=[50, 100, 200],
            max_depth=[1, 2, 3],
            learning_rate=[.05, .1],
            random_state=[42]
        )
    )
}
