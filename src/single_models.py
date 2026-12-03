"""Сетки гиперпараметров одиночных моделей."""

from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

SINGLE_MODELS = {
    'KNN': (
        KNeighborsRegressor,
        dict(n_neighbors=[1, 3, 5, 10, 20], weights=['uniform', 'distance'], p=[1, 2])
    ),
    'SVR': (
        SVR,
        dict(
            C=[1, 10, 100],
            epsilon=[.01, .1, .5],
            gamma=['scale', .01, .1],
            kernel=['rbf', 'linear']
        )
    ),
    'DecisionTree': (
        DecisionTreeRegressor,
        dict(max_depth=[3, 5, 8, None], min_samples_leaf=[1, 3, 8], random_state=[42])
    )
}
