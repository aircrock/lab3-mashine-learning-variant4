"""Сеточный поиск гиперпараметров по валидационной выборке."""

from .evaluation import calculate_metrics
from sklearn.model_selection import ParameterGrid


def select_model(name, model_class, grid, features, targets, Y,
                 train_mask, val_mask, restore_scale):
    """Выбрать модель с наименьшей MAE на validation."""
    best = None
    attempts = []

    for params in ParameterGrid(grid):
        # Для линейного ядра gamma не влияет на результат.
        if (name == 'SVR' and params['kernel'] == 'linear'
                and params['gamma'] != 'scale'):
            continue

        model = model_class(**params).fit(
            features[train_mask], targets[train_mask, 0]
        )
        val_prediction = restore_scale(model.predict(features[val_mask]))
        score = calculate_metrics(Y[val_mask], val_prediction)[0]
        attempts.append([params, score])

        if best is None or score < best[0]:
            best = score, model, params

    _, model, params = best
    return model, params, attempts
