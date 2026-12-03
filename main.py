"""Лабораторная работа № 3, вариант 4. Точка входа проекта."""

from src.config import HORIZONS, NEURAL_MODELS, RESULTS_DIR, SCALING_MODES, SEED

import numpy as np
import torch

from src.base_models import fit_linear_regression, fit_nonlinear_regression
from src.data_loader import load_data, prepare_data, split_data
from src.ensemble_models import ENSEMBLE_MODELS
from src.evaluation import ExperimentResults
from src.model_selection import select_model
from src.neural_nets import train_neural_network
from src.single_models import SINGLE_MODELS
from src.visualization import (
    plot_decision_tree,
    plot_initial_data,
    plot_learning_curves,
    plot_model_result,
    render_summary,
)


def main():
    torch.set_num_threads(1)
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / 'plots_5_1').mkdir(exist_ok=True)

    # 1. Исходные данные и корреляции по обучающей выборке.
    data = load_data()
    X, Y, _, masks = split_data(data, 1)
    train_mask = masks[0]
    correlation_matrix = np.corrcoef(np.c_[X[train_mask], Y[train_mask]].T)
    best_feature_index = int(np.argmax(abs(correlation_matrix[:5, 5])))
    plot_initial_data(data, correlation_matrix)
    print('Корреляции (train):\n', np.round(correlation_matrix, 4), flush=True)

    results = ExperimentResults(data, correlation_matrix, best_feature_index)
    model_specs = {**SINGLE_MODELS, **ENSEMBLE_MODELS}

    # Прогноз на 1 и 7 шагов, с масштабированием и без него.
    for horizon in HORIZONS:
        X, Y, time_indices, masks = split_data(data, horizon)
        train_mask, val_mask, _ = masks
        results.details['splits'][str(horizon)] = [int(mask.sum()) for mask in masks]

        for mode in SCALING_MODES:
            features, targets, restore_scale = prepare_data(X, Y, train_mask, mode)

            def record(name, prediction, params, parameter_count=None):
                results.record(
                    name, mode, horizon, Y, prediction, time_indices,
                    masks, params, parameter_count,
                )
                plot_model_result(
                    name, mode, horizon, time_indices, Y, prediction, masks
                )

            if horizon == 1:
                # 1.4–1.5. Парная и множественная линейные регрессии.
                linear_specs = [
                    ('LinearPair', [best_feature_index]),
                    ('LinearMultiple', list(range(5))),
                ]
                for name, columns in linear_specs:
                    prediction, params, coefficients = fit_linear_regression(
                        features, targets, train_mask, columns, restore_scale
                    )
                    record(name, prediction, params)
                    results.details['coefficients'][f'{name}_{mode}'] = coefficients

                # 1.6. Нелинейная регрессия.
                prediction, params, coefficients, attempts = fit_nonlinear_regression(
                    features, targets, Y, train_mask, val_mask, restore_scale
                )
                record('Nonlinear', prediction, params)
                results.details['coefficients'][f'Nonlinear_{mode}'] = coefficients
                results.details['tuning'][f'Nonlinear_{mode}'] = attempts

                # 2–3. Одиночные и ансамблевые методы.
                for name, (model_class, grid) in model_specs.items():
                    model, params, attempts = select_model(
                        name, model_class, grid, features, targets, Y,
                        train_mask, val_mask, restore_scale,
                    )
                    prediction = restore_scale(model.predict(features))
                    record(name, prediction, params)
                    results.details['tuning'][f'{name}_{mode}'] = attempts
                    if mode == 'scaled' and name == 'DecisionTree':
                        plot_decision_tree(model, name)
                    print(name, mode, results.rows[-1][3:6], flush=True)

            # 4. Нейронные сети для обоих горизонтов.
            for kind in NEURAL_MODELS:
                prediction, params, history, count, attempts = train_neural_network(
                    kind, horizon, features, targets, masks
                )
                record(kind, restore_scale(prediction), params, count)
                results.histories[kind, mode, horizon] = history
                results.details['tuning'][f'{kind}_{mode}_{horizon}'] = attempts
                print(kind, mode, horizon, results.rows[-1][3:6], flush=True)

    # 5. Итоговые графики и экспорт результатов.
    plot_learning_curves(results.histories, results.details)
    results.save()
    render_summary(RESULTS_DIR)

    try:
        from src.export_xlsx import export
        export(RESULTS_DIR)
    except ImportError:
        print('Установите зависимости и запустите python -m src.export_xlsx')

    results.print_summary()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
