"""Расчет метрик и сохранение результатов экспериментов."""

import csv
import json

from .config import FEATURE_NAMES, RESULTS_DIR, SPLIT_NAMES

import numpy as np


def calculate_metrics(y_true, y_pred):
    """Вычислить MAE, MSE и коэффициент корреляции Пирсона."""
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
    errors = y_true - y_pred

    mae = float(abs(errors).mean())
    mse = float((errors ** 2).mean())
    correlation = None
    if y_pred.std() > 1e-10:
        correlation = float(np.corrcoef(y_true, y_pred)[0, 1])

    return [mae, mse, correlation]


class ExperimentResults:
    """Хранение метрик, прогнозов и параметров всех обученных моделей."""

    def __init__(self, data, correlation_matrix, best_feature_index):
        self.rows = []
        self.predictions = {}
        self.histories = {}
        self.details = {
            'shape': list(data.shape),
            'corr': correlation_matrix.tolist(),
            'feature': FEATURE_NAMES[best_feature_index],
            'splits': {},
            'parameters': {},
            'tuning': {},
            'coefficients': {},
            'horizon_metrics': [],
            'min': data.min(0).tolist(),
            'max': data.max(0).tolist(),
        }

    def record(self, name, mode, horizon, Y, prediction, time_indices,
               masks, params, parameter_count=None):
        _, val_mask, test_mask = masks
        key = f'{name}_{mode}_{horizon}'
        test_metrics = calculate_metrics(Y[test_mask], prediction[test_mask])
        val_metrics = calculate_metrics(Y[val_mask], prediction[val_mask])

        self.rows.append([
            name, horizon, mode, *test_metrics, *val_metrics,
            parameter_count, json.dumps(params, ensure_ascii=False),
        ])
        self.details['parameters'][key] = params
        self.predictions[key] = (time_indices, Y, prediction, masks)

        if horizon == 7:
            for step in range(horizon):
                metrics = calculate_metrics(
                    Y[test_mask, step], prediction[test_mask, step]
                )
                self.details['horizon_metrics'].append([
                    name, mode, step + 1, *metrics,
                ])

    def save(self):
        """Сохранить сводную таблицу, параметры и прогнозы в CSV/JSON."""
        with (RESULTS_DIR / 'metrics.csv').open(
            'w', encoding='utf-8-sig', newline=''
        ) as file:
            writer = csv.writer(file)
            writer.writerow([
                'Method', 'Horizon', 'Scaling', 'MAE test', 'MSE test',
                'R test', 'MAE val', 'MSE val', 'R val', 'NN parameters',
                'Hyperparameters',
            ])
            writer.writerows(self.rows)

        (RESULTS_DIR / 'details.json').write_text(
            json.dumps(self.details, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )

        with (RESULTS_DIR / 'predictions.csv').open(
            'w', encoding='utf-8-sig', newline=''
        ) as file:
            writer = csv.writer(file)
            writer.writerow([
                'model', 'scaling', 'horizon', 'split', 'origin_t',
                'step', 'target_t', 'actual', 'prediction', 'residual',
            ])
            for key, values in self.predictions.items():
                model, mode, horizon = key.split('_')
                time_indices, Y, prediction, masks = values
                for label, mask in zip(SPLIT_NAMES, masks):
                    for i in np.flatnonzero(mask):
                        for j in range(int(horizon)):
                            writer.writerow([
                                model, mode, horizon, label,
                                int(time_indices[i]), j + 1,
                                int(time_indices[i] + j + 1),
                                Y[i, j], prediction[i, j],
                                Y[i, j] - prediction[i, j],
                            ])

    def print_summary(self):
        print('\nИтоговые метрики на test:')
        for row in self.rows:
            metrics = [round(v, 4) if v is not None else '—' for v in row[3:6]]
            print(row[0], row[1], row[2], *metrics)
