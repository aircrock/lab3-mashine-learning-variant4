"""Построение графиков исходных данных, прогнозов и ошибок моделей."""

import csv
from pathlib import Path

from .config import (
    FEATURE_NAMES, HORIZONS, NEURAL_MODELS, RESULTS_DIR, SPLIT_NAMES,
    TRAIN_END, VALIDATION_END,
)
from .data_loader import load_data

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.tree import plot_tree

plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.2})

ACTUAL_COLORS = ['#2369a1', '#16836d', '#854b9b']
PREDICTION_COLORS = ['#e48a22', '#ca4b53', '#84532b']
MODEL_NAMES = [
    'LinearPair', 'LinearMultiple', 'Nonlinear', 'KNN', 'SVR', 'DecisionTree',
    'RandomForest', 'Bagging', 'GradientBoosting', 'Perceptron', 'MLP', 'ResNet',
]
MODEL_TITLES = [
    'Парная регрессия', 'Множественная регрессия', 'Нелинейная регрессия',
    'KNN', 'SVR', 'Decision Tree', 'Random Forest', 'Bagging',
    'Gradient Boosting', 'Персептрон', 'MLP', 'ResNet-MLP',
]


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=125, bbox_inches='tight')
    plt.close(fig)


def plot_initial_data(data, correlation_matrix):
    """Исходные признаки и матрица корреляций (рисунки 01 и 02)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(data)
    ax.legend(FEATURE_NAMES + ['y'], ncol=6)
    ax.set(
        xlabel='Индекс t', ylabel='Значение',
        title='Вариант 4: исходные данные',
    )
    save_figure(fig, '01_all_features_and_target.png')

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(correlation_matrix, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(6), FEATURE_NAMES + ['y(t+1)'])
    ax.set_yticks(range(6), FEATURE_NAMES + ['y(t+1)'])
    for i in range(6):
        for j in range(6):
            value = correlation_matrix[i, j]
            ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                    color='white' if abs(value) > 0.75 else 'black')
    fig.colorbar(image, ax=ax)
    ax.set_title('Корреляции Пирсона (train)')
    save_figure(fig, '02_correlation_matrix.png')


def plot_model_result(name, mode, horizon, time_indices, Y, prediction, masks):
    """Индивидуальный прогноз и остатки модели на трех выборках."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    steps = [0] if horizon == 1 else [0, horizon - 1]
    for i, mask in enumerate(masks):
        for step in steps:
            x = time_indices[mask] + step + 1
            label = SPLIT_NAMES[i] + ('' if horizon == 1 else f' h={step + 1}')
            axes[0].plot(x, Y[mask, step], color=ACTUAL_COLORS[i], lw=1,
                         label=label + ' факт')
            axes[0].plot(x, prediction[mask, step], color=PREDICTION_COLORS[i],
                         lw=1, ls='--' if step == 0 else ':',
                         label=label + ' прогноз')
            axes[1].plot(x, Y[mask, step] - prediction[mask, step],
                         lw=1, label=label)

    for ax in axes:
        for boundary in (TRAIN_END, VALIDATION_END):
            ax.axvline(boundary, color='gray', ls='--', lw=0.8)
    axes[0].set(title=f'{name} | {mode} | {horizon} шаг(ов)', ylabel='y')
    axes[1].set(xlabel='Индекс целевого наблюдения', ylabel='y − прогноз')
    axes[1].axhline(0, color='gray', lw=0.8)
    for ax in axes:
        ax.legend(ncol=3, fontsize=7)
    save_figure(fig, f'plots_5_1/{name}_{mode}_{horizon}.png')


def plot_decision_tree(model, name):
    """Единственная дендрограмма: верхние уровни дерева решений."""
    fig, ax = plt.subplots(figsize=(13, 5))
    plot_tree(model, max_depth=3, feature_names=FEATURE_NAMES,
              filled=True, rounded=True, fontsize=7, ax=ax)
    ax.set_title(name + ': дерево, первые 3 уровня')
    save_figure(fig, '04_decision_tree_dendrogram.png')


def plot_learning_curves(histories, details):
    """Кривые функции потерь и MAE для трех архитектур (05 и 06)."""
    mode = 'scaled'
    for horizon in HORIZONS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
        for i, kind in enumerate(NEURAL_MODELS):
            history = np.array(histories[kind, mode, horizon])
            params = details['parameters'][f'{kind}_{mode}_{horizon}']
            for j, columns in enumerate([(1, 2), (3, 4)]):
                ax = axes[j]
                color = ['#e48a22', '#2369a1', '#16836d'][i]
                name = kind + (' (' + params['loss'] + ')' if j == 0 else '')
                ax.plot(history[:, 0], history[:, columns[0]], color=color,
                        label=name + ' Train')
                ax.plot(history[:, 0], history[:, columns[1]], color=color,
                        ls='--', label=name + ' Val')
                ax.set_yscale('log')
                ax.set_title('Функция потерь' if j == 0 else 'MAE')
                ax.set_xlabel('Эпоха')
                ax.legend(fontsize=7)
        filename = ('05_nn_learning_curves_1step.png' if horizon == 1
                    else '06_nn_learning_curves_7step.png')
        save_figure(fig, filename)


def plot_regression_curves(rows, out):
    """Сравнение исходных данных, аппроксимации и прогноза (03)."""
    data = load_data()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for ax, model, title in zip(axes, MODEL_NAMES[:3], MODEL_TITLES[:3]):
        model_rows = sorted(
            [row for row in rows if row['model'] == model and row['horizon'] == '1'],
            key=lambda row: int(row['target_t']),
        )

        # Парная регрессия — в координатах признака e.
        def coordinate(row):
            if model == 'LinearPair':
                return data[int(row['origin_t']), 4]
            return int(row['target_t'])

        ax.scatter([coordinate(row) for row in model_rows],
                   [float(row['actual']) for row in model_rows],
                   s=7, color=ACTUAL_COLORS[0], label='Исходные данные', alpha=0.6)
        styles = [
            ('Train', '-', '#16836d', 'Аппроксимация (Train)'),
            ('Validation', '--', '#e48a22', 'Прогноз (Val/Test)'),
            ('Test', '--', '#e48a22', None),
        ]
        for split, line_style, color, label in styles:
            subset = sorted([row for row in model_rows if row['split'] == split],
                            key=coordinate)
            ax.plot([coordinate(row) for row in subset],
                    [float(row['prediction']) for row in subset],
                    color=color, ls=line_style, lw=1.6, label=label)
        ax.set(xlabel='Признак e' if model == 'LinearPair' else 'Индекс наблюдения',
               ylabel='y(t+1)', title=title)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / '03_regression_approx_curves.png', dpi=180)
    plt.close(fig)


def plot_prediction_grid(rows, out, residual=False):
    """Сводная сетка 4×3 для всех одношаговых моделей (07 или 08)."""
    fig, axes = plt.subplots(4, 3, figsize=(12, 11), sharex=True)
    for ax, model, title in zip(axes.flat, MODEL_NAMES, MODEL_TITLES):
        model_rows = [row for row in rows
                      if row['model'] == model and row['horizon'] == '1']
        for i, split in enumerate(SPLIT_NAMES):
            subset = [row for row in model_rows if row['split'] == split]
            x = [int(row['target_t']) for row in subset]
            if residual:
                ax.plot(x, [float(row['residual']) for row in subset],
                        color=PREDICTION_COLORS[i], lw=0.95)
            else:
                ax.plot(x, [float(row['actual']) for row in subset],
                        color=ACTUAL_COLORS[i], lw=1.15)
                ax.plot(x, [float(row['prediction']) for row in subset],
                        color=PREDICTION_COLORS[i], ls='--', lw=1.15)
        for boundary in (TRAIN_END, VALIDATION_END):
            ax.axvline(boundary, ls='--', color='gray', lw=0.8)
        if residual:
            ax.axhline(0, color='gray', lw=0.7)
        ax.set_title(title, fontsize=11)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2)
        ax.set_xlim(0, 1000)
        for x, label in [(350, 'Train'), (775, 'Val'), (925, 'Test')]:
            ax.text(x, 0.98, label, transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8)

    handles = []
    for i, split in enumerate(SPLIT_NAMES):
        if not residual:
            handles.append(Line2D([0], [0], color=ACTUAL_COLORS[i],
                                  label=split + ' факт'))
        handles.append(Line2D(
            [0], [0], color=PREDICTION_COLORS[i],
            ls='-' if residual else '--',
            label=split + (' ошибка' if residual else ' прогноз'),
        ))
    fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 0.985))
    title = ('Остатки y − ŷ' if residual
             else 'Реальные и прогнозные значения — вариант 4')
    fig.suptitle(title, fontsize=14, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    filename = ('08_template_residuals_all_methods.png' if residual
                else '07_template_predictions_all_methods.png')
    fig.savefig(out / filename, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_multistep_forecast(rows, out):
    """Примеры прогнозов MLP и ResNet на семь шагов (09)."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    test_rows = [row for row in rows
                 if row['horizon'] == '7' and row['split'] == 'Test']
    origins = sorted({int(row['origin_t']) for row in test_rows})
    for i, index in enumerate([15, 65, 115]):
        origin = origins[index]
        color = ACTUAL_COLORS[i]
        for model, line_style, marker in [('MLP', '--', 's'), ('ResNet', ':', '^')]:
            subset = sorted(
                [row for row in test_rows
                 if int(row['origin_t']) == origin and row['model'] == model],
                key=lambda row: int(row['step']),
            )
            if model == 'MLP':
                ax.plot(range(1, 8), [float(row['actual']) for row in subset],
                        color=color, lw=2, marker='o', label=f'Факт (test #{index})')
            ax.plot(range(1, 8), [float(row['prediction']) for row in subset],
                    color=color, ls=line_style, marker=marker,
                    label=f'{model} (test #{index})')
    ax.set(title='Прогноз на 7 шагов вперёд — тестовая выборка',
           xlabel='Горизонт прогноза', ylabel='y(t+k)', xticks=range(1, 8))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out / '09_multistep_7steps_forecast.png', dpi=180)
    plt.close(fig)


def render_summary(out):
    """Построить сводные рисунки на основе сохраненных прогнозов."""
    out = Path(out)
    with (out / 'predictions.csv').open(encoding='utf-8-sig') as file:
        rows = [row for row in csv.DictReader(file) if row['scaling'] == 'scaled']
    plot_regression_curves(rows, out)
    plot_prediction_grid(rows, out)
    plot_prediction_grid(rows, out, residual=True)
    plot_multistep_forecast(rows, out)


if __name__ == '__main__':
    render_summary(RESULTS_DIR)
