"""Общие настройки лабораторной работы."""

import os
from pathlib import Path

# Ограничиваем число потоков для воспроизводимости экспериментов.
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / 'data' / 'Lab3_Dataset.xlsx'
RESULTS_DIR = PROJECT_ROOT / 'results'
FEATURE_NAMES = ['a', 'b', 'c', 'd', 'e']
SPLIT_NAMES = ['Train', 'Validation', 'Test']

TRAIN_END = 700
VALIDATION_END = 850
HORIZONS = (1, 7)
SCALING_MODES = ('raw', 'scaled')
NEURAL_MODELS = ('Perceptron', 'MLP', 'ResNet')
