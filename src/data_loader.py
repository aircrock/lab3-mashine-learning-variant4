"""Загрузка датасета, сдвиг целевой переменной и масштабирование."""

import xml.etree.ElementTree as ET
import zipfile

from .config import DATASET_PATH, TRAIN_END, VALIDATION_END

import numpy as np
from sklearn.preprocessing import StandardScaler


def load_data():
    """Прочитать пять признаков и целевую переменную варианта 4."""
    namespace = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

    # XLSX хранит данные листа в XML. Вариант 4 занимает столбцы S–X.
    with zipfile.ZipFile(DATASET_PATH) as workbook:
        worksheet = ET.fromstring(workbook.read('xl/worksheets/sheet1.xml'))
        rows = worksheet.findall('s:sheetData/s:row', namespace)
        shared_strings = [
            ''.join(element.itertext())
            for element in ET.fromstring(workbook.read('xl/sharedStrings.xml'))
        ]
        variant_cell = rows[0].find("s:c[@r='S1']/s:v", namespace)
        assert shared_strings[int(variant_cell.text)] == 'Вариант 4'

        data = []
        for row in rows[2:]:
            cells = {
                cell.attrib['r']: cell.findtext('s:v', namespaces=namespace)
                for cell in row
            }
            row_number = row.attrib['r']
            data.append([float(cells[column + row_number]) for column in 'STUVWX'])

    data = np.array(data)
    assert np.isfinite(data).all()
    return data


def split_data(data, horizon):
    """Сформировать пары X(t), Y(t+1..t+h) и маски трех выборок."""
    time_indices = np.arange(len(data) - horizon)
    X = data[time_indices, :5]
    Y = np.stack(
        [data[time_indices + step, 5] for step in range(1, horizon + 1)],
        axis=1,
    )

    # Целевое окно должно целиком принадлежать одной выборке.
    train_mask = time_indices + horizon < TRAIN_END
    val_mask = (time_indices + 1 >= TRAIN_END) & (
        time_indices + horizon < VALIDATION_END
    )
    test_mask = time_indices + 1 >= VALIDATION_END
    return X, Y, time_indices, [train_mask, val_mask, test_mask]


def prepare_data(X, Y, train_mask, mode):
    """Масштабировать по train и вернуть функцию восстановления шкалы y."""
    feature_scaler = StandardScaler().fit(X[train_mask])
    target_scaler = StandardScaler().fit(Y[train_mask])
    features = feature_scaler.transform(X) if mode == 'scaled' else X
    targets = target_scaler.transform(Y) if mode == 'scaled' else Y
    horizon = Y.shape[1]

    def restore_scale(prediction):
        prediction = np.asarray(prediction).reshape(-1, horizon)
        if mode == 'scaled':
            return target_scaler.inverse_transform(prediction)
        return prediction

    return features, targets, restore_scale
