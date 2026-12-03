"""Экспорт рассчитанных метрик и параметров в Excel."""

import csv
import json
from pathlib import Path

from .config import FEATURE_NAMES, HORIZONS, RESULTS_DIR


def optional_float(value):
    return float(value) if value else None


def read_metrics(path):
    with path.open(encoding='utf-8-sig') as file:
        raw_rows = list(csv.reader(file))
    rows = []
    for row in raw_rows[1:]:
        rows.append([
            row[0], int(row[1]), row[2],
            *[optional_float(value) for value in row[3:9]],
            int(row[9]) if row[9] else None, row[10],
        ])
    return rows


def comparison_rows(rows, horizon):
    names = list(dict.fromkeys(row[0] for row in rows if row[1] == horizon))
    comparison = []
    for name in names:
        raw = next(row for row in rows if row[:3] == [name, horizon, 'raw'])
        scaled = next(row for row in rows if row[:3] == [name, horizon, 'scaled'])
        comparison.append([name, *raw[3:6], *scaled[3:6], raw[9], scaled[9]])
    return comparison


def export(out):
    """Сформировать итоговый файл results_Comparison.xlsx."""
    import xlsxwriter

    out = Path(out)
    rows = read_metrics(out / 'metrics.csv')
    details = json.loads((out / 'details.json').read_text(encoding='utf-8'))

    with xlsxwriter.Workbook(str(out / 'results_Comparison.xlsx')) as workbook:
        header_format = workbook.add_format({
            'bold': True, 'bg_color': '#244668', 'font_color': '#FFFFFF',
            'text_wrap': True, 'valign': 'vcenter',
        })
        number_format = workbook.add_format({'num_format': '0.0000'})

        def write_sheet(name, headers, data, widths, numeric_columns=()):
            sheet = workbook.add_worksheet(name)
            sheet.write_row(0, 0, headers, header_format)
            sheet.set_row(0, 30)
            for i, width in enumerate(widths):
                sheet.set_column(i, i, width)
            for i, row in enumerate(data, 1):
                for j, value in enumerate(row):
                    if value is not None:
                        cell_format = number_format if j in numeric_columns else None
                        sheet.write(i, j, value, cell_format)
            sheet.freeze_panes(1, 0)
            sheet.autofilter(0, 0, len(data), len(headers) - 1)

        write_sheet(
            'Все эксперименты',
            ['Метод', 'Горизонт', 'Масштаб', 'MAE test', 'MSE test', 'R test',
             'MAE val', 'MSE val', 'R val', 'Параметры NN', 'Гиперпараметры'],
            rows, [23, 12, 13, 14, 14, 12, 14, 14, 12, 15, 65], range(3, 9),
        )
        for horizon in HORIZONS:
            write_sheet(
                f'Сравнение {horizon} шаг',
                ['Метод', 'MAE raw', 'MSE raw', 'R raw', 'MAE scaled',
                 'MSE scaled', 'R scaled', 'NN raw', 'NN scaled'],
                comparison_rows(rows, horizon),
                [24, 14, 14, 12, 14, 14, 12, 13, 13], range(1, 7),
            )
        write_sheet(
            'Горизонты 1–7',
            ['Метод', 'Масштаб', 'Шаг', 'MAE test', 'MSE test', 'R test'],
            details['horizon_metrics'], [22, 14, 12, 15, 15, 12], [3, 4, 5],
        )
        labels = FEATURE_NAMES + ['y(t+1)']
        write_sheet(
            'Корреляции', ['Признак', *labels],
            [[label, *row] for label, row in zip(labels, details['corr'])],
            [18] + [13] * 6, range(1, 7),
        )
        write_sheet(
            'Методика', ['Параметр', 'Значение'],
            [
                ['Источник', 'Lab3_Dataset.xlsx, вариант 4, S:X'],
                ['Разбиение', 'Хронологически 70/15/15, без пересечения целевых окон'],
                ['1 шаг (train/val/test)', str(details['splits']['1'])],
                ['7 шагов (train/val/test)', str(details['splits']['7'])],
                ['raw', 'Обучение в исходных единицах'],
                ['scaled', 'StandardScaler только train, обратное преобразование y'],
                ['R', 'Корреляция Пирсона; пусто, если прогноз постоянен'],
                ['7 шагов', 'Метрики по всем 7 выходам совместно; отдельно на листе Горизонты'],
                ['Подбор',
                 'Минимум MAE validation; для scaled NN — MAE в стандартизированных единицах'],
                ['SEED', '42'],
            ],
            [31, 105],
        )


if __name__ == '__main__':
    export(RESULTS_DIR)
