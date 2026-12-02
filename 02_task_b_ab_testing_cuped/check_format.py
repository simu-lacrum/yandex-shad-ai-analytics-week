"""Validate the CSV contract. No answers for the main task are included."""
from pathlib import Path
from decimal import Decimal, InvalidOperation
import argparse
import csv
import json
import sys

FIELDS = {
    'n_total_plan': (Decimal('0'), Decimal('15')),
    'effect': (Decimal('0.01'), Decimal('20')),
    'ci_low': (Decimal('0.01'), Decimal('15')),
    'ci_high': (Decimal('0.01'), Decimal('15')),
    'complaint_upper_pp': (Decimal('0.001'), Decimal('15')),
    'launch': (Decimal('0'), Decimal('20')),
}
COLUMNS = ['experiment_id', *FIELDS]
DEFAULT_IDS = ['exp_01', 'exp_02', 'exp_03', 'exp_04']

class SubmissionError(ValueError):
    pass

def read_rows(path, columns, id_column, expected_ids):
    """Column and row order may differ; the set and uniqueness are strict."""
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            header = reader.fieldnames or []
            if len(header) != len(set(header)) or set(header) != set(columns):
                raise SubmissionError('Нужны ровно эти колонки: ' + ','.join(columns))
            rows = {}
            for line, row in enumerate(reader, 2):
                if None in row or any(value is None for value in row.values()):
                    raise SubmissionError(f'Строка {line}: неправильное число полей')
                row = {key: value.strip() for key, value in row.items()}
                key = row[id_column]
                if key not in expected_ids:
                    raise SubmissionError(f'Строка {line}: неизвестный {id_column} {key!r}')
                if key in rows:
                    raise SubmissionError(f'Строка {line}: повтор {key}')
                rows[key] = row
            if set(rows) != set(expected_ids):
                missing = sorted(set(expected_ids)-set(rows))
                raise SubmissionError('Нет строк: ' + ', '.join(missing))
            return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        raise SubmissionError(f'Не удалось прочитать CSV: {exc}') from exc

def parse_answers(path, expected_ids=DEFAULT_IDS):
    rows = read_rows(path, COLUMNS, 'experiment_id', expected_ids)
    for key, row in rows.items():
        for field in FIELDS:
            try:
                number = Decimal(row[field])
            except InvalidOperation as exc:
                raise SubmissionError(f'{key}.{field}: требуется число с десятичной точкой') from exc
            if not number.is_finite():
                raise SubmissionError(f'{key}.{field}: пустые поля, NaN и infinity не допускаются')
            if field == 'n_total_plan' and (number != number.to_integral_value() or number < 0):
                raise SubmissionError(f'{key}.{field}: требуется целое неотрицательное число')
            if field == 'launch' and number not in (0, 1):
                raise SubmissionError(f'{key}.launch: требуется 0 или 1')
            row[field] = number
    return rows

def main():
    parser = argparse.ArgumentParser(description='Проверка формата answers.csv; основной score считается у преподавателя.')
    parser.add_argument('submission', type=Path)
    parser.add_argument('--example', action='store_true', help='Проверить формат публичного примера demo_01')
    args = parser.parse_args()
    try:
        rows = parse_answers(args.submission, ['demo_01'] if args.example else DEFAULT_IDS)
    except SubmissionError as exc:
        print(json.dumps({'format_ok':False,'error':str(exc)},ensure_ascii=False))
        return 2
    print(json.dumps({'format_ok':True,'rows':len(rows),
        'message':'Формат верен. Числа и score здесь не проверяются.'},ensure_ascii=False))
    return 0

if __name__ == '__main__':
    sys.exit(main())
