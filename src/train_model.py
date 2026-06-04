"""
SCADA Time Series Forecasting - Основной скрипт обучения и прогноза

Использование:
    python train_model.py --train data/train.csv --test data/test.csv --output submissions/submission.csv
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Добавляем src в путь
sys.path.append(str(Path(__file__).parent.parent))

from src.models.sarima_model import SARIMAModel
from src.visualization.plots import plot_time_series, plot_acf_pacf


def load_data(train_path, test_path):
    """Загрузка и подготовка данных"""
    print("📥 Загрузка данных...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    train['datetime'] = pd.to_datetime(train['datetime'])
    test['datetime'] = pd.to_datetime(test['datetime'])
    train = train.sort_values('datetime').reset_index(drop=True)

    print(f"   Train: {train.shape}")
    print(f"   Test: {test.shape}")

    return train, test


def analyze_series(train):
    """Статистический анализ ряда"""
    from statsmodels.tsa.stattools import adfuller

    print("\n📊 Статистический анализ...")

    train_ts = train.set_index('datetime')['target']

    # ADF тест
    adf_result = adfuller(train_ts.dropna())
    print(f"   ADF статистика: {adf_result[0]:.4f}")
    print(f"   ADF p-value: {adf_result[1]:.4f}")
    print(f"   Ряд стационарен: {'✅ Да' if adf_result[1] <= 0.05 else '❌ Нет'}")

    # Базовая статистика
    print(f"\n   Mean: {train_ts.mean():.2f}")
    print(f"   Std: {train_ts.std():.2f}")
    print(f"   Min: {train_ts.min():.0f}")
    print(f"   Max: {train_ts.max():.0f}")

    return train_ts


def train_model(train_ts):
    """Обучение SARIMA модели"""
    print("\n🔄 Обучение SARIMA модели...")
    print("   Модель: SARIMA(2,0,1)x(1,0,1,24)")

    model = SARIMAModel(
        order=(2, 0, 1),
        seasonal_order=(1, 0, 1, 24)
    )

    results = model.fit(train_ts)
    print("   ✅ Модель обучена!")

    return model


def create_submission(test, predictions, output_path):
    """Создание файла submission"""
    print(f"\n💾 Сохранение результатов в {output_path}...")

    submission = pd.DataFrame({
        'id': test['id'],
        'target': predictions
    })

    submission.to_csv(output_path, index=False)
    print(f"   ✅ Сохранено! Размер: {submission.shape}")

    return submission


def main():
    parser = argparse.ArgumentParser(description='SCADA Time Series Forecasting')
    parser.add_argument('--train', type=str, default='../data/train.csv',
                       help='Путь к тренировочным данным')
    parser.add_argument('--test', type=str, default='../data/test.csv',
                       help='Путь к тестовым данным')
    parser.add_argument('--output', type=str, default='../submissions/submission.csv',
                       help='Путь для сохранения submission')
    parser.add_argument('--shift', type=float, default=20.0,
                       help='Оптимальный сдвиг прогноза')
    parser.add_argument('--plots', action='store_true',
                       help='Показать графики')

    args = parser.parse_args()

    # 1. Загрузка данных
    train, test = load_data(args.train, args.test)

    # 2. Анализ
    train_ts = analyze_series(train)

    # 3. Графики (опционально)
    if args.plots:
        print("\n📈 Построение графиков...")
        plot_time_series(train, save_path='../images/time_series.png')
        plot_acf_pacf(train_ts, lags=72, save_path='../images/acf_pacf.png')

    # 4. Обучение
    model = train_model(train_ts)

    # 5. Прогноз
    print(f"\n🔮 Прогнозирование на {len(test)} шагов...")
    print(f"   Оптимальный сдвиг: {args.shift}")
    predictions = model.predict(steps=len(test), optimal_shift=args.shift)

    print(f"   Mean: {predictions.mean():.2f}")
    print(f"   Std: {predictions.std():.2f}")
    print(f"   Min: {predictions.min():.0f}")
    print(f"   Max: {predictions.max():.0f}")

    # 6. Сохранение
    create_submission(test, predictions, args.output)

    print("\n🎉 Готово! Файл submission создан.")


if __name__ == "__main__":
    main()

print("✅ train_model.py создан!")
