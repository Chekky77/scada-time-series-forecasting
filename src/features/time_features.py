"""
Модуль для создания временных признаков
"""

import numpy as np
import pandas as pd


def create_time_features(df):
    """
    Создание временных признаков из datetime

    Параметры:
    ----------
    df : pandas DataFrame с колонкой 'datetime'

    Возвращает:
    ----------
    df : pandas DataFrame с добавленными признаками
    """
    df = df.copy()

    # Базовые временные компоненты
    df['hour'] = df['datetime'].dt.hour
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['day'] = df['datetime'].dt.day
    df['month'] = df['datetime'].dt.month
    df['year'] = df['datetime'].dt.year
    df['quarter'] = df['datetime'].dt.quarter
    df['dayofyear'] = df['datetime'].dt.dayofyear
    df['weekofyear'] = df['datetime'].dt.isocalendar().week.astype(int)

    # Циклические признаки для учета периодичности
    # Час (период 24)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # День недели (период 7)
    df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)

    # Месяц (период 12)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    return df


def get_feature_names():
    """Возвращает список всех временных признаков"""
    return [
        'hour', 'dayofweek', 'day', 'month', 'year', 'quarter',
        'dayofyear', 'weekofyear',
        'hour_sin', 'hour_cos',
        'dayofweek_sin', 'dayofweek_cos',
        'month_sin', 'month_cos'
    ]

print("✅ Модуль time_features.py создан!")
