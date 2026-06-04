"""
Модуль для создания лаговых признаков и скользящих статистик
"""

import numpy as np
import pandas as pd


def create_lag_features(df, target_col='target', lags=[1, 2, 3, 6, 12, 24, 48, 72]):
    """
    Создание лаговых признаков

    Параметры:
    ----------
    df : pandas DataFrame
    target_col : str, имя целевой колонки
    lags : list, список лагов для создания

    Возвращает:
    ----------
    df : pandas DataFrame с лаговыми признаками
    """
    df = df.copy()

    for lag in lags:
        df[f'lag_{lag}'] = df[target_col].shift(lag)

    return df


def create_rolling_features(df, target_col='target', windows=[6, 12, 24, 48]):
    """
    Создание скользящих статистик

    Параметры:
    ----------
    df : pandas DataFrame
    target_col : str, имя целевой колонки
    windows : list, размеры окон для статистик

    Возвращает:
    ----------
    df : pandas DataFrame со скользящими статистиками
    """
    df = df.copy()

    for window in windows:
        shifted = df[target_col].shift(1)
        df[f'rolling_mean_{window}'] = shifted.rolling(window=window).mean()
        df[f'rolling_std_{window}'] = shifted.rolling(window=window).std()
        df[f'rolling_min_{window}'] = shifted.rolling(window=window).min()
        df[f'rolling_max_{window}'] = shifted.rolling(window=window).max()

    return df


def create_seasonal_lags(df, target_col='target', seasonal_periods=[24, 48, 168]):
    """
    Создание сезонных лаговых признаков

    Параметры:
    ----------
    df : pandas DataFrame
    target_col : str, имя целевой колонки
    seasonal_periods : list, сезонные периоды (24ч, 48ч, неделя)
    """
    df = df.copy()

    for period in seasonal_periods:
        df[f'lag_{period}_seasonal'] = df[target_col].shift(period)

    return df


def get_lag_feature_names(lags=[1, 2, 3, 6, 12, 24, 48, 72], 
                          windows=[6, 12, 24, 48],
                          seasonal_periods=[24, 48, 168]):
    """Возвращает список всех лаговых признаков"""
    features = []

    for lag in lags:
        features.append(f'lag_{lag}')

    for window in windows:
        features.extend([
            f'rolling_mean_{window}',
            f'rolling_std_{window}',
            f'rolling_min_{window}',
            f'rolling_max_{window}'
        ])

    for period in seasonal_periods:
        features.append(f'lag_{period}_seasonal')

    return features

print("✅ Модуль lag_features.py создан!")
