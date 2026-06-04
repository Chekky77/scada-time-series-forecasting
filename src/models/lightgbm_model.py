"""
Модуль с LightGBM моделью для прогнозирования временных рядов
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error


class LightGBMModel:
    """
    LightGBM модель с лаговыми признаками для временных рядов
    """

    def __init__(self, params=None):
        """
        Инициализация модели

        Параметры:
        ----------
        params : dict, параметры LightGBM
        """
        self.params = params or {
            'objective': 'regression',
            'metric': 'rmse',
            'n_estimators': 500,
            'learning_rate': 0.01,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': -1
        }
        self.model = None
        self.feature_names = None

    def fit(self, X, y, feature_names=None):
        """
        Обучение модели

        Параметры:
        ----------
        X : pandas DataFrame, признаки
        y : pandas Series, целевая переменная
        feature_names : list, список признаков (опционально)
        """
        self.feature_names = feature_names or list(X.columns)
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X[self.feature_names], y)
        return self

    def predict(self, X):
        """
        Прогнозирование

        Параметры:
        ----------
        X : pandas DataFrame, признаки

        Возвращает:
        ----------
        predictions : numpy array
        """
        if self.model is None:
            raise ValueError("Модель не обучена. Вызовите fit() сначала.")
        return self.model.predict(X[self.feature_names])

    def get_feature_importance(self):
        """Получение важности признаков"""
        if self.model is None:
            raise ValueError("Модель не обучена.")

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df


def sequential_predict(model, test_features, last_values, feature_names,
                       lag_features, rolling_windows, seasonal_lags):
    """
    Последовательное предсказание с обновлением лагов

    Параметры:
    ----------
    model : обученная LightGBMModel
    test_features : DataFrame с тестовыми признаками
    last_values : list, последние значения из train
    feature_names : list, имена всех признаков
    lag_features : list, имена лаговых признаков
    rolling_windows : list, размеры окон
    seasonal_lags : list, сезонные периоды

    Возвращает:
    ----------
    predictions : numpy array
    """
    predictions = []
    history = list(last_values)

    for i in range(len(test_features)):
        row = test_features.iloc[i:i+1].copy()

        # Обновляем лаги
        for lag_name in lag_features:
            lag = int(lag_name.split('_')[1])
            if len(history) >= lag:
                row[lag_name] = history[-lag]

        # Обновляем скользящие статистики
        for window in rolling_windows:
            if len(history) >= window:
                wv = history[-window:]
                row[f'rolling_mean_{window}'] = np.mean(wv)
                row[f'rolling_std_{window}'] = np.std(wv) if len(wv) > 1 else 0
                row[f'rolling_min_{window}'] = np.min(wv)
                row[f'rolling_max_{window}'] = np.max(wv)

        # Обновляем сезонные лаги
        for period in seasonal_lags:
            if len(history) >= period:
                row[f'lag_{period}_seasonal'] = history[-period]

        # Предсказание
        pred = model.predict(row)[0]
        predictions.append(pred)
        history.append(pred)

    return np.array(predictions)

print("✅ Модуль lightgbm_model.py создан!")
