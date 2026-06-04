"""
Модуль с SARIMA моделью для прогнозирования временных рядов
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')


class SARIMAModel:
    """
    SARIMA модель для прогнозирования временных рядов АСУ ТП

    Параметры подобраны на основе статистического анализа:
    - ADF тест: p-value = 0.0000 (ряд стационарен)
    - ACF/PACF: значимые лаги 1, 2 и сезонность 24 часа

    Модель: SARIMA(2,0,1)x(1,0,1,24)
    """

    def __init__(self, order=(2, 0, 1), seasonal_order=(1, 0, 1, 24)):
        """
        Инициализация модели

        Параметры:
        ----------
        order : tuple (p, d, q) - несезонные параметры
        seasonal_order : tuple (P, D, Q, s) - сезонные параметры
        """
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.results = None

    def fit(self, series):
        """
        Обучение модели

        Параметры:
        ----------
        series : pandas Series с datetime индексом
        """
        self.model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        self.results = self.model.fit(disp=False)
        return self.results

    def predict(self, steps, optimal_shift=20):
        """
        Прогнозирование

        Параметры:
        ----------
        steps : int, количество шагов для прогноза
        optimal_shift : float, оптимальный сдвиг прогноза

        Возвращает:
        ----------
        predictions : numpy array
        """
        if self.results is None:
            raise ValueError("Модель не обучена. Вызовите fit() сначала.")

        forecast = self.results.forecast(steps=steps)
        return forecast.values + optimal_shift

    def get_summary(self):
        """Получение сводки модели"""
        if self.results is None:
            raise ValueError("Модель не обучена.")
        return self.results.summary()

    def plot_diagnostics(self):
        """Построение диагностических графиков"""
        if self.results is None:
            raise ValueError("Модель не обучена.")
        return self.results.plot_diagnostics(figsize=(15, 10))


def find_optimal_shift(model, val_data, shifts_range=range(-50, 51)):
    """
    Поиск оптимального сдвига для минимизации RMSE

    Параметры:
    ----------
    model : обученная SARIMAModel
    val_data : pandas Series с реальными значениями
    shifts_range : range, диапазон перебора сдвигов

    Возвращает:
    ----------
    optimal_shift : float
    best_rmse : float
    """
    from sklearn.metrics import mean_squared_error

    best_rmse = float('inf')
    optimal_shift = 0

    predictions = model.results.forecast(steps=len(val_data))

    for shift in shifts_range:
        shifted_pred = predictions.values + shift
        rmse = np.sqrt(mean_squared_error(val_data, shifted_pred))

        if rmse < best_rmse:
            best_rmse = rmse
            optimal_shift = shift

    return optimal_shift, best_rmse

print("✅ Модуль sarima_model.py создан!")
