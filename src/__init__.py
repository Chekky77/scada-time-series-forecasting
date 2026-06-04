"""
SCADA Time Series Forecasting - Source Package

Решение для прогнозирования временных рядов АСУ ТП
с использованием SARIMA модели.
"""

from .models import SARIMAModel, LightGBMModel
from .features import (
    create_time_features,
    create_lag_features,
    create_rolling_features,
    create_seasonal_lags
)
from .visualization import (
    plot_time_series,
    plot_acf_pacf,
    plot_predictions,
    plot_feature_importance
)

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "SCADA Time Series Forecasting Solution"

print("✅ __init__.py для src создан!")
