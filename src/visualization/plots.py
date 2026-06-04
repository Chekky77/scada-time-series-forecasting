"""
Модуль для создания визуализаций
"""

import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import numpy as np

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def plot_time_series(train, save_path=None):
    """Построение временного ряда"""
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))

    axes[0].plot(train['datetime'], train['target'], alpha=0.7, linewidth=0.8)
    axes[0].set_title('Полный временной ряд', fontsize=14)
    axes[0].set_xlabel('Дата')
    axes[0].set_ylabel('Target')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(train['datetime'][-1000:], train['target'][-1000:], 
                 alpha=0.7, linewidth=0.8, color='green')
    axes[1].set_title('Последние 1000 наблюдений', fontsize=14)
    axes[1].set_xlabel('Дата')
    axes[1].set_ylabel('Target')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_acf_pacf(series, lags=72, save_path=None):
    """Построение ACF и PACF"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    plot_acf(series.dropna(), lags=lags, ax=axes[0])
    axes[0].set_title('Автокорреляционная функция (ACF)', fontsize=14)

    plot_pacf(series.dropna(), lags=lags, ax=axes[1])
    axes[1].set_title('Частичная автокорреляционная функция (PACF)', fontsize=14)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_predictions(actual, predicted, title='Прогноз vs Реальность', save_path=None):
    """Сравнение прогноза с реальными значениями"""
    plt.figure(figsize=(15, 6))
    plt.plot(actual[:300], label='Actual', alpha=0.7, linewidth=1)
    plt.plot(predicted[:300], label='Predicted', alpha=0.7, linewidth=1)
    plt.legend(fontsize=12)
    plt.title(title, fontsize=14)
    plt.xlabel('Index')
    plt.ylabel('Target')
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_feature_importance(importance_df, top_n=15, save_path=None):
    """Визуализация важности признаков"""
    plt.figure(figsize=(10, 8))
    top_features = importance_df.head(top_n)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Most Important Features', fontsize=14)
    plt.gca().invert_yaxis()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

print("✅ Модуль визуализации создан!")
