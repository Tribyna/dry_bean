"""Архитектура нейросети и общая предобработка данных."""

import numpy as np
import torch
from torch import nn

FEATURE_NAMES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRatio", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "Roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]

CLASS_NAMES = [
    "Barbunya", "Bombay", "Cali", "Dermason", "Horoz", "Seker", "Sira",
]

FEATURE_LABELS = {
    "Area": "Площадь зерна",
    "Perimeter": "Периметр зерна",
    "MajorAxisLength": "Длина большой оси",
    "MinorAxisLength": "Длина малой оси",
    "AspectRatio": "Соотношение осей",
    "Eccentricity": "Эксцентриситет",
    "ConvexArea": "Площадь выпуклой оболочки",
    "EquivDiameter": "Эквивалентный диаметр",
    "Extent": "Отношение площади к ограничивающему прямоугольнику",
    "Solidity": "Отношение площади к выпуклой оболочке",
    "Roundness": "Круглость",
    "Compactness": "Компактность",
    "ShapeFactor1": "Коэффициент формы 1",
    "ShapeFactor2": "Коэффициент формы 2",
    "ShapeFactor3": "Коэффициент формы 3",
    "ShapeFactor4": "Коэффициент формы 4",
}


class BeanClassifier(nn.Module):
    """Та же полносвязная нейросеть, которая использовалась при обучении."""

    def __init__(self, input_size: int = 16, num_classes: int = 7):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(p=0.20),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.10),
            nn.Linear(64, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def fit_standardizer(features: np.ndarray):
    """Вычисляет среднее и стандартное отклонение на обучающей выборке."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Ожидалось {len(FEATURE_NAMES)} признаков")
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def transform_features(features, mean, scale):
    """Одинаково преобразует данные при обучении и при запросе к API."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    mean = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Нужно передать ровно {len(FEATURE_NAMES)} признаков")
    if not np.isfinite(values).all():
        raise ValueError("Есть некорректные числовые значения")
    return ((values - mean) / scale).astype(np.float32)


def transform_record(record: dict, mean, scale):
    """Раскладывает поля запроса в правильном порядке и нормализует их."""
    missing = [name for name in FEATURE_NAMES if name not in record]
    extra = [name for name in record if name not in FEATURE_NAMES]
    if missing:
        raise ValueError("Не заполнены признаки: " + ", ".join(missing))
    if extra:
        raise ValueError("Неизвестные признаки: " + ", ".join(extra))
    values = np.asarray([record[name] for name in FEATURE_NAMES], dtype=np.float32)
    return transform_features(values, mean, scale)
