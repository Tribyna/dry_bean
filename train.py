"""Загрузка набора данных, обучение и сохранение нейросети."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import (
    BeanClassifier, CLASS_NAMES, FEATURE_NAMES,
    fit_standardizer, transform_features,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dry_bean.csv"
MODEL_PATH = ROOT / "artifacts" / "model.pt"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"


def download_dataset(path=DATA_PATH):
    """Скачивает Dry Bean из UCI, если локального CSV ещё нет."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=602)
    frame = dataset.data.features.copy()
    targets = dataset.data.targets

    # Приводим названия колонок к стандартному виду.
    normalized = {}
    for column in frame.columns:
        key = re.sub(r"[^a-z0-9]", "", str(column).lower())
        if key == "aspectration":
            key = "aspectratio"
        normalized[key] = column

    rename = {}
    for name in FEATURE_NAMES:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key not in normalized:
            raise ValueError(f"В таблице UCI не найден признак {name}")
        rename[normalized[key]] = name
    frame = frame.rename(columns=rename)[FEATURE_NAMES]

    class_lookup = {name.casefold(): name for name in CLASS_NAMES}
    labels = targets.iloc[:, 0].astype("string").str.strip().str.casefold()
    labels = labels.map(class_lookup)
    if labels.isna().any():
        raise ValueError("В датасете встретились неизвестные названия классов")

    frame["Class"] = labels.to_numpy()
    frame = frame.dropna(subset=FEATURE_NAMES + ["Class"])
    if len(frame) < 500 or frame["Class"].nunique() < 3:
        raise ValueError("Датасет не соответствует минимальным требованиям задания")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"Данные сохранены: {path}")
    return path


def load_dataset(path=DATA_PATH):
    """Читает CSV; если файла нет, сначала скачивает его из UCI."""
    path = Path(path)
    if not path.exists():
        download_dataset(path)
    frame = pd.read_csv(path)
    frame = frame[FEATURE_NAMES + ["Class"]].dropna().copy()
    frame["Class"] = frame["Class"].astype(str).str.strip()
    if set(frame["Class"]) - set(CLASS_NAMES):
        raise ValueError("В CSV есть неизвестные классы")
    X = frame[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = frame["Class"].to_numpy(dtype=str)
    if not np.isfinite(X).all():
        raise ValueError("В данных есть некорректные числа")
    return X, y, frame


def split_dataset(X, y, random_state=42):
    """То же разбиение 80/20 и стандартизация, что использовались раньше."""
    X_train, X_test, y_train_names, y_test_names = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    mean, scale = fit_standardizer(X_train)
    X_train = transform_features(X_train, mean, scale)
    X_test = transform_features(X_test, mean, scale)
    class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
    y_train = np.asarray([class_to_index[name] for name in y_train_names], dtype=np.int64)
    y_test = np.asarray([class_to_index[name] for name in y_test_names], dtype=np.int64)
    return X_train, X_test, y_train, y_test, mean, scale


def fit_model(model, X_train, y_train, epochs=100, batch_size=128,
              learning_rate=1e-3, patience=12, random_state=42):
    """То же обучение: AdamW, веса классов, валидация и ранняя остановка."""
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=random_state, stratify=y_train
    )

    counts = np.bincount(y_fit, minlength=len(CLASS_NAMES)).astype(np.float32)
    class_weights = len(y_fit) / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    dataset = TensorDataset(
        torch.tensor(X_fit, dtype=torch.float32),
        torch.tensor(y_fit, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_loss = float("inf")
    best_state = None
    no_improvement = 0

    for epoch in range(epochs):
        model.train()
        batch_losses = []
        for batch_X, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = float(criterion(val_logits, y_val_tensor).item())
            val_accuracy = float((val_logits.argmax(dim=1) == y_val_tensor).float().mean().item())

        history["train_loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        predictions = logits.argmax(dim=1).cpu().numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, labels=np.arange(len(CLASS_NAMES)),
        average="macro", zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=np.arange(len(CLASS_NAMES)))
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "class_names": CLASS_NAMES,
        "confusion_matrix": matrix.tolist(),
    }


def save_checkpoint(model, mean, scale, path=MODEL_PATH):
    """Сохраняет веса и данные, необходимые API для обработки новых значений."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "input_size": len(FEATURE_NAMES),
        "num_classes": len(CLASS_NAMES),
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "scaler_mean": np.asarray(mean, dtype=np.float32).tolist(),
        "scaler_scale": np.asarray(scale, dtype=np.float32).tolist(),
    }, path)
    return path


def run_training():
    X, y, frame = load_dataset()
    X_train, X_test, y_train, y_test, mean, scale = split_dataset(X, y)
    model = BeanClassifier(input_size=len(FEATURE_NAMES), num_classes=len(CLASS_NAMES))
    history = fit_model(model, X_train, y_train, epochs=100, batch_size=128,
                        learning_rate=1e-3, patience=12)
    metrics = evaluate_model(model, X_test, y_test)
    metrics["rows"] = int(len(frame))
    metrics["features"] = len(FEATURE_NAMES)
    metrics["class_distribution"] = {
        str(name): int(count) for name, count in frame["Class"].value_counts().sort_index().items()
    }
    metrics["epochs_completed"] = len(history["train_loss"])
    save_checkpoint(model, mean, scale)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics, history


if __name__ == "__main__":
    result, _ = run_training()
    print("Обучение завершено. Метрики на отложенной тестовой выборке:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
