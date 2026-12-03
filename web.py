"""Простой веб-интерфейс. С моделью он общается только через HTTP API."""

import math
import os

import requests
import streamlit as st
from dotenv import load_dotenv

from model import FEATURE_NAMES, FEATURE_LABELS

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_USERNAME = os.getenv("API_USERNAME", "student")
API_PASSWORD = os.getenv("API_PASSWORD", "change-this-password")

# Демонстрационные числовые значения из исходного набора признаков.
EXAMPLE = {
    "Area": 10000, "Perimeter": 1000, "MajorAxisLength": 220,
    "MinorAxisLength": 165, "AspectRatio": 1.33, "Eccentricity": 0.66,
    "ConvexArea": 28700, "EquivDiameter": 190, "Extent": 0.27,
    "Solidity": 0.99, "Roundness": 0.96, "Compactness": 0.86,
    "ShapeFactor1": 0.013, "ShapeFactor2": 0.003,
    "ShapeFactor3": 0.74, "ShapeFactor4": 0.10,
}

st.set_page_config(page_title="Классификация фасоли", page_icon="🌱")
st.title("Классификация сортов сухой фасоли")
st.write("Введите 16 числовых характеристик зерна. Нейросеть определит наиболее вероятный сорт.")
st.caption("Вводятся числа, а не фотографии. Интерфейс отправляет их в FastAPI.")

if st.button("Заполнить пример"):
    for name, value in EXAMPLE.items():
        st.session_state[f"field_{name}"] = str(value)

with st.form("bean_form"):
    left, right = st.columns(2)
    values = {}
    for index, name in enumerate(FEATURE_NAMES):
        column = left if index % 2 == 0 else right
        with column:
            values[name] = st.text_input(
                FEATURE_LABELS[name], key=f"field_{name}", placeholder=f"{name}"
            )
    submitted = st.form_submit_button("Определить сорт")

if submitted:
    missing = [name for name, value in values.items() if not value.strip()]
    if missing:
        st.error("Заполните все поля. Не заполнено: " + ", ".join(missing))
    else:
        data = {}
        invalid = []
        for name, value in values.items():
            try:
                number = float(value.replace(",", "."))
                if not math.isfinite(number) or number <= 0:
                    raise ValueError
                data[name] = number
            except ValueError:
                invalid.append(name)
        if invalid:
            st.error("Введите положительные числа в полях: " + ", ".join(invalid))
        else:
            try:
                with st.spinner("Отправляю данные в API и получаю прогноз..."):
                    response = requests.post(
                        f"{API_URL}/predict", json=data,
                        auth=(API_USERNAME, API_PASSWORD), timeout=20,
                    )
                if response.status_code == 200:
                    result = response.json()
                    st.success("Предсказание получено")
                    st.metric("Предсказанный сорт", result["predicted_class"])
                    st.metric("Уверенность", f"{result['confidence'] * 100:.2f}%")
                    st.subheader("Три наиболее вероятных варианта")
                    for item in result["top_k"]:
                        st.write(f"**{item['class']}** — {item['probability'] * 100:.2f}%")
                        st.progress(float(item["probability"]))
                else:
                    message = response.json().get("error", {}).get("message", "Ошибка API")
                    st.error(f"API: {message} (код {response.status_code})")
            except requests.ConnectionError:
                st.error("Не удалось подключиться к API. Сначала запустите python api.py в другом окне.")
            except requests.Timeout:
                st.error("API не ответил вовремя. Попробуйте ещё раз.")
            except requests.RequestException as exc:
                st.error(f"Ошибка запроса: {exc}")

st.divider()
st.caption("Учебная демонстрация классификации по числовым характеристикам набора Dry Bean.")
