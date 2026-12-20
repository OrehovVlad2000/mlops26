from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DEFAULT_BASELINE = Path("sample_predictions/baseline_predictions.csv")
DEFAULT_NEW = Path("sample_predictions/new_predictions.csv")

st.set_page_config(page_title="Анализ предсказаний · mlops26", layout="wide")
st.title("Анализ результатов инференса (Inside Airbnb)")
st.caption("Сравнение распределений предсказанной цены базовой и новой выборок, £")


def load_csv(uploaded_file, default_path):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if default_path.exists():
        return pd.read_csv(default_path)
    return None


def calc_stats(series):
    return {
        "Число объектов": int(series.count()),
        "Среднее, £": round(float(series.mean()), 2),
        "Медиана, £": round(float(series.median()), 2),
        "Стд. отклонение, £": round(float(series.std()), 2),
        "Минимум, £": round(float(series.min()), 2),
        "25-й перцентиль, £": round(float(series.quantile(0.25)), 2),
        "75-й перцентиль, £": round(float(series.quantile(0.75)), 2),
        "95-й перцентиль, £": round(float(series.quantile(0.95)), 2),
        "Максимум, £": round(float(series.max()), 2),
    }


with st.sidebar:
    st.header("Загрузка данных")
    base_file = st.file_uploader("Базовая выборка (CSV)", type="csv")
    new_file = st.file_uploader("Новая выборка (CSV)", type="csv")
    st.info(
        "Если файлы не загружены, используются готовые примеры из `sample_predictions/`."
    )

base_df = load_csv(base_file, DEFAULT_BASELINE)
new_df = load_csv(new_file, DEFAULT_NEW)

if base_df is None:
    st.warning("Загрузите хотя бы один CSV-файл с предсказаниями в боковой панели.")
    st.stop()

numeric_cols = base_df.select_dtypes(include="number").columns.tolist()
default_idx = numeric_cols.index("predicted_price") if "predicted_price" in numeric_cols else 0
pred_col = st.sidebar.selectbox("Столбец с предсказаниями", numeric_cols, index=default_idx)

base_preds = base_df[pred_col].dropna()
new_preds = new_df[pred_col].dropna() if (new_df is not None and pred_col in new_df.columns) else None

st.subheader("Ключевые показатели")
c1, c2, c3, c4 = st.columns(4)

if new_preds is not None:
    c1.metric("Объектов (новая)", len(new_preds), delta=len(new_preds) - len(base_preds))
    c2.metric(
        "Среднее, £",
        f"{new_preds.mean():.2f}",
        delta=f"{new_preds.mean() - base_preds.mean():+.2f}",
    )
    c3.metric(
        "Медиана, £",
        f"{new_preds.median():.2f}",
        delta=f"{new_preds.median() - base_preds.median():+.2f}",
    )
    c4.metric(
        "95-й перцентиль, £",
        f"{new_preds.quantile(0.95):.2f}",
        delta=f"{new_preds.quantile(0.95) - base_preds.quantile(0.95):+.2f}",
    )
else:
    c1.metric("Объектов (базовая)", len(base_preds))
    c2.metric("Среднее, £", f"{base_preds.mean():.2f}")
    c3.metric("Медиана, £", f"{base_preds.median():.2f}")
    c4.metric("95-й перцентиль, £", f"{base_preds.quantile(0.95):.2f}")

st.subheader("Статистики распределения предсказаний")
base_stats = calc_stats(base_preds)
if new_preds is not None:
    new_stats = calc_stats(new_preds)
    stats_df = pd.DataFrame(
        {
            "Базовая": base_stats,
            "Новая": new_stats,
            "Разница (Новая - Базовая)": {
                k: round(new_stats[k] - base_stats[k], 2) for k in base_stats
            },
        }
    )
else:
    stats_df = pd.DataFrame({"Базовая": base_stats})
st.dataframe(stats_df, width="stretch")

st.subheader("Визуализация и сравнение распределений")
col_left, col_right = st.columns(2)

with col_left:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.hist(base_preds, bins=30, density=True, alpha=0.55, label="Базовая", color="#1f77b4")
    ax1.axvline(base_preds.median(), color="#1f77b4", linestyle="--", linewidth=1.5)
    if new_preds is not None:
        ax1.hist(new_preds, bins=30, density=True, alpha=0.55, label="Новая", color="#ff7f0e")
        ax1.axvline(new_preds.median(), color="#ff7f0e", linestyle="--", linewidth=1.5)
    ax1.set_title("Распределение предсказанной цены (пунктир — медиана)")
    ax1.set_xlabel("Предсказанная цена, £")
    ax1.set_ylabel("Плотность")
    ax1.legend()
    st.pyplot(fig1)

with col_right:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    if new_preds is not None:
        ax2.boxplot([base_preds, new_preds], tick_labels=["Базовая", "Новая"], orientation="vertical")
        ax2.set_title("Сравнение распределений (Boxplot)")
    else:
        ax2.boxplot([base_preds], tick_labels=["Базовая"], orientation="vertical")
        ax2.set_title("Распределение предсказаний (Boxplot)")
    ax2.set_ylabel("Предсказанная цена, £")
    st.pyplot(fig2)

if "room_type" in base_df.columns and new_df is not None and "room_type" in new_df.columns:
    st.subheader("Средняя предсказанная цена по типу жилья")
    by_room = pd.DataFrame(
        {
            "Базовая": base_df.groupby("room_type")[pred_col].mean(),
            "Новая": new_df.groupby("room_type")[pred_col].mean(),
        }
    ).round(2)
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    by_room.plot(kind="bar", ax=ax3, color=["#1f77b4", "#ff7f0e"])
    ax3.set_title("Средняя предсказанная цена по room_type")
    ax3.set_xlabel("Тип жилья (room_type)")
    ax3.set_ylabel("Средняя цена, £")
    ax3.tick_params(axis="x", rotation=15)
    st.pyplot(fig3)