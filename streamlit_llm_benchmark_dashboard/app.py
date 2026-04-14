from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


st.set_page_config(layout="wide", page_title="LLM Benchmark Dashboard")


# Пути к локальным файлам по умолчанию. Позже их можно заменить через загрузчик в интерфейсе.
DEFAULT_GOLD_PATH = Path("/Users/sanzarajtzanov/Downloads/goldset_1000_anonSan.csv")
DEFAULT_BENCHMARK_PATH = Path("/Users/sanzarajtzanov/Downloads/gemini_benchmark_500_v3.csv")
LABELS = ["include", "exclude", "borderline"]


def inject_styles() -> None:
    """Добавляет легкие стили, чтобы дашборд выглядел чище и современнее."""
    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top right, rgba(42, 157, 143, 0.14), transparent 22%),
                    radial-gradient(circle at left top, rgba(233, 196, 106, 0.18), transparent 28%),
                    linear-gradient(180deg, #f8f5ef 0%, #f4efe5 100%);
            }
            .block-container {
                padding-top: 1.8rem;
                padding-bottom: 2rem;
            }
            .custom-card {
                background: rgba(255, 255, 255, 0.82);
                border: 1px solid rgba(38, 70, 83, 0.10);
                border-radius: 18px;
                padding: 18px 20px;
                box-shadow: 0 10px 30px rgba(38, 70, 83, 0.06);
                backdrop-filter: blur(6px);
                min-height: 120px;
            }
            .custom-card h4 {
                margin: 0 0 8px 0;
                color: #264653;
                font-size: 0.96rem;
            }
            .custom-card .value {
                font-size: 2rem;
                font-weight: 700;
                color: #0f172a;
                margin-bottom: 6px;
            }
            .custom-card .caption {
                color: #475569;
                font-size: 0.9rem;
            }
            .hero-box {
                background: linear-gradient(135deg, rgba(38, 70, 83, 0.96), rgba(42, 157, 143, 0.92));
                color: white;
                border-radius: 22px;
                padding: 22px 26px;
                box-shadow: 0 18px 40px rgba(38, 70, 83, 0.18);
                margin-bottom: 1rem;
            }
            .hero-box h2 {
                margin: 0 0 8px 0;
                color: white;
            }
            .hero-box p {
                margin: 0;
                color: rgba(255, 255, 255, 0.92);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(title: str, value: str, caption: str) -> None:
    """Рендерит небольшую карточку со статистикой."""
    st.markdown(
        f"""
        <div class="custom-card">
            <h4>{title}</h4>
            <div class="value">{value}</div>
            <div class="caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_csv_data(gold_source, benchmark_source) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загружает CSV-файлы и возвращает два датафрейма."""
    gold_df = pd.read_csv(gold_source)
    benchmark_df = pd.read_csv(benchmark_source)
    return gold_df, benchmark_df


def normalize_text(value) -> str:
    """Приводит текстовые поля к безопасному строковому виду для вывода."""
    if pd.isna(value):
        return "Описание отсутствует."
    text = str(value).strip()
    return text if text else "Описание отсутствует."


def build_merged_dataframe(gold_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> pd.DataFrame:
    """Объединяет эталонную разметку и предсказания модели по video_id."""
    merged_df = gold_df.merge(
        benchmark_df,
        on="video_id",
        how="inner",
        suffixes=("_gold", "_gemini"),
    )

    merged_df["annotator_label"] = merged_df["annotator_label"].astype(str).str.strip().str.lower()
    merged_df["decision"] = merged_df["decision"].astype(str).str.strip().str.lower()
    merged_df["confidence"] = pd.to_numeric(merged_df["confidence"], errors="coerce").fillna(0.0)
    merged_df["is_match"] = merged_df["annotator_label"] == merged_df["decision"]

    merged_df["Текст_фрагмента"] = merged_df.apply(
        lambda row: normalize_text(row["description_gold"])
        if normalize_text(row["description_gold"]) != "Описание отсутствует."
        else normalize_text(row["title_gold"]),
        axis=1,
    )

    return merged_df


def calculate_metrics(source_df: pd.DataFrame) -> dict[str, float]:
    """Считает macro-метрики по трем классам."""
    y_true = source_df["annotator_label"]
    y_pred = source_df["decision"]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    accuracy = float((y_true == y_pred).mean())

    return {
        "F1-Score": round(f1, 3),
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "Accuracy": round(accuracy, 3),
    }


def build_metrics_dataframe(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Готовит leaderboard по нескольким аналитическим срезам Gemini."""
    subsets = [
        ("Gemini 3.1 Flash Lite | Все данные", merged_df),
        ("Gemini 3.1 Flash Lite | Confidence >= 0.90", merged_df[merged_df["confidence"] >= 0.90]),
        (
            "Gemini 3.1 Flash Lite | Explicit anchor",
            merged_df[merged_df["migration_anchor"].fillna("").astype(str).str.lower() == "explicit"],
        ),
    ]

    rows = []
    for model_name, subset_df in subsets:
        if subset_df.empty:
            continue
        metrics = calculate_metrics(subset_df)
        rows.append(
            {
                "Модель": model_name,
                "F1-Score": metrics["F1-Score"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
                "Accuracy": metrics["Accuracy"],
                "Объектов": len(subset_df),
            }
        )

    return pd.DataFrame(rows).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)


def build_confusion_dataframe(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Формирует таблицу для матрицы ошибок."""
    matrix = confusion_matrix(
        merged_df["annotator_label"],
        merged_df["decision"],
        labels=LABELS,
    )
    return pd.DataFrame(matrix, index=LABELS, columns=LABELS)


def render_prediction_result(title: str, value: str, gold_label: str) -> None:
    """Подсвечивает совпадение или ошибку модели."""
    st.markdown(f"**{title}**")
    if value == gold_label:
        st.success(f"Совпадает: {value}")
    else:
        st.error(f"Не совпадает: {value}")


inject_styles()

st.markdown(
    """
    <div class="hero-box">
        <h2>Дашборд LLM-бенчмарка</h2>
        <p>Сравнение Gold Set и предсказаний Gemini по корпусу видео о миграции, этничности и социальной проблематике.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header("Источник данных")
    st.caption("По умолчанию используются локальные CSV из папки Downloads. При желании их можно заменить прямо здесь.")

    uploaded_gold = st.file_uploader("Gold Set (CSV)", type="csv")
    uploaded_benchmark = st.file_uploader("Benchmark Gemini (CSV)", type="csv")

    gold_source = uploaded_gold if uploaded_gold is not None else DEFAULT_GOLD_PATH
    benchmark_source = uploaded_benchmark if uploaded_benchmark is not None else DEFAULT_BENCHMARK_PATH

    st.markdown("**Текущие источники**")
    st.write(f"Gold Set: `{gold_source}`")
    st.write(f"Benchmark: `{benchmark_source}`")


if not DEFAULT_GOLD_PATH.exists() and uploaded_gold is None:
    st.error("Не найден файл Gold Set по умолчанию. Загрузите CSV через боковую панель.")
    st.stop()

if not DEFAULT_BENCHMARK_PATH.exists() and uploaded_benchmark is None:
    st.error("Не найден файл Gemini Benchmark по умолчанию. Загрузите CSV через боковую панель.")
    st.stop()


gold_df, benchmark_df = load_csv_data(gold_source, benchmark_source)
merged_df = build_merged_dataframe(gold_df, benchmark_df)
df_metrics = build_metrics_dataframe(merged_df)
confusion_df = build_confusion_dataframe(merged_df)


# Создаем отдельный датафрейм в логике исходного задания.
df_data = (
    merged_df[
        [
            "item_id",
            "video_id",
            "title_gold",
            "Текст_фрагмента",
            "annotator_label",
            "decision",
            "confidence",
            "migration_anchor",
            "reason",
            "annotator_notes",
        ]
    ]
    .rename(
        columns={
            "item_id": "ID",
            "title_gold": "Заголовок",
            "annotator_label": "Gold_Label",
            "decision": "LLM Model",
            "confidence": "Confidence",
            "migration_anchor": "Migration_Anchor",
            "reason": "Reason",
            "annotator_notes": "Annotator_Notes",
        }
    )
    .copy()
)


overall_metrics = calculate_metrics(merged_df)
match_count = int(merged_df["is_match"].sum())
mismatch_count = int((~merged_df["is_match"]).sum())

top_cols = st.columns(4)
with top_cols[0]:
    render_info_card("Общая выборка", str(len(merged_df)), "Объектов с пересечением между Gold Set и Gemini")
with top_cols[1]:
    render_info_card("Совпадения", str(match_count), "Количество случаев, где Gemini совпал с эталоном")
with top_cols[2]:
    render_info_card("Ошибки", str(mismatch_count), "Количество расхождений между Gold и Gemini")
with top_cols[3]:
    render_info_card("Macro F1", f'{overall_metrics["F1-Score"]:.3f}', "Итоговая macro F1 по трем классам")


tab1, tab2, tab3 = st.tabs(["🏆 Leaderboard", "🔍 Data Viewer", "📊 Error Analysis"])


with tab1:
    st.subheader("Таблица лидеров по аналитическим срезам Gemini")
    st.caption("Сейчас подключен один реальный benchmark Gemini, поэтому ниже показаны три сопоставимых среза качества, а не три разные модели.")

    st.dataframe(
        df_metrics,
        use_container_width=True,
        hide_index=True,
        column_config={
            "F1-Score": st.column_config.NumberColumn(format="%.3f"),
            "Precision": st.column_config.NumberColumn(format="%.3f"),
            "Recall": st.column_config.NumberColumn(format="%.3f"),
            "Accuracy": st.column_config.NumberColumn(format="%.3f"),
            "Объектов": st.column_config.NumberColumn(format="%d"),
        },
    )

    st.markdown("### Ключевые значения F1-Score")
    metric_cols = st.columns(min(3, len(df_metrics)))

    for col, (_, row) in zip(metric_cols, df_metrics.iterrows()):
        with col:
            st.metric(
                label=row["Модель"],
                value=f'{row["F1-Score"]:.3f}',
                help=f'Precision: {row["Precision"]:.3f} | Recall: {row["Recall"]:.3f}',
            )


with tab2:
    st.subheader("Просмотр конкретной записи")
    st.caption("Для удобства можно отфильтровать только ошибки, чтобы быстрее смотреть проблемные кейсы.")

    only_errors = st.checkbox("Показывать только несовпадения с Gold Label", value=False)
    viewer_df = df_data[df_data["Gold_Label"] != df_data["LLM Model"]] if only_errors else df_data

    selected_id = st.selectbox("Выберите ID записи", options=viewer_df["ID"].tolist())
    selected_row = viewer_df.loc[viewer_df["ID"] == selected_id].iloc[0]
    gold_label = selected_row["Gold_Label"]
    llm_label = selected_row["LLM Model"]

    title_col, meta_col = st.columns([3, 1.2])
    with title_col:
        st.markdown("### Заголовок")
        st.write(selected_row["Заголовок"])
    with meta_col:
        st.markdown("### Метаданные")
        st.write(f"**Video ID:** `{selected_row['video_id']}`")
        st.write(f"**Confidence:** `{selected_row['Confidence']:.2f}`")
        st.write(f"**Anchor:** `{selected_row['Migration_Anchor']}`")

    st.markdown("### Текстовый фрагмент")
    st.info(selected_row["Текст_фрагмента"])

    compare_cols = st.columns(4)
    with compare_cols[0]:
        st.markdown("**Gold Label**")
        st.success(f"Эталон: {gold_label}")
    with compare_cols[1]:
        render_prediction_result("Gemini Label", llm_label, gold_label)
    with compare_cols[2]:
        st.markdown("**Пояснение Gemini**")
        if gold_label == llm_label:
            st.success(normalize_text(selected_row["Reason"]))
        else:
            st.warning(normalize_text(selected_row["Reason"]))
    with compare_cols[3]:
        st.markdown("**Комментарий аннотатора**")
        note_text = normalize_text(selected_row["Annotator_Notes"])
        if gold_label == llm_label:
            st.info(note_text)
        else:
            st.warning(note_text)


with tab3:
    st.subheader("Анализ ошибок")
    st.write("Здесь будет матрица ошибок (Confusion Matrix)")

    st.markdown("### Матрица ошибок")
    st.dataframe(confusion_df, use_container_width=True)

    st.markdown("### Сравнение метрик")
    chart_data = df_metrics.set_index("Модель")[["F1-Score", "Precision", "Recall", "Accuracy"]]
    st.bar_chart(chart_data)

    st.markdown("### Примеры расхождений")
    mismatch_preview = df_data[df_data["Gold_Label"] != df_data["LLM Model"]][
        ["ID", "Заголовок", "Gold_Label", "LLM Model", "Confidence", "Migration_Anchor"]
    ].head(20)
    st.dataframe(mismatch_preview, use_container_width=True, hide_index=True)
