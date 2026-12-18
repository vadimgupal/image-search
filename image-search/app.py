"""Streamlit interface for similar-image search."""

import streamlit as st
from PIL import UnidentifiedImageError

from features import MODEL_PATH, INDEX_PATH, load_image
from search import ImageSearch

st.set_page_config(page_title="Поиск похожих изображений", page_icon="🔎", layout="wide")
st.title("Поиск похожих изображений")
st.caption("SIFT · Bag of Visual Words · K-Means · косинусное расстояние")


@st.cache_resource
def load_search(model_modified, index_modified):
    # Modification timestamps invalidate the cache after training/indexing.
    return ImageSearch()


if not MODEL_PATH.is_file() or not INDEX_PATH.is_file():
    st.error("Сначала обучите модель и построите индекс.")
    st.code("python train.py\npython indexing.py", language="bash")
    st.stop()

try:
    engine = load_search(MODEL_PATH.stat().st_mtime_ns, INDEX_PATH.stat().st_mtime_ns)
except (OSError, ValueError) as error:
    st.error(f"Ошибка загрузки базы: {error}")
    st.stop()

st.sidebar.header("Настройки поиска")
st.sidebar.metric("Изображений в базе", len(engine))
k = st.sidebar.number_input("Количество результатов (K)", min_value=1,
                            max_value=len(engine), value=min(5, len(engine)), step=1)
uploaded_file = st.file_uploader("Загрузите изображение",
                                 type=["png", "jpg", "jpeg", "webp", "tiff", "tif"])

if uploaded_file is None:
    st.info("Выберите изображение, чтобы найти похожие фотографии.")
    st.stop()

try:
    image = load_image(uploaded_file)
except (UnidentifiedImageError, OSError, ValueError) as error:
    st.error(f"Не удалось открыть изображение: {error}")
    st.stop()

left, right = st.columns([1, 2])
with left:
    st.subheader("Запрос")
    st.image(image, width="stretch")
with right:
    st.subheader("Результаты")
    try:
        with st.spinner("Поиск похожих изображений..."):
            results = engine.search(image, int(k))
    except ValueError as error:
        st.warning(str(error))
        st.stop()

    for start in range(0, len(results), 3):
        columns = st.columns(3)
        for offset, result in enumerate(results[start:start + 3]):
            with columns[offset]:
                try:
                    st.image(load_image(result.path), width="stretch")
                except (OSError, ValueError):
                    st.warning("Файл изображения недоступен.")
                st.caption(f"№ {start + offset + 1} · {result.path.name}")
                st.caption(f"Расстояние: {result.distance:.4f}")
