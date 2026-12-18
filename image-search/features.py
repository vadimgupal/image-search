"""Extract SIFT descriptors and encode images as bags of visual words."""

import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "data" / "train"
DATABASE_DIR = ROOT / "data" / "database"
MODEL_PATH = ROOT / "models" / "model.pkl"
INDEX_PATH = ROOT / "index" / "images.csv"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
MAX_SIDE = 1024
MAX_FEATURES = 2000


def image_paths(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Папка не найдена: {directory}")
    return sorted(p for p in directory.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def load_image(source):
    """Accept a path or a file-like object (including Streamlit UploadedFile)."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def extract_descriptors(image):
    image = image.copy()
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES)
    _, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 128), dtype=np.float32)
    return descriptors


def normalized_histogram(labels, n_clusters):
    histogram = np.bincount(labels, minlength=n_clusters).astype(np.float32)
    total = histogram.sum()
    if total == 0:
        raise ValueError("На изображении не обнаружено ключевых точек.")
    return histogram / total


def encode_image(image, model):
    descriptors = extract_descriptors(image)
    if len(descriptors) == 0:
        raise ValueError("На изображении не обнаружено ключевых точек.")
    labels = model.predict(descriptors)
    return normalized_histogram(labels, model.n_clusters)


def save_model(model, path=MODEL_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(model, file)


def load_model(path=MODEL_PATH):
    with Path(path).open("rb") as file:
        return pickle.load(file)
