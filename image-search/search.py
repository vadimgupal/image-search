"""Search an image index by cosine distance."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from features import MODEL_PATH, INDEX_PATH, load_model, encode_image


@dataclass(frozen=True)
class SearchResult:
    id: int
    path: Path
    distance: float


class ImageSearch:
    def __init__(self, model_path=MODEL_PATH, index_path=INDEX_PATH):
        self.model = load_model(model_path)
        index_path = Path(index_path).resolve()
        self.ids = []
        self.paths = []
        vectors = []

        with index_path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                self.ids.append(int(row["id"]))
                self.paths.append((index_path.parent / row["path"]).resolve())
                vectors.append(json.loads(row["vector"]))

        if not vectors:
            raise ValueError("Индекс пуст.")
        self.vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors.shape != (len(self.paths), self.model.n_clusters):
            raise ValueError("Размерность индекса не соответствует модели. Перестройте индекс.")
        if not np.isfinite(self.vectors).all() or np.any(np.linalg.norm(self.vectors, axis=1) == 0):
            raise ValueError("Индекс содержит некорректные векторы.")

        # sklearn uses optimized brute-force search for the cosine metric.
        self.neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
        self.neighbors.fit(self.vectors)

    def __len__(self):
        return len(self.paths)

    def search(self, image, k=5):
        if not 1 <= k <= len(self):
            raise ValueError(f"K должно быть от 1 до {len(self)}.")
        query = encode_image(image, self.model)
        distances, indices = self.neighbors.kneighbors(query.reshape(1, -1), n_neighbors=k)
        return [
            SearchResult(self.ids[i], self.paths[i], float(distance))
            for distance, i in zip(distances[0], indices[0])
        ]
