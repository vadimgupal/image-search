import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from features import (
    encode_image, extract_descriptors, load_image, normalized_histogram,
)
from indexing import build_index
from search import ImageSearch
from train import train


def generate_image(path, seed):
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (240, 240), "white")
    draw = ImageDraw.Draw(image)
    for _ in range(90):
        x, y = rng.integers(0, 200, size=2).tolist()
        w, h = rng.integers(8, 40, size=2).tolist()
        color = tuple(rng.integers(0, 230, size=3).tolist())
        draw.rectangle((x, y, x + w, y + h), fill=color)
    image.save(path)


class PipelineTests(unittest.TestCase):
    def test_histogram(self):
        actual = normalized_histogram(np.array([0, 2, 1, 1, 3, 4, 0, 1, 3, 1]), 5)
        np.testing.assert_allclose(actual, [0.2, 0.4, 0.1, 0.2, 0.1])

    def test_empty_histogram(self):
        with self.assertRaises(ValueError):
            normalized_histogram(np.array([], dtype=int), 5)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_dir = root / "train"
            database = root / "database"
            train_dir.mkdir()
            database.mkdir()

            for seed in range(8):
                generate_image(train_dir / f"train_{seed}.png", seed)
            for seed in range(10, 15):
                generate_image(database / f"db_{seed}.png", seed)
            Image.new("RGB", (100, 100), "white").save(database / "blank.png")

            model_path = root / "models" / "model.pkl"
            index_path = root / "index" / "images.csv"

            model = train(train_dir, model_path, clusters=16, max_descriptors=4000)
            count = build_index(database, model_path, index_path)
            self.assertEqual(count, 5)

            original = database / "db_12.png"
            image = load_image(original)
            self.assertEqual(extract_descriptors(image).shape[1], 128)
            vector = encode_image(image, model)
            self.assertEqual(vector.shape, (16,))
            self.assertAlmostEqual(float(vector.sum()), 1, places=5)

            with index_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 5)
            self.assertEqual(len(json.loads(rows[0]["vector"])), 16)

            engine = ImageSearch(model_path, index_path)
            results = engine.search(image, 3)
            self.assertEqual(len(results), 3)
            self.assertEqual(results[0].path, original)
            self.assertAlmostEqual(results[0].distance, 0, places=5)
            self.assertEqual([r.distance for r in results],
                             sorted(r.distance for r in results))
            with self.assertRaises(ValueError):
                engine.search(image, 6)
            with self.assertRaises(ValueError):
                engine.search(Image.new("RGB", (100, 100), "white"), 1)


if __name__ == "__main__":
    unittest.main()
