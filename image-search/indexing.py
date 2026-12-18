"""Build the CSV image index."""

import argparse
import csv
import json
import os
from pathlib import Path

from features import DATABASE_DIR, MODEL_PATH, INDEX_PATH, image_paths, load_image, load_model, encode_image


def build_index(database_dir=DATABASE_DIR, model_path=MODEL_PATH, index_path=INDEX_PATH):
    model = load_model(model_path)
    paths = image_paths(database_dir)
    index_path = Path(index_path).resolve()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = index_path.with_suffix(".tmp")
    count = 0

    try:
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "path", "vector"])

            for i, path in enumerate(paths, 1):
                try:
                    vector = encode_image(load_image(path), model)
                except (OSError, ValueError) as error:
                    print(f"Пропуск {path}: {error}")
                    continue
                # Paths relative to the CSV keep the project portable.
                relative = os.path.relpath(path.resolve(), index_path.parent)
                writer.writerow([count, Path(relative).as_posix(), json.dumps(vector.tolist())])
                count += 1
                if i % 100 == 0 or i == len(paths):
                    print(f"Обработано: {i}/{len(paths)}", flush=True)

        if count == 0:
            raise ValueError("Нет изображений с ключевыми точками для индексации.")
        temporary.replace(index_path)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"Проиндексировано {count} изображений: {index_path}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-dir", default=DATABASE_DIR)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--index", default=INDEX_PATH)
    args = parser.parse_args()
    build_index(args.database_dir, args.model, args.index)
