"""Copy random subsets of the downloaded and unpacked datasets."""

import argparse
import random
import shutil
from pathlib import Path

from features import TRAIN_DIR, DATABASE_DIR, image_paths


def prepare(source, destination, count, seed):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if count < 1:
        raise ValueError("Количество изображений должно быть положительным.")
    if source == destination or source in destination.parents:
        raise ValueError("Источник и выходная папка должны быть отдельными.")
    if destination.exists() and image_paths(destination):
        print(f"Папка уже заполнена: {destination}. Пропускаем.")
        return
    paths = image_paths(source)
    chosen = random.Random(seed).sample(paths, min(count, len(paths)))
    if not chosen:
        raise ValueError(f"Нет изображений: {source}")
    for path in chosen:
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    print(f"Скопировано {len(chosen)} изображений в {destination}")
    if len(chosen) < count:
        print(f"В источнике меньше запрошенных {count} изображений.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", required=True)
    parser.add_argument("--database-source", required=True)
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--database-count", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.train_source, TRAIN_DIR, args.train_count, args.seed)
    prepare(args.database_source, DATABASE_DIR, args.database_count, args.seed)
