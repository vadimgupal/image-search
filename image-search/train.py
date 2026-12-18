import argparse

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

from features import TRAIN_DIR, MODEL_PATH, image_paths, load_image, extract_descriptors, save_model


def collect_descriptors(paths, limit=200_000, seed=42):
    all_descriptors = []

    for path in paths:
        image = load_image(path)
        descriptors = extract_descriptors(image)

        if len(descriptors) > 0:
            all_descriptors.append(descriptors)

    if not all_descriptors:
        raise ValueError("Дескрипторы не найдены.")

    descriptors = np.concatenate(all_descriptors, axis=0)

    if len(descriptors) > limit:
        rng = np.random.default_rng(seed)

        indices = rng.choice(
            len(descriptors),
            size=limit,
            replace=False
        )

        descriptors = descriptors[indices]

    return descriptors


def train(train_dir, model_path, clusters=512, max_descriptors=200_000, algorithm="minibatch", seed=42):
    if clusters < 2 or max_descriptors < clusters:
        raise ValueError("Нужно минимум 2 кластера и не меньше дескрипторов, чем кластеров.")
    paths = image_paths(train_dir)
    print(f"Обучающих изображений: {len(paths)}")
    descriptors = collect_descriptors(paths, max_descriptors, seed)
    print(f"Размер обучающего массива: {descriptors.shape}")
    if len(descriptors) < clusters:
        raise ValueError("Недостаточно дескрипторов для выбранного количества кластеров.")

    if algorithm == "kmeans":
        model = KMeans(n_clusters=clusters, n_init=3, random_state=seed)
    else:
        model = MiniBatchKMeans(n_clusters=clusters, batch_size=4096, n_init=3, random_state=seed)
    print(f"Обучение {type(model).__name__}...", flush=True)
    model.fit(descriptors)
    save_model(model, model_path)
    print(f"Модель сохранена: {model_path}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default=TRAIN_DIR)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--clusters", type=int, default=512)
    parser.add_argument("--max-descriptors", type=int, default=200_000)
    parser.add_argument("--algorithm", choices=["minibatch", "kmeans"], default="minibatch")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.train_dir, args.model, args.clusters, args.max_descriptors,
          args.algorithm, args.seed)
