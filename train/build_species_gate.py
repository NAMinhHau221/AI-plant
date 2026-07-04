import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.densenet import preprocess_input


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../models/plant_disease_densenet121_final.h5")
CLASS_PATH = os.path.join(BASE_DIR, "../models/class_names.json")
DATA_ROOT = os.path.join(BASE_DIR, "../dataset/PlantVillage_cleaned")
OUT_PATH = os.path.join(BASE_DIR, "../models/species_gate_stats.json")


def species_from_class(class_name: str) -> str:
    if class_name.startswith("Pepper"):
        return "Pepper"
    if class_name.startswith("Potato"):
        return "Potato"
    if class_name.startswith("Tomato"):
        return "Tomato"
    return "Unknown"


def main():
    model = tf.keras.models.load_model(MODEL_PATH)
    feature_model = tf.keras.Model(inputs=model.input, outputs=model.layers[-2].output)

    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        idx_to_class = json.load(f)

    datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    gen = datagen.flow_from_directory(
        DATA_ROOT,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        shuffle=False,
    )
    features = feature_model.predict(gen, verbose=0)
    labels = gen.classes

    species_vectors = {"Pepper": [], "Potato": [], "Tomato": []}
    for i, class_idx in enumerate(labels):
        class_name = idx_to_class[str(int(class_idx))]
        species = species_from_class(class_name)
        if species in species_vectors:
            species_vectors[species].append(features[i])

    centroids = {}
    thresholds = {}
    all_dists = []
    for species, vectors in species_vectors.items():
        if not vectors:
            continue
        arr = np.array(vectors)
        center = np.mean(arr, axis=0)
        dists = np.linalg.norm(arr - center, axis=1)
        centroids[species] = center.tolist()
        thresholds[species] = float(np.percentile(dists, 97))
        all_dists.extend(dists.tolist())

    result = {
        "species": list(centroids.keys()),
        "feature_layer": model.layers[-2].name,
        "centroids": centroids,
        "thresholds": thresholds,
        "global_threshold": float(np.percentile(np.array(all_dists), 97)) if all_dists else 999.0,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved species gate to: {OUT_PATH}")
    print(f"Species: {result['species']}")
    print(f"Global threshold: {result['global_threshold']:.4f}")


if __name__ == "__main__":
    main()
