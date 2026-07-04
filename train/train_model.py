import os
import shutil
import random
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_root = os.path.join(BASE_DIR, '../dataset/PlantVillage_cleaned/')
train_dir = os.path.join(BASE_DIR, '../dataset/train/')
val_dir = os.path.join(BASE_DIR, '../dataset/val/')
test_dir = os.path.join(BASE_DIR, '../dataset/test/')
model_dir = os.path.join(BASE_DIR, '../models/')
os.makedirs(model_dir, exist_ok=True)
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

def sample_group_id(filename: str) -> str:
    """
    Group near-duplicate shots by stable prefix to reduce split leakage.
    PlantVillage naming often uses `prefix___suffix`.
    """
    stem = os.path.splitext(filename)[0]
    if "___" in stem:
        return stem.split("___")[0]
    return stem


def species_from_class(class_name: str) -> str:
    if class_name.startswith("Pepper"):
        return "Pepper"
    if class_name.startswith("Potato"):
        return "Potato"
    if class_name.startswith("Tomato"):
        return "Tomato"
    return "Unknown"


def build_species_gate_stats(model, data_dir, class_indices, out_path):
    """
    Build compact embedding centroids to reject unsupported species at inference.
    """
    idx_to_class = {v: k for k, v in class_indices.items()}
    feature_model = tf.keras.Model(inputs=model.input, outputs=model.layers[-2].output)

    gate_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    gate_gen = gate_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        shuffle=False,
    )
    features = feature_model.predict(gate_gen, verbose=0)
    labels = gate_gen.classes

    species_features = {"Pepper": [], "Potato": [], "Tomato": []}
    for i, class_idx in enumerate(labels):
        class_name = idx_to_class[int(class_idx)]
        species = species_from_class(class_name)
        if species in species_features:
            species_features[species].append(features[i])

    centroids = {}
    thresholds = {}
    all_species_distances = []
    for species, vectors in species_features.items():
        if not vectors:
            continue
        arr = np.array(vectors)
        centroid = np.mean(arr, axis=0)
        dists = np.linalg.norm(arr - centroid, axis=1)
        centroids[species] = centroid.tolist()
        thresholds[species] = float(np.percentile(dists, 97))
        all_species_distances.extend(dists.tolist())

    gate_stats = {
        "species": list(centroids.keys()),
        "feature_layer": model.layers[-2].name,
        "centroids": centroids,
        "thresholds": thresholds,
        "global_threshold": float(np.percentile(all_species_distances, 97)) if all_species_distances else 999.0,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(gate_stats, f, indent=2)
    print(f" Saved species gate stats to {out_path}")


for d in [train_dir, val_dir, test_dir]:
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)

print(" Đang chia dữ liệu...")
for class_name in os.listdir(dataset_root):
    class_path = os.path.join(dataset_root, class_name)
    if os.path.isdir(class_path):
        images = [f for f in os.listdir(class_path)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        group_to_images = {}
        for img in images:
            gid = sample_group_id(img)
            group_to_images.setdefault(gid, []).append(img)

        groups = list(group_to_images.keys())
        random.shuffle(groups)
        train_groups, temp_groups = train_test_split(groups, train_size=0.7, random_state=42)
        val_groups, test_groups = train_test_split(temp_groups, train_size=0.5, random_state=42)

        train_imgs = [img for g in train_groups for img in group_to_images[g]]
        val_imgs = [img for g in val_groups for img in group_to_images[g]]
        test_imgs = [img for g in test_groups for img in group_to_images[g]]

        for split_dir, imgs in [(train_dir, train_imgs),
                                (val_dir, val_imgs),
                                (test_dir, test_imgs)]:
            os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)
            for img in imgs:
                shutil.copy(os.path.join(class_path, img),
                            os.path.join(split_dir, class_name, img))
print(" Chia dữ liệu xong!")

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.15,
    zoom_range=0.25,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_directory(
    train_dir, target_size=(224, 224), batch_size=16, class_mode='categorical', seed=42)
val_generator = val_datagen.flow_from_directory(
    val_dir, target_size=(224, 224), batch_size=16, class_mode='categorical', seed=42)
test_generator = test_datagen.flow_from_directory(
    test_dir, target_size=(224, 224), batch_size=16, class_mode='categorical', shuffle=False)

num_classes = train_generator.num_classes
print(f" Số lớp: {num_classes}")
classes = np.unique(train_generator.classes)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=train_generator.classes
)
class_weight_dict = {int(c): float(w) for c, w in zip(classes, class_weights)}
print(" Class weights:", class_weight_dict)

base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False 

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

checkpoint = ModelCheckpoint(
    os.path.join(model_dir, 'best_densenet_model.h5'),
    monitor='val_accuracy',
    save_best_only=True,
    mode='max'
)
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    checkpoint
]


print(" Bắt đầu huấn luyện giai đoạn 1...")
history = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict
)


print(" Fine-tuning DenseNet121...")
base_model.trainable = True
for layer in base_model.layers[:-40]:  
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict
)


print("Đánh giá trên tập test...")
test_loss, test_acc = model.evaluate(test_generator)
print(f"Độ chính xác Test: {test_acc * 100:.2f}%")


print(" Vẽ ma trận nhầm lẫn...")
Y_pred = model.predict(test_generator)
y_pred = np.argmax(Y_pred, axis=1)
cm = confusion_matrix(test_generator.classes, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=list(test_generator.class_indices.keys()),
            yticklabels=list(test_generator.class_indices.keys()))
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


model.save(os.path.join(model_dir, 'plant_disease_densenet121_final.h5'))

class_indices = {str(v): k for k, v in train_generator.class_indices.items()}
with open(os.path.join(model_dir, 'class_names.json'), 'w') as f:
    json.dump(class_indices, f, indent=4)

build_species_gate_stats(
    model=model,
    data_dir=train_dir,
    class_indices=train_generator.class_indices,
    out_path=os.path.join(model_dir, "species_gate_stats.json"),
)

print(" Lưu model và class_names xong!")


plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train acc (phase 1)')
plt.plot(history.history['val_accuracy'], label='Val acc (phase 1)')
plt.plot(history_fine.history['accuracy'], label='Train acc (fine-tune)')
plt.plot(history_fine.history['val_accuracy'], label='Val acc (fine-tune)')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
