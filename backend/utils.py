import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.densenet import preprocess_input
import json
import tensorflow as tf

def load_class_names(path):
    """
    Load class names từ file JSON
    """
    try:
        with open(path, "r", encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f" Lỗi khi load class names: {e}")
        return {}

def preprocess_image(img, target_size=(224, 224)):
    """
    Tiền xử lý ảnh cho model DenseNet121
    """
    img = img.resize(target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array) 
    return img_array

def calculate_green_ratio(img_array):
    """
    Tính tỷ lệ màu thực vật (xanh + vàng + nâu) trong ảnh
    """
    import cv2
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    
    # Xác định range màu xanh lá (khỏe mạnh) 
    green_lower = np.array([35, 40, 40])
    green_upper = np.array([85, 255, 255])
    
    # Xác định range màu vàng (bệnh nhẹ) 
    yellow_lower = np.array([20, 40, 40])
    yellow_upper = np.array([35, 255, 255])
    
    # Xác định range màu nâu (bệnh nặng)
    brown_lower = np.array([10, 40, 20])
    brown_upper = np.array([20, 255, 200])
    
    # Tạo mask cho từng màu
    green_mask = cv2.inRange(hsv, green_lower, green_upper)
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    brown_mask = cv2.inRange(hsv, brown_lower, brown_upper)
    
    # Kết hợp tất cả mask (pixel là cây nếu thuộc một trong ba màu)
    plant_mask = green_mask + yellow_mask + brown_mask
    
    # Tính tỷ lệ pixel màu thực vật
    plant_ratio = np.sum(plant_mask > 0) / (img_array.shape[0] * img_array.shape[1])
    
    return plant_ratio


def load_species_gate_stats(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception:
        return None


def get_feature_extractor(model):
    return tf.keras.Model(inputs=model.input, outputs=model.layers[-2].output)