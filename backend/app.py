from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import base64
import traceback
import cv2
from utils import load_class_names, preprocess_image, load_species_gate_stats, get_feature_extractor


app = FastAPI(
    title="🌿 Plant Disease Detection API",
    description="API phát hiện bệnh cây trồng sử dụng AI",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../models/plant_disease_densenet121_final.h5")
CLASS_PATH = os.path.join(BASE_DIR, "../models/class_names.json")
SPECIES_GATE_PATH = os.path.join(BASE_DIR, "../models/species_gate_stats.json")


def img_to_base64(img_path: str) -> str:
    print(f"[DEBUG] Loading image: {img_path}")  # ← THÊM DÒNG NÀY
    try:
        with open(img_path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
            return f"data:image/jpeg;base64,{data}"
    except Exception as e:
        print(f"[DEBUG] FAILED: {e}")  # ← THÊM DÒNG NÀY
        return ""
try:
    print("Loading model, please wait...")
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = load_class_names(CLASS_PATH)
    feature_extractor = get_feature_extractor(model)
    species_gate_stats = load_species_gate_stats(SPECIES_GATE_PATH)
    print(f"Model loaded ({len(class_names)} classes).")
except Exception as e:
    print("Error loading model or class_names:")
    traceback.print_exc()
    raise RuntimeError(f"Không thể load model hoặc class_names: {e}")

LOW_CONFIDENCE_THRESHOLD = 0.85
SPECIES_DISTANCE_FACTOR = 0.8
SUPPORTED_SPECIES = ["Pepper bell", "Potato", "Tomato"]

def confidence_label(conf: float) -> str:
    if conf >= 0.95:
        return "Rất chắc chắn"
    if conf >= 0.85:
        return "Chắc chắn"
    if conf >= 0.70:
        return "Có thể"
    return "Không chắc"

# Tên hiển thị tiếng Việt
DISPLAY_NAMES = {
    "Pepper__bell___Bacterial_spot":                      "Ớt chuông – Đốm lá vi khuẩn",
    "Pepper__bell___healthy":                             "Ớt chuông khỏe mạnh 🌿",
    "Potato___Early_blight":                              "Khoai tây – Bệnh cháy lá sớm",
    "Potato___Late_blight":                               "Khoai tây – Bệnh sương mai",
    "Potato___healthy":                                   "Khoai tây khỏe mạnh 🌿",
    "Tomato_Bacterial_spot":                              "Cà chua – Đốm lá vi khuẩn",
    "Tomato_Early_blight":                                "Cà chua – Bệnh cháy lá sớm",
    "Tomato_Late_blight":                                 "Cà chua – Bệnh sương mai",
    "Tomato_Leaf_Mold":                                   "Cà chua – Mốc lá",
    "Tomato_Septoria_leaf_spot":                          "Cà chua – Đốm lá Septoria",
    "Tomato_Spider_mites_Two_spotted_spider_mite":        "Cà chua – Nhện đỏ hai chấm",
    "Tomato__Target_Spot":                                "Cà chua – Đốm mục tiêu",
    "Tomato__Tomato_YellowLeaf__Curl_Virus":              "Cà chua – Virus xoăn vàng lá",
    "Tomato__Tomato_mosaic_virus":                        "Cà chua – Virus khảm",
    "Tomato_healthy":                                     "Cà chua khỏe mạnh 🌿",
}

DISEASE_INFO = {
    # ── PEPPER ───────────────────────────────────────────────────────────
    "Pepper__bell___Bacterial_spot": {
        "description": (
            "Bệnh đốm vi khuẩn trên ớt chuông do vi khuẩn Xanthomonas campestris pv. vesicatoria gây ra. "
            "Triệu chứng ban đầu là các đốm nhỏ, ướt, có màu xanh đậm trên lá, sau chuyển nâu đen với viền vàng. "
            "Trong điều kiện ẩm ướt bệnh lây lan rất nhanh, làm lá vàng và rụng hàng loạt, ảnh hưởng nghiêm trọng đến năng suất. "
            "Bệnh cũng có thể tấn công quả, tạo vết loét làm giảm giá trị thương phẩm."
        ),
        "advice": [
            "Phun Kasugamycin 2SL liều 20ml/10 lít nước, phun đều cả hai mặt lá, 7 ngày/lần khi bệnh xuất hiện.",
            "Phun Copper Hydroxide 77WP liều 30g/10 lít nước hoặc Starner 20WP 15g/10 lít làm thuốc phòng, phun định kỳ 10–14 ngày/lần vào mùa mưa.",
            "Luân canh với cây trồng khác họ cà (không dùng cà chua, khoai tây) ít nhất 2–3 năm.",
            "Vệ sinh đồng ruộng sau thu hoạch: nhổ bỏ và đốt tàn dư cây bệnh, không ủ phân từ cây bị nhiễm.",
            "Xử lý hạt giống bằng nước nóng 50°C trong 25 phút trước khi gieo để tiêu diệt mầm bệnh trên hạt.",
            "Tránh tưới nước lên lá, đặc biệt buổi chiều tối; ưu tiên tưới nhỏ giọt hoặc tưới gốc.",
        ],
        "treatments": [
            {"name": "Kasugamycin 2SL",      "img": "medicine/kasugamycin.jpg",      "price": "≈ 90.000đ/gói", "desc": "Kháng sinh diệt vi khuẩn, hiệu quả cao với Xanthomonas. Pha 20ml/10 lít nước, phun 7 ngày/lần."},
            {"name": "Copper Hydroxide 77WP", "img": "medicine/copper-hydroxide.jpg", "price": "≈ 75.000đ/gói", "desc": "Thuốc gốc đồng phổ rộng, vừa phòng vừa trị vi khuẩn và nấm. Pha 30g/10 lít nước."},
            {"name": "Starner 20WP",          "img": "medicine/starner.jpg",          "price": "≈ 85.000đ/gói", "desc": "Đặc trị đốm vi khuẩn trên ớt và cà chua. Pha 15g/10 lít, phun đều 2 mặt lá."},
        ],
    },

    "Pepper__bell___healthy": {
        "description": (
            "Cây ớt chuông đang phát triển khỏe mạnh, lá xanh tươi bóng mượt, không có dấu hiệu đốm bệnh hay biến màu. "
            "Đây là giai đoạn sinh trưởng tốt, cây tích lũy dinh dưỡng để ra hoa đậu quả. "
            "Cần duy trì chế độ chăm sóc ổn định để giữ năng suất cao."
        ),
        "advice": [
            "Tưới nước đều đặn, duy trì độ ẩm đất 60–70%; tránh để đất quá khô hoặc úng nước.",
            "Bón phân cân đối NPK 12-12-17+TE khi cây bắt đầu ra hoa, tăng tỷ lệ kali để quả cứng đẹp.",
            "Kiểm tra vườn định kỳ 3–5 ngày/lần, quan sát kỹ mặt dưới lá để phát hiện sớm sâu bọ.",
            "Tỉa bỏ lá già, lá sát gốc và cành vô hiệu để tạo thông thoáng, hạn chế môi trường cho nấm bệnh.",
            "Phun phòng định kỳ bằng thuốc gốc đồng 1 lần/tháng trong mùa mưa.",
        ],
        "treatments": [],
    },

    # ── POTATO ───────────────────────────────────────────────────────────
    "Potato___Early_blight": {
        "description": (
            "Bệnh cháy lá sớm trên khoai tây do nấm Alternaria solani gây ra. "
            "Triệu chứng đặc trưng là các đốm nâu hình tròn hoặc bầu dục với các vòng đồng tâm rõ rệt (giống vòng cung), "
            "viền vàng xung quanh đốm bệnh. Bệnh thường xuất hiện trước tiên trên lá già ở phần gốc cây khi cây bắt đầu tạo củ. "
            "Trong điều kiện nóng ẩm, bệnh lây lan nhanh lên toàn cây, làm giảm diện tích quang hợp và năng suất củ."
        ),
        "advice": [
            "Phun Chlorothalonil 75WP liều 40g/10 lít hoặc Mancozeb 80WP liều 50g/10 lít ngay khi phát hiện đốm bệnh đầu tiên.",
            "Phun định kỳ 7–10 ngày/lần trong mùa mưa ẩm; luân phiên thuốc để tránh kháng thuốc.",
            "Bón phân cân đối, tránh bón thừa đạm (đạm cao làm lá mềm, dễ nhiễm bệnh); tăng cường kali và lân.",
            "Luân canh với cây họ đậu, ngũ cốc hoặc rau ăn lá ít nhất 2 năm; không trồng khoai tây liên tiếp.",
            "Thu hoạch đúng thời điểm (khi lá bắt đầu vàng), không để củ quá già trong đất.",
            "Tỉa bỏ lá già bệnh ở gốc cây, thu gom và tiêu hủy; không vứt xuống ruộng.",
        ],
        "treatments": [
            {"name": "Chlorothalonil 75WP", "img": "medicine/chlorothalonil.jpg", "price": "≈ 40.000đ/gói", "desc": "Thuốc trừ nấm phổ rộng tiếp xúc. Pha 40g/10 lít, phun đều cả 2 mặt lá. Hiệu quả phòng ngừa tốt."},
            {"name": "Mancozeb 80WP",       "img": "medicine/mancozeb.jpg",       "price": "≈ 35.000đ/gói", "desc": "Thuốc trừ nấm tiếp xúc phổ rộng. Pha 50g/10 lít, phun 7–10 ngày/lần. Không dùng gần thu hoạch."},
            {"name": "Antracol 70WP",       "img": "medicine/antracol.jpg",       "price": "≈ 45.000đ/gói", "desc": "Chứa Propineb, tác động tiếp xúc và thấm sâu. Pha 40g/10 lít, hiệu quả với Alternaria."},
        ],
    },

    "Potato___Late_blight": {
        "description": (
            "Bệnh sương mai trên khoai tây do nấm Phytophthora infestans gây ra — loại nấm đã gây nạn đói lớn ở Ireland năm 1845. "
            "Triệu chứng: vết đốm ướt màu xanh xám, sau chuyển nâu đen, lan rất nhanh. Mặt dưới lá xuất hiện lớp tơ nấm trắng xốp trong điều kiện ẩm. "
            "Toàn bộ cây có thể bị hủy hoại chỉ trong 3–5 ngày nếu thời tiết mát ẩm (nhiệt độ 10–25°C, ẩm độ >90%). "
            "Nấm cũng tấn công củ, gây thối ướt, mất trắng cả vụ."
        ),
        "advice": [
            "Phun Metalaxyl + Mancozeb (Ridomil MZ 72WP) liều 50g/10 lít NGAY khi phát hiện đốm đầu tiên hoặc khi dự báo thời tiết mát ẩm kéo dài.",
            "Phun phòng định kỳ 7 ngày/lần bằng thuốc gốc đồng (Copper Oxychloride) vào đầu và giữa mùa mưa.",
            "Nhổ bỏ và tiêu hủy NGAY cây bị bệnh nặng; không vứt xuống ruộng, mương, ao.",
            "Không tưới nước khi bệnh đang lây lan; nếu cần thì chỉ tưới vào gốc buổi sáng sớm.",
            "Trồng giống kháng bệnh như Solara, Sarpo Mira khi vùng thường xuyên có dịch.",
            "Không trồng khoai tây gần cà chua vì cùng bị P. infestans tấn công.",
        ],
        "treatments": [
            {"name": "Metalaxyl + Mancozeb", "img": "medicine/metalaxyl-mancozeb.jpg", "price": "≈ 65.000đ/gói", "desc": "Đặc trị sương mai, thấm sâu diệt nấm bên trong. Pha 50g/10 lít, phun 7 ngày/lần khi bệnh xuất hiện."},
            {"name": "Ridomil Gold 68WP",    "img": "medicine/ridomil.jpg",            "price": "≈ 80.000đ/gói", "desc": "Metalaxyl-M thế hệ mới, hiệu lực cao hơn. Pha 30g/10 lít, phun 2 mặt lá, tác dụng 14 ngày."},
            {"name": "Aliette 80WG",         "img": "medicine/aliette.jpg",            "price": "≈ 95.000đ/gói", "desc": "Fosetyl-Al lưu dẫn 2 chiều, vừa diệt nấm vừa kích kháng cây. Pha 30g/10 lít nước."},
        ],
    },

    "Potato___healthy": {
        "description": (
            "Cây khoai tây đang phát triển khỏe mạnh, lá xanh đậm bóng, thân cứng cáp, không có đốm bệnh hay biến màu. "
            "Đây là dấu hiệu cây đang tích lũy tinh bột hiệu quả cho củ. "
            "Cần duy trì chăm sóc đúng kỹ thuật để đảm bảo năng suất tối ưu."
        ),
        "advice": [
            "Tưới nước đều đặn, duy trì độ ẩm đất 70–80%; khoai tây cần nước nhất trong giai đoạn hình thành và phình to củ.",
            "Vun gốc cao 2–3 lần trong vụ (lần 1 khi cây cao 15cm, lần 2 sau 3 tuần) để củ không bị lộ ra ánh sáng gây xanh độc.",
            "Bón thúc kali (K2O) khi cây bắt đầu hình thành củ để tăng chất lượng và khả năng bảo quản.",
            "Kiểm soát cỏ dại và sâu hại (bọ cánh cứng Colorado) định kỳ.",
            "Phun phòng nấm bệnh bằng Mancozeb 1 lần/2 tuần trong mùa mưa.",
        ],
        "treatments": [],
    },

    # ── TOMATO ───────────────────────────────────────────────────────────
    "Tomato_Bacterial_spot": {
        "description": (
            "Bệnh đốm vi khuẩn trên cà chua do Xanthomonas campestris pv. vesicatoria gây ra. "
            "Triệu chứng: đốm nhỏ ướt, xanh đậm trên lá, sau chuyển nâu với viền vàng; trên quả xuất hiện vết lồi nhỏ sau loét sần. "
            "Bệnh lây lan qua nước tưới, mưa hắt, côn trùng và dụng cụ làm vườn. "
            "Trong điều kiện nóng ẩm (27–30°C), bệnh phát triển rất mạnh, có thể làm rụng lá hàng loạt."
        ),
        "advice": [
            "Phun Kasugamycin 2SL liều 20ml/10 lít hoặc Copper Oxychloride 85WP liều 30g/10 lít ngay khi phát hiện.",
            "Xử lý hạt giống bằng nước nóng 50°C trong 30 phút trước khi gieo, hoặc ngâm dung dịch HCl 0.5% trong 5 phút.",
            "Tránh tưới nước lên lá; dùng hệ thống tưới nhỏ giọt để giảm ẩm độ tán lá.",
            "Khử trùng dụng cụ làm vườn bằng dung dịch Javel 1% sau mỗi lần tiếp xúc với cây bệnh.",
            "Luân canh với cây trồng khác họ ít nhất 2 năm; không trồng liên tiếp cà chua, ớt, khoai tây.",
            "Tỉa bỏ lá, cành bệnh và tiêu hủy xa khu vực canh tác.",
        ],
        "treatments": [
            {"name": "Kasugamycin 2SL",        "img": "medicine/kasugamycin.jpg",        "price": "≈ 90.000đ/gói", "desc": "Kháng sinh diệt vi khuẩn nhanh. Pha 20ml/10 lít, phun 2 mặt lá, 7 ngày/lần khi bệnh xuất hiện."},
            {"name": "Copper Oxychloride 85WP", "img": "medicine/copper-oxychloride.jpg", "price": "≈ 70.000đ/gói", "desc": "Thuốc gốc đồng phòng trị vi khuẩn phổ rộng. Pha 30g/10 lít, phun định kỳ 10 ngày/lần."},
            {"name": "Starner 20WP",            "img": "medicine/starner.jpg",            "price": "≈ 85.000đ/gói", "desc": "Oxolinic acid đặc trị vi khuẩn Xanthomonas. Pha 15g/10 lít, tác dụng nội hấp và tiếp xúc."},
        ],
    },

    "Tomato_Early_blight": {
        "description": (
            "Bệnh cháy lá sớm trên cà chua do nấm Alternaria solani gây ra. "
            "Triệu chứng đặc trưng: đốm nâu hình tròn/bầu dục với các vòng đồng tâm rõ nét (trông như vân gỗ), viền vàng rộng. "
            "Bệnh tấn công lá già trước, sau lan lên lá non, thân và quả. "
            "Trong điều kiện ấm ẩm (24–29°C), bệnh lây lan nhanh qua bào tử phát tán theo gió và nước mưa."
        ),
        "advice": [
            "Phun Mancozeb 80WP liều 50g/10 lít hoặc Chlorothalonil 75WP liều 40g/10 lít, định kỳ 7–10 ngày/lần.",
            "Tỉa bỏ lá già và lá bệnh ở phần gốc cây (1/3 dưới) để thông thoáng tán, hạn chế độ ẩm.",
            "Bón cân đối NPK, tăng cường Kali và Canxi để tăng sức đề kháng; tránh bón thừa đạm.",
            "Phun phân bón lá có chứa Silic (SiO2) định kỳ để tăng độ cứng vách tế bào, khó bị nấm xâm nhập.",
            "Luân canh 2–3 năm; tàn dư cây bệnh phải được thu gom tiêu hủy, không ủ phân.",
            "Sử dụng giống kháng bệnh như TN148, Savior hoặc cà chua ghép.",
        ],
        "treatments": [
            {"name": "Mancozeb 80WP",       "img": "medicine/mancozeb.jpg",       "price": "≈ 45.000đ/gói", "desc": "Trừ nấm tiếp xúc phổ rộng. Pha 50g/10 lít, phun 7–10 ngày/lần. Hiệu quả cao với Alternaria."},
            {"name": "Chlorothalonil 75WP", "img": "medicine/chlorothalonil.jpg", "price": "≈ 40.000đ/gói", "desc": "Tiếp xúc đa điểm tác động, nấm khó kháng. Pha 40g/10 lít, phun đều 2 mặt lá."},
            {"name": "Daconil 75WP",        "img": "medicine/daconil.jpg",        "price": "≈ 15.000đ/gói", "desc": "Chlorothalonil gói nhỏ tiện dùng. Pha 40g/10 lít, phun phòng định kỳ 10 ngày/lần."},
        ],
    },

    "Tomato_Late_blight": {
        "description": (
            "Bệnh sương mai trên cà chua do nấm Phytophthora infestans gây ra. "
            "Triệu chứng: vết đốm ướt màu xanh xám trên lá, nhanh chuyển nâu đen, mặt dưới lá có lớp tơ nấm trắng xốp khi trời ẩm. "
            "Thân cây bị teo thắt, quả bị thối nhũn. Bệnh có thể phá hủy toàn bộ vườn trong 1 tuần nếu không can thiệp kịp. "
            "Nguy hiểm nhất trong mùa mưa, nhiệt độ mát (15–25°C), độ ẩm cao."
        ),
        "advice": [
            "Phun Metalaxyl + Mancozeb liều 50g/10 lít NGAY khi phát hiện; phun lại sau 5–7 ngày.",
            "Ngừng hoàn toàn việc tưới lên tán lá khi bệnh xuất hiện; chỉ tưới gốc vào buổi sáng.",
            "Nhổ bỏ và đốt NGAY cây bị bệnh nặng; đi từ ngoài vào trong để tránh lây lan qua quần áo.",
            "Phun phòng bằng thuốc gốc đồng vào đầu mùa mưa, 10 ngày/lần.",
            "Trồng cà chua trên luống cao, hệ thống thoát nước tốt; không trồng gần khoai tây.",
            "Sử dụng màng phủ plastic để hạn chế bào tử từ đất bắn lên lá.",
        ],
        "treatments": [
            {"name": "Metalaxyl + Mancozeb", "img": "medicine/metalaxyl-mancozeb.jpg", "price": "≈ 65.000đ/gói", "desc": "Đặc trị sương mai, lưu dẫn diệt nấm từ bên trong. Pha 50g/10 lít, phun 2 mặt lá, 7 ngày/lần."},
            {"name": "Ridomil Gold 68WP",    "img": "medicine/ridomil.jpg",            "price": "≈ 80.000đ/gói", "desc": "Metalaxyl-M + Mancozeb, hiệu lực mạnh hơn. Pha 30g/10 lít, tác dụng bảo vệ 14 ngày."},
            {"name": "Antracol 70WP",        "img": "medicine/antracol.jpg",           "price": "≈ 60.000đ/gói", "desc": "Propineb tiếp xúc bền, không bị mưa rửa trôi. Pha 40g/10 lít, dùng luân phiên với Metalaxyl."},
        ],
    },

    "Tomato_Leaf_Mold": {
        "description": (
            "Bệnh mốc lá cà chua do nấm Fulvia fulva (tên cũ: Cladosporium fulvum) gây ra. "
            "Triệu chứng đặc trưng: mặt trên lá xuất hiện vùng vàng mờ, mặt dưới tương ứng có lớp mốc dày màu xám xanh đến nâu tím. "
            "Bệnh phát triển mạnh trong nhà lưới, nhà kính có độ ẩm cao (>85%) và ít thông gió. "
            "Lá bệnh nặng khô cháy và rụng, làm giảm quang hợp nghiêm trọng."
        ),
        "advice": [
            "Phun Chlorothalonil 75WP liều 40g/10 lít hoặc Propineb 70WP liều 50g/10 lít khi phát hiện đốm vàng đầu tiên.",
            "Cải thiện thông gió: mở màng lưới hai bên, lắp quạt thông gió, duy trì ẩm độ trong nhà kính <80%.",
            "Giảm mật độ trồng (khoảng cách tối thiểu 60×70cm) và tỉa bỏ lá dưới thường xuyên.",
            "Tưới vào buổi sáng sớm để lá khô trước khi nhiệt độ xuống buổi tối.",
            "Thu gom và tiêu hủy lá bệnh; khử trùng nhà kính bằng lưu huỳnh hun khói (30g/m³) trước mỗi vụ.",
            "Trồng giống kháng Leaf Mold như Daniela, Cobra, Trend.",
        ],
        "treatments": [
            {"name": "Chlorothalonil 75WP", "img": "medicine/chlorothalonil.jpg", "price": "≈ 40.000đ/gói", "desc": "Tiếp xúc diệt bào tử mốc hiệu quả. Pha 40g/10 lít, phun kỹ mặt dưới lá, 7 ngày/lần."},
            {"name": "Propineb 70WP",       "img": "medicine/propineb.jpg",       "price": "≈ 55.000đ/gói", "desc": "Antracol gốc Propineb bám dính tốt, bền với nước. Pha 50g/10 lít, phun 2 mặt lá."},
            {"name": "Dithane M45 80WP",    "img": "medicine/dithane.jpg",        "price": "≈ 80.000đ/gói", "desc": "Mancozeb chất lượng cao. Pha 50g/10 lít, dùng luân phiên với Chlorothalonil để tránh kháng thuốc."},
        ],
    },

    "Tomato_Septoria_leaf_spot": {
        "description": (
            "Bệnh đốm lá Septoria trên cà chua do nấm Septoria lycopersici gây ra. "
            "Triệu chứng đặc trưng: đốm tròn nhỏ (2–4mm), viền nâu đậm, tâm xám nhạt có chấm đen nhỏ li ti (bào tử nang nấm). "
            "Bệnh bắt đầu từ lá già dưới gốc, lan dần lên trên. Lá bệnh vàng và rụng sớm, làm trơ thân cây, "
            "quả dễ bị cháy nắng và giảm chất lượng. Bệnh lây qua nước mưa, tưới phun và bào tử theo gió."
        ),
        "advice": [
            "Phun Mancozeb 80WP liều 50g/10 lít hoặc Azoxystrobin 250SC liều 15ml/10 lít, định kỳ 7 ngày/lần.",
            "Luân phiên giữa thuốc tiếp xúc (Mancozeb) và thuốc nội hấp (Azoxystrobin) để tránh kháng thuốc.",
            "Tỉa bỏ và tiêu hủy lá bệnh ngay khi phát hiện; không để trên mặt đất vườn.",
            "Tránh tưới phun lên lá; dùng tưới nhỏ giọt hoặc tưới rãnh.",
            "Bón vôi nông nghiệp để điều chỉnh pH đất về 6.0–6.5; môi trường kiềm nhẹ ức chế bào tử nấm.",
            "Sử dụng màng phủ đất để hạn chế bào tử từ đất bắn lên lá khi tưới hoặc mưa.",
        ],
        "treatments": [
            {"name": "Mancozeb 80WP",      "img": "medicine/mancozeb.jpg",      "price": "≈ 45.000đ/gói", "desc": "Tiếp xúc phổ rộng. Pha 50g/10 lít, phun đều 2 mặt lá, không dùng gần thu hoạch 7 ngày."},
            {"name": "Azoxystrobin 250SC", "img": "medicine/azoxystrobin.jpg",  "price": "≈ 70.000đ/chai", "desc": "Nội hấp lưu dẫn mạnh, diệt nấm từ bên trong. Pha 15ml/10 lít, phun 10–14 ngày/lần."},
            {"name": "Score 250EC",        "img": "medicine/score.jpg",         "price": "≈ 75.000đ/chai", "desc": "Difenoconazole nội hấp đặc trị đốm lá. Pha 10ml/10 lít, tác dụng 14 ngày sau phun."},
        ],
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "description": (
            "Thiệt hại do nhện đỏ hai chấm (Tetranychus urticae) gây ra — không phải bệnh nấm hay vi khuẩn. "
            "Nhện rất nhỏ (0.5mm), sống ở mặt dưới lá, chích hút dịch tế bào tạo ra vết chấm vàng li ti (stippling). "
            "Lá dần vàng toàn phần, khô và rụng. Trong điều kiện nóng khô (>30°C), nhện sinh sản rất nhanh (1 thế hệ/1 tuần). "
            "Nhện kéo tơ mịn ở mặt dưới lá và ngọn cây là dấu hiệu nhận biết điển hình."
        ),
        "advice": [
            "Phun Abamectin 36EC liều 10ml/10 lít hoặc Hexythiazox 5EC liều 20ml/10 lít, phun kỹ mặt dưới lá nơi nhện trú ẩn.",
            "Phun 2 lần cách nhau 5–7 ngày để diệt cả nhện trưởng thành và trứng mới nở.",
            "Luân phiên thuốc khác nhóm hoạt chất sau 2–3 lần phun để tránh kháng thuốc (nhện kháng thuốc rất nhanh).",
            "Tăng độ ẩm bằng cách phun sương nước lên lá vào buổi sáng (nhện ghét ẩm độ cao).",
            "Thả thiên địch: nhện bắt mồi Phytoseiulus persimilis hoặc Neoseiulus californicus — hiệu quả trong nhà kính.",
            "Tiêu hủy lá bệnh nặng; vệ sinh dụng cụ và quần áo sau khi làm việc trong vườn bị nhiễm.",
        ],
        "treatments": [
            {"name": "Abamectin 36EC",  "img": "medicine/abamectin.jpg",  "price": "≈ 65.000đ/chai", "desc": "Diệt nhện tiếp xúc và vị độc mạnh. Pha 10ml/10 lít, phun kỹ mặt dưới lá. Phun 2 lần cách 5 ngày."},
            {"name": "Hexythiazox 5EC", "img": "medicine/hexythiazox.jpg", "price": "≈ 80.000đ/chai", "desc": "Ức chế lột xác, diệt trứng và nhện non hiệu quả. Pha 20ml/10 lít, dùng luân phiên với Abamectin."},
            {"name": "Comite 73EC",     "img": "medicine/comite.jpg",      "price": "≈ 75.000đ/chai", "desc": "Propargite đặc trị nhện, bền lâu 14–21 ngày. Pha 15ml/10 lít, phun 2 mặt lá."},
        ],
    },

    "Tomato__Target_Spot": {
        "description": (
            "Bệnh đốm mục tiêu trên cà chua do nấm Corynespora cassiicola gây ra. "
            "Triệu chứng đặc trưng: vết đốm tròn lớn (5–15mm) với các vòng đồng tâm xen kẽ nâu đậm–nâu nhạt giống hình bia ngắm. "
            "Bệnh xuất hiện trên lá ở mọi vị trí, cũng có thể tấn công thân và quả. "
            "Điều kiện ấm ẩm (24–28°C, ẩm độ >80%) thuận lợi cho bệnh phát triển. Lá bệnh vàng và rụng sớm."
        ),
        "advice": [
            "Phun Azoxystrobin 250SC liều 15ml/10 lít hoặc Difenoconazole 250EC liều 10ml/10 lít khi phát hiện đốm đầu tiên.",
            "Phun định kỳ 10–14 ngày/lần; luân phiên giữa thuốc tiếp xúc và nội hấp.",
            "Tỉa bỏ lá bệnh nặng và tiêu hủy xa khu vực canh tác.",
            "Vệ sinh vườn sau thu hoạch: thu gom tàn dư, cày lật đất phơi nắng để diệt bào tử.",
            "Tránh tưới nước lên lá vào chiều tối; cải thiện thông gió tán cây.",
            "Bón phân cân đối, tăng cường Canxi và Magiê để tăng sức đề kháng.",
        ],
        "treatments": [
            {"name": "Azoxystrobin 250SC",   "img": "medicine/azoxystrobin.jpg",   "price": "≈ 70.000đ/chai", "desc": "Nội hấp mạnh, phổ rộng. Pha 15ml/10 lít, tác dụng bảo vệ 14 ngày. Dùng phòng và trị."},
            {"name": "Difenoconazole 250EC", "img": "medicine/difenoconazole.jpg", "price": "≈ 85.000đ/chai", "desc": "Nội hấp đặc trị Corynespora. Pha 10ml/10 lít, phun khi bệnh xuất hiện, lặp lại 10 ngày sau."},
            {"name": "Topsin M 70WP",        "img": "medicine/topsin.jpg",         "price": "≈ 55.000đ/gói",  "desc": "Thiophanate-methyl lưu dẫn. Pha 50g/10 lít, hiệu quả với nhiều loại nấm đốm lá."},
        ],
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": (
            "Bệnh xoăn vàng lá cà chua do Tomato yellow leaf curl virus (TYLCV) gây ra, lây truyền qua bọ phấn trắng Bemisia tabaci. "
            "Triệu chứng: lá nhỏ, mép lá cuốn lên phía trên, màu vàng xanh, lá dày cứng bất thường. "
            "Cây nhiễm sớm bị còi cọc nặng, không ra hoa hoặc hoa rụng, quả nhỏ dị dạng, năng suất mất gần như hoàn toàn. "
            "Virus không chữa được; phòng ngừa bọ phấn trắng là biện pháp duy nhất hiệu quả."
        ),
        "advice": [
            "Phun thuốc trừ bọ phấn trắng ngay từ giai đoạn cây con: Thiamethoxam 25WG liều 5g/10 lít hoặc Dinotefuran 20SG liều 5g/10 lít.",
            "Nhổ bỏ và tiêu hủy NGAY cây nhiễm bệnh — virus lan qua bọ phấn rất nhanh, không để cây bệnh trong vườn.",
            "Sử dụng lưới chắn côn trùng (mesh <0.5mm) che chắn vườn ươm và vườn trồng.",
            "Trồng giống kháng TYLCV: TN386, HT7, Tyking, Anna; ưu tiên giống F1 kháng được chứng nhận.",
            "Đặt bẫy dính vàng để theo dõi mật độ bọ phấn; phun phòng khi bẫy bắt >5 con/bẫy/ngày.",
            "Không trồng cà chua gần thuốc lá, cà, ớt — các cây ký chủ phụ của TYLCV.",
        ],
        "treatments": [],
    },

    "Tomato__Tomato_mosaic_virus": {
        "description": (
            "Bệnh virus khảm cà chua do Tomato mosaic virus (ToMV) gây ra — thuộc nhóm Tobamovirus, cực kỳ bền vững. "
            "Triệu chứng: lá biến màu loang lổ xanh đậm xen xanh nhạt/vàng (mosaic), lá nhăn nheo, biến dạng, cây còi cọc. "
            "Virus lây qua tiếp xúc cơ học (dụng cụ, tay người), hạt giống nhiễm; không cần côn trùng môi giới. "
            "Virus tồn tại trong đất, tàn dư cây hàng chục năm và chịu nhiệt độ cao."
        ),
        "advice": [
            "Nhổ bỏ và đốt NGAY cây bệnh; không ủ phân xanh từ cây nhiễm.",
            "Khử trùng dụng cụ bằng dung dịch Javel 10% hoặc NaOH 1% SAU MỖI LẦN chạm vào cây.",
            "Rửa tay bằng xà phòng trước và sau khi làm việc trong vườn; tránh hút thuốc lá trong vườn (ToMV lây qua thuốc lá).",
            "Sử dụng hạt giống sạch bệnh có nguồn gốc rõ ràng; xử lý hạt bằng Na3PO4 10% trong 15 phút trước khi gieo.",
            "Trồng giống kháng ToMV: Savior, Tyking hoặc giống mang gen Tm-2².",
            "Không trồng cà chua, ớt, cà tím, khoai tây trên đất đã có dịch trong ít nhất 3 năm.",
        ],
        "treatments": [],
    },

    "Tomato_healthy": {
        "description": (
            "Cây cà chua đang phát triển khỏe mạnh, lá xanh tươi bóng, thân cứng, không có dấu hiệu đốm bệnh hay biến màu bất thường. "
            "Đây là dấu hiệu cây đang quang hợp hiệu quả và tích lũy dinh dưỡng tốt cho quả. "
            "Cần duy trì chế độ chăm sóc đúng kỹ thuật để đảm bảo năng suất và chất lượng quả."
        ),
        "advice": [
            "Tưới nước đều đặn, duy trì độ ẩm đất 65–75%; tránh tưới không đều gây nứt quả.",
            "Bón thúc NPK 12-6-22+TE khi cây ra hoa; tăng kali giúp quả chắc, ngọt và bảo quản lâu.",
            "Tỉa chồi nách định kỳ 1 tuần/lần để tập trung dinh dưỡng cho quả chính.",
            "Kiểm tra mặt dưới lá định kỳ để phát hiện sớm nhện đỏ, bọ phấn, sâu xanh.",
            "Phun phòng bệnh bằng Mancozeb hoặc Chlorothalonil 1 lần/2 tuần trong mùa mưa.",
            "Buộc cây vào cọc khi cao >50cm để tránh gãy đổ và lá chạm đất.",
        ],
        "treatments": [],
    },
}


def species_from_label(label: str) -> str:
    if label.startswith("Pepper"):
        return "Pepper bell"
    if label.startswith("Potato"):
        return "Potato"
    if label.startswith("Tomato"):
        return "Tomato"
    return "Unknown"


def validate_plant_image(image: Image.Image):
    try:
        img_array = np.array(image)
        if img_array.shape[0] < 128 or img_array.shape[1] < 128:
            return False, "Ảnh quá nhỏ (tối thiểu 128×128px)"

        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        green_mask  = cv2.inRange(hsv, np.array([35, 40, 40]),  np.array([85, 255, 255]))
        yellow_mask = cv2.inRange(hsv, np.array([20, 40, 40]),  np.array([35, 255, 255]))
        brown_mask  = cv2.inRange(hsv, np.array([10, 40, 20]),  np.array([20, 150, 100]))

        total_pixels = img_array.shape[0] * img_array.shape[1]
        plant_ratio = (np.sum(green_mask > 0) + np.sum(yellow_mask > 0) + np.sum(brown_mask > 0)) / total_pixels

        print(f"Plant color ratio: {plant_ratio:.3f}")

        if plant_ratio < 0.01:
            return False, f"Ảnh có rất ít đặc điểm thực vật ({plant_ratio*100:.1f}%). Có thể không phải lá cây."

        unique_colors = len(np.unique(img_array.reshape(-1, img_array.shape[2]), axis=0))
        if unique_colors < 20:
            return False, "Ảnh có quá ít màu sắc — có thể là ảnh minh họa hoặc chất lượng thấp."

        return True, f"Ảnh hợp lệ (tỷ lệ thực vật: {plant_ratio*100:.1f}%)"
    except Exception as e:
        return False, f"Lỗi xử lý ảnh: {str(e)}"


def check_supported_species(img_batch):
    if species_gate_stats is None:
        return True, "species_gate_missing", 0.0, "Unknown"

    centroids = species_gate_stats.get("centroids", {})
    global_threshold = float(species_gate_stats.get("global_threshold", 999.0))
    per_species_thresholds = species_gate_stats.get("thresholds", {})
    if not centroids:
        return True, "species_gate_empty", 0.0, "Unknown"

    feat = feature_extractor.predict(img_batch, verbose=0)[0]
    min_dist = 1e9
    nearest_species = "Unknown"
    for species, center in centroids.items():
        dist = float(np.linalg.norm(feat - np.array(center, dtype=np.float32)))
        if dist < min_dist:
            min_dist = dist
            nearest_species = species

    nearest_threshold = float(per_species_thresholds.get(nearest_species, global_threshold))
    strict_threshold = min(global_threshold, nearest_threshold) * SPECIES_DISTANCE_FACTOR
    is_supported = min_dist <= strict_threshold
    mapped_species = "Pepper bell" if nearest_species == "Pepper" else nearest_species
    reason = "supported_species" if is_supported else "unsupported_species"
    return is_supported, reason, min_dist, mapped_species


@app.get("/")
def home():
    return {"message": "🌱 Plant Disease Detection API is running!", "status": "healthy"}


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "num_classes": len(class_names),
        "classes": list(class_names.values()),
        "supported_species": SUPPORTED_SPECIES,
        "species_gate_loaded": species_gate_stats is not None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Vui lòng tải lên một tệp ảnh hợp lệ.")

        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 1) Validate ảnh có phải lá cây không
        is_valid, validation_message = validate_plant_image(image)
        if not is_valid:
            return JSONResponse(status_code=200, content={
                "status": "skipped",
                "reason": "not_leaf_image",
                "message": validation_message,
            })

        # 2) Tiền xử lý và dự đoán
        img = preprocess_image(image)
        preds = model.predict(img, verbose=0)
        pred_idx = int(np.argmax(preds))
        conf = float(np.max(preds))
        pred_class = class_names.get(str(pred_idx), "Unknown")

        top_k = min(3, preds.shape[1])
        top_predictions = [
            {"class": class_names.get(str(int(i)), "Unknown"), "confidence": round(float(preds[0][i]) * 100, 2)}
            for i in np.argsort(preds[0])[::-1][:top_k]
        ]

        # 3) Kiểm tra loài cây được hỗ trợ
        is_supported, species_reason, species_distance, nearest_species = check_supported_species(img)
        if not is_supported:
            return JSONResponse(status_code=200, content={
                "status": "skipped",
                "reason": "unsupported_species",
                "message": "Ảnh lá nhưng không thuộc 3 loài cây được hỗ trợ (ớt chuông, khoai tây, cà chua).",
                "nearest_supported_species": nearest_species,
                "supported_species": SUPPORTED_SPECIES,
                "top_predictions": top_predictions,
            })

        # 4) Kiểm tra độ tin cậy
        if conf < LOW_CONFIDENCE_THRESHOLD:
            return JSONResponse(status_code=200, content={
                "status": "uncertain",
                "predicted_class": pred_class,
                "display_name": DISPLAY_NAMES.get(pred_class, pred_class),
                "predicted_species": species_from_label(pred_class),
                "confidence": round(conf * 100, 2),
                "message": "Độ tin cậy thấp — vui lòng chụp lại ảnh rõ hơn, đủ sáng, lá chiếm phần lớn khung hình.",
                "top_predictions": top_predictions,
            })

        # 5) Lấy thông tin bệnh
        info = DISEASE_INFO.get(pred_class, {
            "description": "Chưa có mô tả chi tiết cho loại bệnh này.",
            "advice": ["Tiếp tục theo dõi và chăm sóc cây trồng. Tham khảo chuyên gia nông nghiệp nếu cần."],
            "treatments": [],
        })

        # 6) Encode ảnh thuốc thành base64 — bypass CORS hoàn toàn
        treatments_b64 = [
            {
                **t,
                "img": img_to_base64(os.path.join(BASE_DIR, "../frontend", t["img"]))
            }
            for t in info["treatments"]
        ]

        print(f"Predict: {pred_class} ({conf*100:.2f}%) | valid: {validation_message}")

        return {
            "status": "ok",
            "predicted_class": pred_class,
            "display_name": DISPLAY_NAMES.get(pred_class, pred_class),
            "predicted_species": species_from_label(pred_class),
            "confidence_label": confidence_label(conf),
            "is_healthy": "healthy" in pred_class.lower(),
            "description": info["description"],
            "advice": info["advice"],
            "treatments": treatments_b64,
            "top_predictions": top_predictions,
            "supported_species": SUPPORTED_SPECIES,
        }

    except HTTPException as e:
        raise e
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)