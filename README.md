Backend: Dùng FastAPI
Frontend: HTML/CSS/JS basic
Model: CNN train dựa vào data set
Dataset: PlantVillage (đã chia ra train/val/test)

Yêu cầu:
Python: khuyến nghị Python 3.11 để tương thích TensorFlow trên Windows
Framework: TensorFlow, FastAPI, Uvicorn, Pillow, Numpy, Scikit-learn

Hướng dẫn:

- Download zip
- Download enviroment (mở terminal trong vsc):
  py -3.11 -m venv .venv311
  .\.venv311\Scripts\activate
- Download framework:
  pip install tensorflow pillow numpy scikit-learn
  cd backend; pip install -r requirements.txt; cd ..
- Download package để train model
  cd train
  python clean_dataset.py
  python train_model.py
  cd ..
- Download package framework FastAPI
  cd backend; uvicorn app:app --reload --host 0.0.0.0 --port 8000; cd ..

Ghi chú pipeline mới:

- Bước clean sẽ tạo dataset sạch tại `dataset/PlantVillage_cleaned`.
- Train sẽ tạo thêm `models/species_gate_stats.json` để backend bỏ qua ảnh không thuộc 3 loài hỗ trợ.
- API `/predict` sẽ trả:
  - `status = ok`: ảnh đúng loài hỗ trợ, dự đoán bệnh/hay khỏe.
  - `status = uncertain`: ảnh đúng loài nhưng độ tin cậy thấp.
  - `status = skipped`: ảnh không phải lá hoặc không thuộc 3 loài hỗ trợ.
- Chạy live server trong index.html

WARNING !!!!!!

- BẮT BUỘC PHẢI CHẠY BACKEND TRƯỚC (NẾU ĐÃ DOWNLOAD TẤT CẢ NHỮNG CÁI Ở TRÊN THÌ ĐỂ NGUYÊN, KHÔNG TẮT) RỒI MỚI ĐƯỢC CHẠY LIVE SERVER
- NẾU LỠ TẮT BACKEND THÌ CHẠY COMMAND DƯỚI ĐÂY Ở TERMINAL ĐỂ CHẠY BACKEND
  uvicorn app:app --reload --host 0.0.0.0 --port 8000
- CÓ LỖI THÌ HỎI, TỰ SỬA MÀ LỖI THÌ TỰ CHỊU MÀ TỰ FIX NHÉ =)))))

-Ngonnnnnnnnnnnnnnnnnnnnnnnnnn
