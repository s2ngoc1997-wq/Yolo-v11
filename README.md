# Yolo-v11
Train yolo v11

Kết nối google drive
from google.colab import drive
drive.mount('/content/drive')

# Cài đặt thư viện Ultralytics bản mới nhất (đã hỗ trợ YOLOv11)
!pip install ultralytics

# Giải nén file zip để đọc dữ liệu 
import zipfile
import os

zip_path = '/content/drive/MyDrive/YOLOv11_Project/data.zip' # Đường dẫn file zip trên Drive
extract_path = '/content/datasets'

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
# Train dữ liệu 
from ultralytics import YOLO

# Khởi tạo model YOLOv11 (sử dụng bản nano 'n' cho nhanh hoặc 's' cho chính xác hơn)
model = YOLO('yolo11n.pt')

# Chạy dữ liệu

results = model.train(
    data='/content/datasets/data/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0, # Sử dụng GPU
    project='/content/drive/MyDrive/YOLOv11_Project/runs', # Lưu kết quả trực tiếp vào Drive
    name='train_v11'
)
