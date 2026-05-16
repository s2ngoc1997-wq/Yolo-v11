import cv2
from ultralytics import YOLO

# 1. Nạp bộ não best.pt
model = YOLO('best.pt')

# 2. Mở Webcam (thử đổi 0 hoặc 1 tùy camera)
cap = cv2.VideoCapture(1)

print("Đang khởi động Camera... Bấm phím 'q' để thoát")

while cap.isOpened():
    success, frame = cap.read()
    
    if not success:
        print("Không thể đọc dữ liệu từ Camera.")
        break

    # 3. Đưa khung hình vào mô hình để dự đoán
    # stream=True giúp tối ưu bộ nhớ khi chạy real-time
    results = model(frame, stream=True)

    # 4. Vẽ kết quả nhận diện lên khung hình và hiển thị
    for r in results:
        annotated_frame = r.plot()  # Hàm tự động vẽ box và label của Ultralytics
        cv2.imshow("YOLOv8 Webcam", annotated_frame)

    # Bấm 'q' trên bàn phím để tắt cửa sổ camera
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()