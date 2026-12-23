"""
RoadVision AI - YOLOv8 Model Eğitimi
Yazar: Kenan Rehber
"""

from ultralytics import YOLO
import torch

# --- 1) Model yükle (pretrained ağırlıklarla başla) ---
model = YOLO("yolov8n.pt")  # nano versiyon (hızlı)

# --- 2) Eğitim parametreleri ---
results = model.train(
    data="data.yaml",          # 1. haftada oluşturduk
    epochs=50,                 # 50 tur (2000 görüntü için yeterli)
    imgsz=640,                 # 640x640 giriş boyutu
    batch=16,                  # her seferde 16 görüntü (RAM'e göre ayarla: 8 veya 16)
    name="roadvision_train",   # sonuçlar runs/detect/roadvision_train/ içine kaydedilir
    patience=10,               # 10 epoch iyileşme yoksa erken dur
    save=True,                 # en iyi modeli kaydet
    plots=True,                # eğitim grafiklerini oluştur
    device="cpu"               # GPU varsa "0" yap, yoksa "cpu"
)

print("\n✅ Eğitim tamamlandı!")
print(f"📊 En iyi mAP50: {results.results_dict.get('metrics/mAP50(B)', 0):.4f}")
print(f"📊 En iyi mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 0):.4f}")