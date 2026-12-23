from ultralytics import YOLO

model = YOLO("best.pt")

# Tüm val seti üzerinde değerlendirme
metrics = model.val(data="data.yaml", conf=0.25)

print("\n" + "=" * 40)
print("📈 ROADVISION AI - PERFORMANS RAPORU")
print("=" * 40)
print(f"mAP50      : {metrics.box.map50:.4f}")
print(f"mAP50-95   : {metrics.box.map:.4f}")
print(f"Precision  : {metrics.box.mp:.4f}")
print(f"Recall     : {metrics.box.mr:.4f}")

print("\n🏷️  Sınıf Bazlı mAP50:")
for i, cls in enumerate(model.names):
    print(f"   {cls:<10}: {metrics.box.maps[i]:.4f}")