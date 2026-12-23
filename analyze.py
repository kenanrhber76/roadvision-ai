import os
import json
import matplotlib.pyplot as plt
from collections import Counter

# --- YOLLAR ---
coco_json_path = "ana_klasor/annotations_coco.json"
labels_train = "yol_hasar_dataset/labels/train"
labels_val   = "yol_hasar_dataset/labels/val"

# --- 1) COCO json'dan GERÇEK sınıf isimlerini otomatik çek ---
with open(coco_json_path, "r", encoding="utf-8") as f:
    coco = json.load(f)

# Kategorileri id'ye göre sırala ve YOLO'nun 0 tabanlı sırasına eşle
cats = sorted(coco["categories"], key=lambda x: x["id"])
class_names = {i: c["name"] for i, c in enumerate(cats)}

print("🏷️  Tespit edilen sınıflar:")
for i, name in class_names.items():
    print(f"   {i}: {name}\n")

# --- 2) Etiketleri say ---
def count_classes(labels_dir):
    counts = Counter()
    n_imgs = 0
    if not os.path.exists(labels_dir):
        print(f"⚠️  '{labels_dir}' bulunamadı!")
        return counts, 0
    for fn in os.listdir(labels_dir):
        if fn.endswith(".txt"):
            n_imgs += 1
            with open(os.path.join(labels_dir, fn), "r") as f:
                for line in f:
                    if line.strip():
                        counts[int(line.split()[0])] += 1
    return counts, n_imgs

train_counts, train_imgs = count_classes(labels_train)
val_counts,   val_imgs   = count_classes(labels_val)
total_counts = train_counts + val_counts

print(f"🖼️  Train görüntü: {train_imgs} | Val görüntü: {val_imgs}")
print(f"📦 Toplam hasar etiketi: {sum(total_counts.values())}\n")

print("📌 Sınıf Dağılımı:")
for i, name in class_names.items():
    c = total_counts.get(i, 0)
    bar = "█" * (c // 50)
    print(f"   {name:<12} : {c:>6}  {bar}")

# --- 3) Matplotlib ile çubuk grafik ---
names  = list(class_names.values())
counts = [total_counts.get(i, 0) for i in range(len(names))]

plt.figure(figsize=(9, 5))
bars = plt.bar(names, counts, color=["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"][:len(names)])
plt.title("RoadVision AI - Sınıf Dağılımı", fontsize=14, fontweight="bold")
plt.xlabel("Hasar Türü")
plt.ylabel("Etiket Sayısı")
for b, v in zip(bars, counts):
    plt.text(b.get_x() + b.get_width()/2, v + 10, str(v), ha="center", fontweight="bold")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()