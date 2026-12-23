from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import os, random

model = YOLO("best.pt")

img_dir = "yol_hasar_dataset/images/val"
lbl_dir = "yol_hasar_dataset/labels/val"

# Sadece İÇİNDE hasar etiketi OLAN görüntüleri seç
hasarli_goruntuler = []
for lbl in os.listdir(lbl_dir):
    if lbl.endswith(".txt"):
        with open(os.path.join(lbl_dir, lbl)) as f:
            if f.read().strip():  # dosya boş değilse = hasar var
                img_name = os.path.splitext(lbl)[0] + ".jpg"
                if os.path.exists(os.path.join(img_dir, img_name)):
                    hasarli_goruntuler.append(img_name)

print(f"📊 Val setinde hasar içeren {len(hasarli_goruntuler)} görüntü bulundu.")

# Rastgele 3 hasarlı görüntü test et
for fn in random.sample(hasarli_goruntuler, 3):
    test_img = os.path.join(img_dir, fn)
    results = model.predict(test_img, conf=0.25)  # eşiği 0.25'e düşürdük

    annotated = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(9, 9))
    plt.imshow(annotated)
    plt.title(f"Tespit: {len(results[0].boxes)} hasar | {fn}", fontsize=12)
    plt.axis("off")
    plt.show()

    for box in results[0].boxes:
        print(f"   - {model.names[int(box.cls[0])]}: %{float(box.conf[0])*100:.1f}")
    print("-" * 40)