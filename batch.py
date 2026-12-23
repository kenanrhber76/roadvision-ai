import cv2, os, shutil
from preprocess import ImageProcessor

proc = ImageProcessor()
SRC = "yol_hasar_dataset"
DST = "yol_hasar_dataset_enhanced"

for split in ["train", "val"]:
    src_img = os.path.join(SRC, "images", split)
    dst_img = os.path.join(DST, "images", split)
    dst_lbl = os.path.join(DST, "labels", split)
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)

    # Etiketleri olduğu gibi kopyala
    for f in os.listdir(os.path.join(SRC, "labels", split)):
        shutil.copy(os.path.join(SRC, "labels", split, f), dst_lbl)

    # Görüntüleri işle ve kaydet
    for f in os.listdir(src_img):
        if not f.endswith((".jpg", ".png")):
            continue
        img = cv2.imread(os.path.join(src_img, f))
        enhanced = proc.enhance_contrast(img)
        cv2.imwrite(os.path.join(dst_img, f), enhanced)
    print(f"✅ {split} tamamlandı.")

print("\n🎉 Enhanced dataset hazır. data.yaml'da path'i buna çevirerek eğitebilirsin.")