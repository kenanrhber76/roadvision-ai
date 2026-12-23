import cv2
import os
import matplotlib.pyplot as plt
from preprocess import ImageProcessor

# --- Görüntü seç (train klasöründen rastgele) ---
img_dir = "yol_hasar_dataset/images/train"
files = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]

# Görseldeki gibi gölgeli bir örnek seçmek için ilk dosyayı kullan
test_img_path = os.path.join(img_dir, files[0])
img = cv2.imread(test_img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # matplotlib için

# --- İşlemleri uygula ---
proc = ImageProcessor()
denoised  = proc.denoise_light(img)
enhanced  = proc.enhance_contrast(img)
shadow_rm = proc.remove_shadow(img)

# --- 2x2 grid ile göster ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
titles = ["Orijinal", "Gürültü Azaltma (Bilateral)", "Kontrast (CLAHE)", "Gölge Giderme"]
images = [img, denoised, enhanced, shadow_rm]

for ax, title, im in zip(axes.flat, titles, images):
    ax.imshow(im)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axis("off")

plt.suptitle("RoadVision AI - Ön İşleme Karşılaştırması", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.show()

print(f"\n✅ Demo tamam. İşlenen görüntü: {os.path.basename(test_img_path)}")