import cv2, os, numpy as np, matplotlib.pyplot as plt
from preprocess import ImageProcessor

img_dir = "yol_hasar_dataset/images/train"
files = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))][:50]  # ilk 50
proc = ImageProcessor()

def contrast_score(img):
    """Standart sapma = kontrast ölçüsü"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return gray.std()

orig_scores, enh_scores = [], []

for fn in files:
    img = cv2.cvtColor(cv2.imread(os.path.join(img_dir, fn)), cv2.COLOR_BGR2RGB)
    orig_scores.append(contrast_score(img))
    enh_scores.append(contrast_score(proc.enhance_contrast(img)))

plt.figure(figsize=(10, 5))
plt.hist([orig_scores, enh_scores], bins=15, label=["Orijinal", "CLAHE Uygulanmış"], color=["#95a5a6", "#e74c3c"])
plt.title("Kontrast Dağılımı: Orijinal vs CLAHE")
plt.xlabel("Kontrast Skoru (Std. Sapma)")
plt.ylabel("Görüntü Sayısı")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(f"Ortalama kontrast - Orijinal: {np.mean(orig_scores):.2f}")
print(f"Ortalama kontrast - CLAHE   : {np.mean(enh_scores):.2f}")
print(f"İyileşme: %{(np.mean(enh_scores)-np.mean(orig_scores))/np.mean(orig_scores)*100:.1f}")