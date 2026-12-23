"""
RoadVision AI - Görüntü İşleme Modülü (OpenCV)
Yazar: Kenan Rehber
Amaç: Yol hasarı görüntülerini model için hazırlamak.
"""

import cv2
import numpy as np


class ImageProcessor:
    """Görüntü işleme pipeline'ını yöneten sınıf."""

    def __init__(self, target_size=(640, 640)):
        # YOLOv8'in varsayılan girdi boyutu 640x640'tır
        self.target_size = target_size

    # ---------- 1) BOYUTLANDIRMA ----------
    def resize(self, img):
        """Görüntüyü hedef boyuta orantılı şekilde getirir (padding ile)."""
        h, w = img.shape[:2]
        tw, th = self.target_size
        scale = min(tw / w, th / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

        # Siyah padding ile 640x640 yap
        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)  # YOLO'nun tercih ettiği gri
        x_off = (tw - nw) // 2
        y_off = (th - nh) // 2
        canvas[y_off:y_off+nh, x_off:x_off+nw] = resized
        return canvas

    # ---------- 2) GÜRÜLTÜ AZALTMA ----------
    def denoise(self, img, strength=10):
        """Non-Local Means Denoising: Kenarları koruyarak gürültü azaltır."""
        return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)

    def denoise_light(self, img):
        """Hızlı alternatif: Bilateral filter (kenar koruyucu blur)."""
        return cv2.bilateralFilter(img, d=7, sigmaColor=60, sigmaSpace=60)

    # ---------- 3) KONTRAST İYİLEŞTİRME (CLAHE) ----------
    def enhance_contrast(self, img, clip_limit=2.5, grid_size=8):
        """
        CLAHE: Adaptif histogram eşitleme.
        Neden HSV'de? Sadece parlaklık (V) kanalını işleriz, renk bozulmaz.
        Gölgedeki çatlakları ortaya çıkarmak için ideal.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
        v_enhanced = clahe.apply(v)

        merged = cv2.merge([h, s, v_enhanced])
        return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)

    # ---------- 4) GÖLGE GİDERME (Basit) ----------
    def remove_shadow(self, img):
        """
        Kaba gölge giderme: Görüntüyü grayscale'e çevirip,
        her pikseli bölgesel ortalamasına göre normalize eder.
        (Gerçekçi ama hızlı bir yöntem)
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Geniş bir çekirdek ile arka plan tahmini
        bg = cv2.medianBlur(gray, 51)
        # Normalize: (gray / bg) * 128
        corrected = cv2.divide(gray, bg, scale=128)
        # Bu grayscale döner; renkli için luminance map olarak uygula
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = corrected
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # ---------- 5) TAM PIPELINE ----------
    def process(self, img, steps=("resize", "denoise", "contrast")):
        """Seçilen adımları sırayla uygular."""
        result = img.copy()

        for step in steps:
            if step == "resize":
                result = self.resize(result)
            elif step == "denoise":
                result = self.denoise_light(result)   # hızlı versiyon
            elif step == "contrast":
                result = self.enhance_contrast(result)
            elif step == "shadow":
                result = self.remove_shadow(result)
            # Bilinmeyen step gelirse sessizce geç
        return result