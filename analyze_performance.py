"""
RoadVision AI - Model Performans Analiz Modülü
4. Hafta: Eğitim sonrası detaylı değerlendirme
"""

from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
import os

class PerformanceAnalyzer:
    def __init__(self, model_path="best.pt", data_yaml="data.yaml"):
        self.model = YOLO(model_path)
        self.data_yaml = data_yaml
        self.metrics = None
    
    def run_evaluation(self, conf=0.25):
        """Tüm val seti üzerinde değerlendirme yapar."""
        self.metrics = self.model.val(data=self.data_yaml, conf=conf)
        return self.metrics
    
    def print_report(self):
        """Detaylı performans raporu yazdırır."""
        if self.metrics is None:
            self.run_evaluation()
        
        print("\n" + "=" * 50)
        print("🚀 ROADVISION AI - PERFORMANS RAPORU")
        print("=" * 50)
        print(f"📊 mAP50      : {self.metrics.box.map50:.4f}")
        print(f"📊 mAP50-95   : {self.metrics.box.map:.4f}")
        print(f"🎯 Precision  : {self.metrics.box.mp:.4f}")
        print(f"🔍 Recall     : {self.metrics.box.mr:.4f}")
        
        print("\n🏷️  Sınıf Bazlı mAP50:")
        for i, cls in enumerate(self.model.names):
            score = self.metrics.box.maps[i]
            bar = "█" * int(score * 20)
            print(f"   {cls:<12} : {score:.4f}  {bar}")
        
        # Değerlendirme
        avg = self.metrics.box.map50
        print("\n📝 Genel Değerlendirme:")
        if avg >= 0.70:
            print("   ✅ MÜKEMMEL - Production'a hazır!")
        elif avg >= 0.55:
            print("   👍 İYİ - Küçük iyileştirmelerle production'a alınabilir")
        elif avg >= 0.40:
            print("   ⚠️ ORTA - Veri artırma veya daha uzun eğitim gerekli")
        else:
            print("   ❌ ZAYIF - Model mimarisi veya veri seti gözden geçirilmeli")
    
    def plot_class_performance(self):
        """Sınıf bazlı performansı görselleştirir."""
        if self.metrics is None:
            self.run_evaluation()
        
        classes = list(self.model.names.values())
        scores = [self.metrics.box.maps[i] for i in range(len(classes))]
        
        plt.figure(figsize=(10, 6))
        colors = ['#e74c3c', '#3498db', '#2ecc71']
        bars = plt.bar(classes, scores, color=colors[:len(classes)])
        
        plt.title("RoadVision AI - Sınıf Bazlı mAP50", fontsize=14, fontweight="bold")
        plt.xlabel("Hasar Türü")
        plt.ylabel("mAP50 Skoru")
        plt.ylim(0, 1)
        plt.axhline(y=0.5, color='red', linestyle='--', label='Hedef (0.50)')
        plt.legend()
        
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, score + 0.02, 
                    f"{score:.3f}", ha="center", fontweight="bold")
        
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("class_performance.png", dpi=150)
        plt.show()
        print("📊 Grafik kaydedildi: class_performance.png")


# Kullanım
if __name__ == "__main__":
    analyzer = PerformanceAnalyzer(model_path="best.pt")
    analyzer.run_evaluation()
    analyzer.print_report()
    analyzer.plot_class_performance()