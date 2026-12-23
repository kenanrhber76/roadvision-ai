## 🔬 Model Sınırlamaları ve Gelecek Çalışmalar

### Mevcut Zayıf Noktalar (v1.0)
Modelin `crack` sınıfında düşük performans göstermesi (mAP50: 0.10) 
**tesadüfi değil, yapısal bir sorundur:**

> Yol çatlakları 200px uzun ama 3px genişliğindedir. Bounding box 
> formatı bunu 200×200'lük bir kutuyla temsil eder; kutunun %99'u 
> "boş yol"dur. Model bu gürültüyle boğuşur.

Bu, YOLO'nun (object detection) ince-uzun nesnelerdeki bilinen 
limitasyonudur.

### İyileştirme Yol Haritası (v2.0+)
- [ ] **Segmentasyon** (YOLOv8-seg / Mask R-CNN): çatlakları piksel 
      bazlı işaretleme → bounding box limitini aşar
- [ ] **Daha yüksek çözünürlük** (imgsz=800/1280): küçük hasarları korur
- [ ] **Büyük veri seti** (RDD2022, 47K+ görüntü): genelleme gücü
- [ ] **Sınıf ağırlıklı loss**: dengesiz sınıflara (crack) daha fazla önem
- [ ] **Video/stream modu**: canlı araç kamerasından sürekli analiz
- [ ] **Coğrafi harita**: tespit edilen hasarları harita üzerinde 
      işaretleyip belediyeye öncelik sıralı iş emri üretme

### v1.0 → v2.0 Beklenen Kazanım
| Metrik | v1.0 | v2.0 Hedef |
|--------|------|------------|
| mAP50 (tüm sınıflar) | 0.43 | 0.60+ |
| crack mAP50 | 0.10 | 0.35+ |