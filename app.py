import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from preprocess import ImageProcessor
import matplotlib.pyplot as plt

st.set_page_config(page_title="RoadVision AI", layout="wide")

st.title("🛣️ RoadVision AI - Akıllı Yol Hasarı Tespit Sistemi")
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Ayarlar")
conf_threshold = st.sidebar.slider("Güven Eşiği", 0.1, 1.0, 0.25, 0.05)
use_preprocessing = st.sidebar.checkbox("OpenCV Ön İşleme Uygula", value=True)

# Model yükle
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()
processor = ImageProcessor()

# Görüntü yükleme
uploaded_file = st.file_uploader("📷 Yol Fotoğrafı Yükle", type=["jpg", "png", "jpeg"])

if uploaded_file:
    # Görüntüyü oku
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Ön işleme (opsiyonel)
    if use_preprocessing:
        img_processed = processor.enhance_contrast(img)
    else:
        img_processed = img
    
    # Tahmin
    results = model.predict(img_processed, conf=conf_threshold)
    
    # Sonuçları göster
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📥 Orijinal Görüntü")
        st.image(img_rgb, use_column_width=True)
    
    with col2:
        st.subheader("🎯 Tespit Sonuçları")
        annotated = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, use_column_width=True)
    
    # İstatistikler
    st.markdown("---")
    st.subheader("📊 Analiz Raporu")
    
    detections = results[0].boxes
    if len(detections) > 0:
        # Sınıf sayıları
        class_counts = {}
        for box in detections:
            cls_name = model.names[int(box.cls[0])]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        
        col3, col4, col5 = st.columns(3)
        with col3:
            st.metric("🕳️ Çukur (Pothole)", class_counts.get('pothole', 0))
        with col4:
            st.metric("🕸️ Çatlak (Crack)", class_counts.get('crack', 0))
        with col5:
            st.metric("⭕ Rögar (Manhole)", class_counts.get('manhole', 0))
        
        # Detaylı liste
        st.markdown("### 🔍 Detaylı Tespitler")
        for i, box in enumerate(detections):
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0]) * 100
            st.write(f"{i+1}. **{cls_name}** - %{conf:.1f} güven")
    else:
        st.info("✅ Bu görüntüde hasar tespit edilmedi.")

# Footer
st.markdown("---")
st.markdown("**RoadVision AI** | Python + OpenCV + YOLOv8 + Streamlit")