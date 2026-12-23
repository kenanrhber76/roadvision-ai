import streamlit as st
import cv2
import numpy as np
import os
import pandas as pd
from ultralytics import YOLO
from preprocess import ImageProcessor
import matplotlib.pyplot as plt

# --- Sayfa Ayarları ---
st.set_page_config(
    page_title="RoadVision AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Başlık ---
st.title("🛣️ RoadVision AI")
st.markdown("### Akıllı Yol Hasarı Tespit ve Analiz Platformu")
st.markdown("---")

# --- Sidebar Ayarları ---
st.sidebar.header("⚙️ Analiz Ayarları")
conf_threshold = st.sidebar.slider(
    "🎯 Güven Eşiği", 0.10, 1.00, 0.25, 0.05,
    help="Düşük = daha fazla tespit, Yüksek = daha kesin tespit"
)
use_preprocessing = st.sidebar.checkbox(
    "🔧 OpenCV Ön İşleme (CLAHE)", value=True,
    help="Kontrastı artırarak gölgedeki hasarları belirginleştirir"
)
st.sidebar.markdown("---")
st.sidebar.markdown("**📌 İpucu:** Sürücü bakış açısıyla çekilmiş fotoğraflar en iyi sonucu verir.")

# --- Model ve Processor ---
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()
processor = ImageProcessor()

# --- Görüntü Yükleme ---
tab1, tab2 = st.tabs(["📤 Fotoğraf Yükle", "🖼️ Örnek Görüntüler"])

uploaded_file = None

with tab1:
    uploaded_file = st.file_uploader(
        "Yol fotoğrafını buraya sürükle", type=["jpg", "png", "jpeg"]
    )

with tab2:
    sample_dir = "yol_hasar_dataset/images/val"
    if os.path.exists(sample_dir):
        samples = [f for f in os.listdir(sample_dir) if f.endswith((".jpg", ".png"))]
        chosen = st.selectbox("Örnek görüntü seç:", samples[:20])
        if st.button("🚀 Bu Görüntüyü Analiz Et"):
            uploaded_file = os.path.join(sample_dir, chosen)

# --- Analiz ---
if uploaded_file is not None:
    with st.spinner("🔍 Analiz ediliyor..."):
        # Görüntüyü oku
        if isinstance(uploaded_file, str):
            img = cv2.imread(uploaded_file)
        else:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            st.error("❌ Görüntü okunamadı!")
            st.stop()

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Ön işleme
        img_for_model = processor.enhance_contrast(img) if use_preprocessing else img

        # Tahmin
        results = model.predict(img_for_model, conf=conf_threshold, verbose=False)
        annotated = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # --- Sonuçları Göster ---
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📥 Orijinal Görüntü")
        st.image(img_rgb, width="stretch")
    with col2:
        st.subheader("🎯 Tespit Sonuçları")
        st.image(annotated_rgb, width="stretch")

    # --- İstatistikler ---
    st.markdown("---")
    st.subheader("📊 Analiz Raporu")

    detections = results[0].boxes
    total = len(detections)

    if total > 0:
        class_counts = {}
        details = []
        for box in detections:
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0]) * 100
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            details.append({"Hasar Türü": cls_name, "Güven (%)": round(conf, 1)})

        # Metrik kutuları
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Toplam Hasar", total)
        m2.metric("🕳️ Çukur", class_counts.get('pothole', 0))
        m3.metric("🕸️ Çatlak", class_counts.get('crack', 0))
        m4.metric("⭕ Rögar", class_counts.get('manhole', 0))

        # Pasta grafiği + Tablo
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Hasar Dağılımı")
            fig, ax = plt.subplots()
            labels = list(class_counts.keys())
            sizes = list(class_counts.values())
            colors = ['#e74c3c', '#3498db', '#2ecc71'][:len(labels)]
            ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
            ax.axis('equal')
            st.pyplot(fig)

        with col_b:
            st.markdown("#### Detaylı Liste")
            df = pd.DataFrame(details)
            st.dataframe(df, width="stretch")

        # CSV İndirme
        csv = df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="📥 Raporu CSV Olarak İndir",
            data=csv,
            file_name="roadvision_rapor.csv",
            mime="text/csv"
        )
    else:
        st.success("✅ Bu görüntüde hasar tespit edilmedi. Yol sağlam görünüyor!")

# --- Footer ---
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:gray;'>🛣️ RoadVision AI | Python + OpenCV + YOLOv8 + Streamlit</div>",
    unsafe_allow_html=True
)