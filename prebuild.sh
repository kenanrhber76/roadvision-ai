#!/bin/bash
echo "🔧 Sistem kütüphaneleri yükleniyor (cv2 için libGL)..."
apt-get update
apt-get install -y libgl1 libglib2.0-0
echo "✅ Kütüphaneler hazır!"
