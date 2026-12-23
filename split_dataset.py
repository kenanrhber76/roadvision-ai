import os
import shutil
import random

# Kaynak klasörler
source_images = "ana_klasor/images"
source_labels = "ana_klasor/labels-YOLO"  # YOLO formatını kullanıyoruz

# Hedef klasörler (oluşturulacak)
target_base = "yol_hasar_dataset"

# Klasör yapısını oluştur
os.makedirs(f"{target_base}/images/train", exist_ok=True)
os.makedirs(f"{target_base}/images/val", exist_ok=True)
os.makedirs(f"{target_base}/labels/train", exist_ok=True)
os.makedirs(f"{target_base}/labels/val", exist_ok=True)

# Tüm görüntü dosyalarını listele
image_files = [f for f in os.listdir(source_images) if f.endswith(('.jpg', '.jpeg', '.png'))]

# Karıştır ve %80 train, %20 val olarak ayır
random.seed(42)  # Tekrarlanabilir sonuç için
random.shuffle(image_files)

split_idx = int(len(image_files) * 0.8)
train_files = image_files[:split_idx]
val_files = image_files[split_idx:]

print(f"📊 Toplam görüntü: {len(image_files)}")
print(f"📊 Eğitim seti: {len(train_files)} görüntü")
print(f"📊 Doğrulama seti: {len(val_files)} görüntü\n")

# Dosyaları kopyala
def copy_files(file_list, split_type):
    for img_file in file_list:
        # Görüntüyü kopyala
        src_img = os.path.join(source_images, img_file)
        dst_img = os.path.join(target_base, f"images/{split_type}", img_file)
        shutil.copy2(src_img, dst_img)
        
        # Etiketi kopyala (aynı isimde .txt dosyası)
        label_file = img_file.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
        src_lbl = os.path.join(source_labels, label_file)
        dst_lbl = os.path.join(target_base, f"labels/{split_type}", label_file)
        
        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, dst_lbl)
        else:
            print(f"⚠️  Uyarı: {label_file} etiket dosyası bulunamadı!")

print("🔄 Dosyalar kopyalanıyor...")
copy_files(train_files, "train")
copy_files(val_files, "val")

print("✅ Veri seti başarıyla ayrıldı!")
print(f"📁 Yeni yapı: {target_base}/")