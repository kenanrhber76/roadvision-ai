import yaml
import os

with open("data.yaml", "r", encoding="utf-8") as f:
    data = yaml.load(f, Loader=yaml.SafeLoader)

print("✅ data.yaml başarıyla okundu!\n")
print(f"📁 Kök yol: {data['path']}")
print(f"📂 Train: {os.path.join(data['path'], data['train'])}")
print(f"📂 Val:   {os.path.join(data['path'], data['val'])}")
print(f"🏷️  Sınıflar: {data['names']}")
print(f"🔢 Sınıf sayısı (nc): {data['nc']}")

# Yolların gerçekten var olduğunu kontrol et
train_path = os.path.join(data['path'], data['train'])
val_path = os.path.join(data['path'], data['val'])
assert os.path.exists(train_path), f"❌ Train yolu yok: {train_path}"
assert os.path.exists(val_path), f"❌ Val yolu yok: {val_path}"
print("\n🎉 Tüm yollar doğrulandı! YOLO eğitimine hazırız.")