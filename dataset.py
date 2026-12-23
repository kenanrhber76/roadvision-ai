import os

# Ayıkladığın en dıştaki klasörün adını buraya tam olarak yaz.
# Örnek: "road-damage-dataset-potholes-cracks-and-manholes" 
# veya indirdiğin zip dosyasının adı neyse (uzantısı olmadan) o.
ana_klasor = "ana_klasor"

print(f"🔍 '{ana_klasor}' klasörünün yapısı taranıyor...\n")

def list_directory_structure(startpath):
    if not os.path.exists(startpath):
        print(f"❌ HATA: '{startpath}' adında bir klasör bulunamadı!")
        print("💡 İpucu: Bu python dosyasının olduğu klasörde mi, yoksa başka bir yerde mi? Tam yolu (C:/Users/...) yazmayı dene.")
        return

    for root, dirs, files in os.walk(startpath):
        # Girintileri ayarla (ağaç yapısı gibi görünmesi için)
        level = root.replace(startpath, '').count(os.sep)
        indent = ' ' * 4 * (level)
        print(f"{indent}📁 {os.path.basename(root)}/")
        
        subindent = ' ' * 4 * (level + 1)
        # Ekranı doldurmaması için her klasördeki ilk 3 dosyayı göster
        for f in files[:3]: 
            print(f"{subindent}📄 {f}")
        if len(files) > 3:
            print(f"{subindent}... ve {len(files)-3} dosya daha")
            
        # Sadece ilk 2 seviye klasörü göster, derinlere çok inme
        if level >= 2:
            dirs[:] = [] 

list_directory_structure(ana_klasor)