import os, cv2, random, matplotlib.pyplot as plt
from analyze import class_names  # üstteki dosyadan sınıf isimlerini al

img_dir  = "yol_hasar_dataset/images/train"
lbl_dir  = "yol_hasar_dataset/labels/train"

def draw_boxes(img_path, lbl_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if os.path.exists(lbl_path):
        for line in open(lbl_path):
            cid, xc, yc, bw, bh = map(float, line.split())
            x1 = int((xc - bw/2)*w); y1 = int((yc - bh/2)*h)
            x2 = int((xc + bw/2)*w); y2 = int((yc + bh/2)*h)
            cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,0), 2)
            cv2.putText(img, class_names[int(cid)], (x1, max(15,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    plt.figure(figsize=(7,7)); plt.imshow(img); plt.axis("off"); plt.show()

# Rastgele 3 örnek
for fn in random.sample([f for f in os.listdir(img_dir) if f.endswith((".jpg",".png"))], 3):
    draw_boxes(os.path.join(img_dir, fn),
               os.path.join(lbl_dir, os.path.splitext(fn)[0] + ".txt"))