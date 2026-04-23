from ultralytics import YOLO

def main():
    print("Özel CBAM Mimarisini Yükleniyor...")
    model = YOLO('yolo-cbam.yaml') 

    print("Eğitim Başlıyor! (RTX 3050 için optimize edilmiştir)")
    
    results = model.train(
        resume=True,
        data='dataset.yaml',   # Veri seti dosyamız
        epochs=50,             # Toplam eğitim döngüsü
        imgsz=640,             # Görüntü boyutu
        batch=16,               # RTX 3050 VRAM'ini taşırmamak için batch size 16
        device=0,              # 0 numaralı GPU'yu (RTX 3050) kullan
        optimizer='AdamW',     # Küçük nesneler ve custom mimariler için daha iyi bir optimizasyon
        project='Drone_Avcisi',# Sonuçların kaydedileceği klasör
        name='CBAM_Model_v1',
        plots=True             # Loss grafiklerini otomatik çiz
    )
    
    print("Eğitim başarıyla tamamlandı.")

if __name__ == '__main__':
    main()