import os
import random
import shutil

# Klasör Yolları
SOURCE_DIR = 'drone_dataset'  # Orijinal devasa veri setin
DEST_DIR = 'mini_dataset'     # Yeni oluşturacağımız hafif veri seti

# Alınacak Örnek Sayıları
NUM_TRAIN = 10000
NUM_VAL = 1000

def create_subset(split_type, num_samples):
    src_images = os.path.join(SOURCE_DIR, 'images', split_type)
    src_labels = os.path.join(SOURCE_DIR, 'labels', split_type)
    
    dest_images = os.path.join(DEST_DIR, 'images', split_type)
    dest_labels = os.path.join(DEST_DIR, 'labels', split_type)
    
    # Yeni klasörleri oluştur (Eğer yoksa)
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(dest_labels, exist_ok=True)
    
    # Orijinal klasördeki tüm .jpg dosyalarının listesini al
    all_images = [f for f in os.listdir(src_images) if f.endswith('.jpg')]
    
    # Rastgele seçim yapabilmek için listeyi karıştır
    # (seed=42 ile kodu her çalıştırdığında aynı rastgele resimleri seçmesini sağlıyoruz)
    random.seed(42)
    selected_images = random.sample(all_images, min(num_samples, len(all_images)))
    
    print(f"{split_type.upper()} seti için {len(selected_images)} adet görüntü seçiliyor ve kopyalanıyor...")
    
    for img_name in selected_images:
        # Sadece dosya ismini al (uzantısız) -> örn: drone_train_15
        base_name = os.path.splitext(img_name)[0]
        txt_name = base_name + '.txt'
        
        # Kopyalama Yolları
        src_img_path = os.path.join(src_images, img_name)
        dest_img_path = os.path.join(dest_images, img_name)
        
        src_txt_path = os.path.join(src_labels, txt_name)
        dest_txt_path = os.path.join(dest_labels, txt_name)
        
        # Resmi yeni klasöre kopyala
        shutil.copy(src_img_path, dest_img_path)
        
        # İlgili .txt etiket dosyasını kopyala (Görüntüde dron varsa txt mevcuttur)
        if os.path.exists(src_txt_path):
            shutil.copy(src_txt_path, dest_txt_path)

def main():
    print("Mini-CNN için Veri Küçültme İşlemi Başlıyor...\n")
    
    create_subset('train', NUM_TRAIN)
    create_subset('val', NUM_VAL)
    
    print("\nİşlem Tamamlandı! Yeni ve hafif veri setiniz 'mini_dataset' klasöründe hazır.")

if __name__ == "__main__":
    main()