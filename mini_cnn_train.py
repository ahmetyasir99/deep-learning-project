import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class MiniDroneDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform

        self.img_names = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        label_name = img_name.replace('.jpg', '.txt')
        label_path = os.path.join(self.label_dir, label_name)
        
        with open(label_path, 'r') as f:
            line = f.readline().strip()
            parts = line.split()
            coords = [float(p) for p in parts[1:5]] # x_merkez, y_merkez, genislik, yukseklik
            
        targets = torch.tensor(coords, dtype=torch.float32)
        return image, targets

class DroneNet(nn.Module):
    def __init__(self):
        super(DroneNet, self).__init__()
        
        self.features = nn.Sequential(
            # Girdi: 3 Kanal (RGB) x 224 x 224
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Çıktı: 16 x 112 x 112
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Çıktı: 32 x 56 x 56
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Çıktı: 64 x 28 x 28
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # Çıktı: 128 x 14 x 14
        )
        
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 512),
            nn.ReLU(),
            nn.Dropout(0.2),   # Ağın ezberlemesini önler
            nn.Linear(512, 4), # (x, y, w, h)
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        x = self.regressor(x)
        return x

def main():
    # Ekran kartını (RTX 3050) seç
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Sistem Hazırlanıyor... Kullanılan Cihaz: {device}")

    # Görüntüleri 640'tan 224'e düşür
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_dataset = MiniDroneDataset('mini_dataset/images/train', 'mini_dataset/labels/train', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)

    model = DroneNet().to(device)
    criterion = nn.MSELoss() # Ortalama Kare Hatası
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 50
    print(f"\nModel Mimarisi Oluşturuldu. Eğitim Başlıyor! (Toplam {epochs} Epoch)")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for i, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}] Tamamlandı | Ortalama Hata (MSE Loss): {avg_loss:.6f}")

    # Ağırlıkları Kaydet
    torch.save(model.state_dict(), 'drone_net_model.pth')
    print("\nHarika! Eğitim Bitti. Model ağırlıkları 'drone_net_model.pth' olarak kaydedildi.")

if __name__ == '__main__':
    main()