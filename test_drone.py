import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import random
import os

class DroneNet(nn.Module):
    def __init__(self):
        super(DroneNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 4),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        return self.regressor(x)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Modeli yükle
    model = DroneNet().to(device)
    model.load_state_dict(torch.load('drone_net_model.pth', map_location=device, weights_only=True))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    val_dir = 'mini_dataset/images/val'
    img_names = [f for f in os.listdir(val_dir) if f.endswith('.jpg')]
    random_img_name = random.choice(img_names)
    img_path = os.path.join(val_dir, random_img_name)

    print(f"Test ediliyor: {random_img_name}")

    image_pil = Image.open(img_path).convert("RGB")
    orig_w, orig_h = image_pil.size
    image_tensor = transform(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(image_tensor)

    preds = predictions[0].cpu().numpy()
    x_center_norm, y_center_norm, w_norm, h_norm = preds

    x_center = x_center_norm * orig_w
    y_center = y_center_norm * orig_h
    box_w = w_norm * orig_w
    box_h = h_norm * orig_h

    x_min = int(x_center - (box_w / 2))
    y_min = int(y_center - (box_h / 2))
    x_max = int(x_center + (box_w / 2))
    y_max = int(y_center + (box_h / 2))

    img_cv2 = cv2.imread(img_path)

    cv2.rectangle(img_cv2, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
    cv2.putText(img_cv2, 'Mini-CNN Target', (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    output_path = 'hedef_bulundu.jpg'
    cv2.imwrite(output_path, img_cv2)
    print(f"Dronun işaretlendiği fotoğraf şuraya kaydedildi: {output_path}")

if __name__ == '__main__':
    main()