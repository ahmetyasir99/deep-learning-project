import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import DataLoader
from torchvision import transforms

from mini_cnn_train import MiniDroneDataset, DroneNet

def calculate_iou(box1, box2):
    b1_x1, b1_y1 = box1[0] - box1[2]/2, box1[1] - box1[3]/2
    b1_x2, b1_y2 = box1[0] + box1[2]/2, box1[1] + box1[3]/2
    
    b2_x1, b2_y1 = box2[0] - box2[2]/2, box2[1] - box2[3]/2
    b2_x2, b2_y2 = box2[0] + box2[2]/2, box2[1] + box2[3]/2

    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    b1_area = box1[2] * box1[3]
    b2_area = box2[2] * box2[3]
    union_area = b1_area + b2_area - inter_area

    if union_area == 0: return 0.0
    return inter_area / union_area

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("YOLO-Stili Kapsamlı Değerlendirme Başlatılıyor...")

    model = DroneNet().to(device)
    model.load_state_dict(torch.load('drone_net_model.pth', map_location=device, weights_only=True))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    val_dataset = MiniDroneDataset('mini_dataset/images/val', 'mini_dataset/labels/val', transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    all_targets = []
    all_outputs = []
    iou_scores = []
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            targets_np = targets[0].numpy()
            
            outputs = model(images)
            outputs_np = outputs[0].cpu().numpy()

            all_targets.append(targets_np)
            all_outputs.append(outputs_np)
            iou_scores.append(calculate_iou(outputs_np, targets_np))

    all_targets = np.array(all_targets)
    all_outputs = np.array(all_outputs)

    mse = mean_squared_error(all_targets, all_outputs)
    mae = mean_absolute_error(all_targets, all_outputs)
    rmse = np.sqrt(mse)
    r2 = r2_score(all_targets, all_outputs)

    IOU_THRESHOLD = 0.50
    TP = sum(1 for iou in iou_scores if iou >= IOU_THRESHOLD)
    FP = sum(1 for iou in iou_scores if iou < IOU_THRESHOLD)
    FN = sum(1 for iou in iou_scores if iou < IOU_THRESHOLD)
    
    Precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    Recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    F1_Score = 2 * (Precision * Recall) / (Precision + Recall) if (Precision + Recall) > 0 else 0

    print("\n📊 --- PDF DEĞERLENDİRME SONUÇLARI --- 📊")
    print(f"MSE: {mse:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")
    print(f"R² Score: {r2:.4f} (Modele güven oranı)")
    print(f"TP: {TP} | FP: {FP} | FN: {FN}")
    print(f"Precision: {Precision:.4f} | Recall: {Recall:.4f} | F1-Score: {F1_Score:.4f}")

    output_dir = 'val_pdf_metrics'
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(7, 5))
    cm = np.array([[TP, FN], [FP, 0]]) 
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Drone (Tahmin)', 'Arka Plan'], 
                yticklabels=['Drone (Gerçek)', 'Arka Plan'])
    plt.title('Confusion Matrix (IoU Threshold = 0.50)')
    plt.ylabel('Gerçek Sınıf')
    plt.xlabel('Tahmin Edilen Sınıf')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Confusion_Matrix.png'), dpi=300)
    plt.close()

    thresholds = np.linspace(0.1, 0.9, 50)
    precisions, recalls = [], []
    for t in thresholds:
        tp_t = sum(1 for iou in iou_scores if iou >= t)
        fp_t = sum(1 for iou in iou_scores if iou < t)
        fn_t = fp_t
        p = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
        r = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
        precisions.append(p)
        recalls.append(r)

    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, color='purple', linewidth=2, label='PR Curve')
    plt.title('Precision-Recall Eğrisi (Mini-CNN)')
    plt.xlabel('Recall (Duyarlılık)')
    plt.ylabel('Precision (Kesinlik)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'PR_Curve.png'), dpi=300)
    plt.close()

    metrics = ['MSE', 'MAE', 'RMSE']
    values = [mse, mae, rmse]
    plt.figure(figsize=(6, 4))
    sns.barplot(x=metrics, y=values, palette='viridis')
    plt.title('Regresyon Hata Metrikleri')
    plt.ylabel('Hata Değeri')
    plt.savefig(os.path.join(output_dir, 'Regression_Metrics.png'), dpi=300)
    plt.close()

    print(f"\n✅ Çizimler tamamlandı! Tüm profesyonel grafikler '{output_dir}' klasörüne kaydedildi.")

if __name__ == '__main__':
    main()