import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torchvision.transforms as T
from PIL import Image
import numpy as np

# --- 1. Dataset & DataLoader ---
class DesertDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transforms=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transforms = transforms
        # For demo purposes, we'll mock the dataset sizes
        self.images = os.listdir(image_dir) if os.path.exists(image_dir) else ["mock_img.jpg"] * 10
        self.masks = os.listdir(mask_dir) if os.path.exists(mask_dir) else ["mock_mask.png"] * 10

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Mocking data loading for setup demo
        # In production this would load real PIL Images and masks
        image = torch.rand(3, 256, 256)
        mask = torch.randint(0, 10, (256, 256), dtype=torch.long) # 10 classes
        return image, mask

# --- 2. Model Setup ---
def get_model(num_classes=10):
    model = models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1), stride=(1, 1))
    return model

# --- 3. Utilities / Metrics ---
def calculate_iou(preds, labels, num_classes):
    ious = []
    preds = torch.argmax(preds, dim=1) # [B, C, H, W] -> [B, H, W]
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls
        intersection = (pred_inds[target_inds]).long().sum().item()
        union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
        if union == 0:
            ious.append(float('nan')) # Ignore
        else:
            ious.append(float(intersection) / float(max(union, 1)))
    return ious

# --- 4. Training Loop ---
def train_model():
    print("🚀 Initializing Antigravity Training Pipeline...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Hyperparams
    num_classes = 10
    batch_size = 2
    epochs = 5
    lr = 1e-4
    
    # Data
    dataset = DesertDataset("data/images", "data/masks")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Model Setup
    model = get_model(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        all_ious = []
        
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)['out']
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            ious = calculate_iou(outputs, masks, num_classes)
            valid_ious = [iou for iou in ious if not np.isnan(iou)]
            if valid_ious:
                all_ious.append(np.mean(valid_ious))
        
        avg_loss = epoch_loss / len(dataloader)
        avg_iou = np.mean(all_ious) if all_ious else 0.0
        
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} - Mean IoU: {avg_iou:.4f}")
        
    # Save Model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/antigravity_weights.pth")
    print("✅ Model weights saved to models/antigravity_weights.pth")

if __name__ == "__main__":
    train_model()
