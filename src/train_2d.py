import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
import numpy as np
import os
import glob
from tqdm import tqdm
import logging
from config import *

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class BrainTumor2DDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_files = sorted(glob.glob(f"{image_dir}/*.npy"))
        self.mask_files = sorted(glob.glob(f"{mask_dir}/*.npy"))
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        image = np.load(self.image_files[idx])  # [H, W, C]
        mask = np.load(self.mask_files[idx])    # [H, W, NUM_CLASSES]
        
        # Convert to PyTorch format [C, H, W]
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
        mask = torch.tensor(mask, dtype=torch.float32).permute(2, 0, 1)
        
        return image, mask

def create_model():
    """Create a 2D U-Net with pre-trained encoder"""
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet" if USE_PRETRAINED else None,
        in_channels=4,
        classes=NUM_CLASSES,
    )
    
    # Load your existing weights if available
    if USE_PRETRAINED and os.path.exists('models/best_model.pth'):
        try:
            state_dict_3d = torch.load('models/best_model.pth', map_location=DEVICE, weights_only=True)
            state_dict_2d = {}
            
            # Copy compatible weights
            for key, value in state_dict_3d.items():
                if 'conv' in key and value.ndim == 5:  # 3D conv
                    if value.shape[2] == 3:  # 3x3x3 kernel
                        state_dict_2d[key] = value[:, :, 1, :, :]  # Take middle slice
                    else:
                        state_dict_2d[key] = value.mean(dim=2)  # Average across depth
                elif value.ndim <= 2:  # Bias and batch norm weights
                    state_dict_2d[key] = value
            
            model.load_state_dict(state_dict_2d, strict=False)
            logging.info("Loaded weights from 3D model (adapted for 2D)")
        except Exception as e:
            logging.warning(f"Could not load 3D weights: {str(e)}")
    
    return model.to(DEVICE)

def train():
    # Create datasets
    dataset = BrainTumor2DDataset(f"{PREPROCESSED_PATH}/images", f"{PREPROCESSED_PATH}/masks")
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Model and optimizer with gradient clipping
    model = create_model()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Loss functions - SIMPLIFIED version to avoid NaN
    ce_loss_fn = nn.CrossEntropyLoss()
    dice_loss_fn = smp.losses.DiceLoss(mode="multiclass", from_logits=True, smooth=1.0)
    
    def safe_loss(y_pred, y_true):
        """Loss function with numerical stability checks"""
        target_classes = y_true.argmax(dim=1)
        
        # Check for NaN in predictions
        if torch.isnan(y_pred).any():
            logging.warning("NaN detected in predictions!")
            y_pred = torch.nan_to_num(y_pred, nan=0.0)
        
        ce_loss = ce_loss_fn(y_pred, target_classes)
        dice_loss = dice_loss_fn(y_pred, target_classes)
        
        # Check for NaN in loss
        if torch.isnan(ce_loss) or torch.isnan(dice_loss):
            logging.warning("NaN in loss components!")
            return torch.tensor(0.1, requires_grad=True, device=DEVICE)
        
        return ce_loss + dice_loss
    
    # Training loop with gradient clipping and NaN checks
    best_dice = 0
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        nan_detected = False
        
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            # Forward pass with NaN check
            outputs = model(images)
            if torch.isnan(outputs).any():
                logging.warning("NaN in model outputs, skipping batch")
                continue
                
            loss = safe_loss(outputs, masks)
            
            if torch.isnan(loss):
                logging.warning("NaN loss, skipping backward pass")
                continue
            
            # Backward pass with gradient clipping
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping to prevent explosions
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            epoch_loss += loss.item()
        
        # Skip validation if NaN was detected
        if nan_detected:
            logging.warning(f"Epoch {epoch+1}: NaN detected, skipping validation")
            continue
            
        # Validation
        val_dice = evaluate(model, val_loader)
        avg_loss = epoch_loss / len(train_loader) if len(train_loader) > 0 else float('nan')
        
        logging.info(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val Dice={val_dice:.4f}")
        
        # Save best model
        if not torch.isnan(torch.tensor(val_dice)) and val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            logging.info(f"New best model saved with Dice: {best_dice:.4f}")
    
    logging.info(f"Training complete. Best Dice: {best_dice:.4f}")

def evaluate(model, loader):
    model.eval()
    dice_scores = []
    
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            
            # Skip batch if NaN
            if torch.isnan(outputs).any():
                continue
                
            preds = outputs.argmax(dim=1)
            targets = masks.argmax(dim=1)
            
            # Calculate Dice for each class (skip background)
            for class_idx in range(1, NUM_CLASSES):
                pred_mask = (preds == class_idx)
                target_mask = (targets == class_idx)
                
                intersection = (pred_mask & target_mask).float().sum()
                union = pred_mask.float().sum() + target_mask.float().sum()
                
                # Avoid division by zero
                if union > 0:
                    dice = (2. * intersection) / (union + 1e-7)
                    dice_scores.append(dice.item())
    
    return np.mean(dice_scores) if dice_scores else 0

if __name__ == "__main__":
    train()