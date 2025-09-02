import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from torch.utils.data import DataLoader
from train_2d import BrainTumor2DDataset, create_model
from config import *
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

def detailed_evaluation():
    # Load model
    model = create_model()
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    model.eval()
    
    # Load data
    dataset = BrainTumor2DDataset(f"{PREPROCESSED_PATH}/images", f"{PREPROCESSED_PATH}/masks")
    _, test_dataset = torch.utils.data.random_split(dataset, [0.8, 0.2])
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # Metrics storage
    all_preds = []
    all_targets = []
    dice_scores = {1: [], 2: [], 3: []}  # Necrotic, Edema, Enhancing
    
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            targets = masks.argmax(dim=1)
            
            # Store for overall metrics
            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy().flatten())
            
            # Calculate Dice per class
            for class_idx in range(1, NUM_CLASSES):
                pred_mask = (preds == class_idx)
                target_mask = (targets == class_idx)
                
                intersection = (pred_mask & target_mask).float().sum()
                union = pred_mask.float().sum() + target_mask.float().sum()
                dice = (2. * intersection) / (union + 1e-7)
                dice_scores[class_idx].append(dice.item())
    
    # Calculate overall metrics
    class_names = ['Background', 'Necrotic', 'Edema', 'Enhancing']
    
    print("=== PER-CLASS DICE SCORES ===")
    for i in range(1, NUM_CLASSES):
        mean_dice = np.mean(dice_scores[i])
        print(f"{class_names[i]}: {mean_dice:.4f}")
    
    print(f"\n=== OVERALL DICE ===: {np.mean([np.mean(scores) for scores in dice_scores.values()]):.4f}")
    
    # Confusion matrix (for non-background pixels only)
    non_bg_mask = np.array(all_targets) > 0
    cm = confusion_matrix(np.array(all_targets)[non_bg_mask], 
                         np.array(all_preds)[non_bg_mask], 
                         labels=[1, 2, 3])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names[1:], yticklabels=class_names[1:])
    plt.title('Confusion Matrix (Tumor Classes Only)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    # Save detailed report
    report = classification_report(all_targets, all_preds, 
                                  target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv('detailed_classification_report.csv')
    
    print("\n=== CLASSIFICATION REPORT ===")
    print(pd.DataFrame(report).transpose().round(4))

if __name__ == "__main__":
    detailed_evaluation()