# evaluate_model.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import pandas as pd
import logging
import matplotlib.pyplot as plt
import seaborn as sns

# Import your custom classes and functions
# (You will need to copy the relevant parts or import from your file.py)
from train_3d_2 import BraTSDataset, UNet3D, PREPROCESSED_PATH, DEVICE, NUM_CLASSES

# Setup logging for the evaluation
logging.basicConfig(filename='evaluation_report_detailed.txt', level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

def evaluate_model_detailed(model, loader, device):
    """
    Evaluates the model, calculating Dice, IoU, and Sensitivity for each tumor sub-region
    while ignoring the background class (class 0).
    """
    model.eval()
    
    # We will store statistics for each class: [Necrotic, Edema, Enhancing]
    # We skip class 0 (background)
    num_tumor_classes = NUM_CLASSES - 1
    tissue_names = ['Necrotic Core', 'Edema', 'Enhancing Tumor']
    
    # Initialize lists to store metrics per batch for each class
    dice_scores = [[] for _ in range(num_tumor_classes)]
    iou_scores = [[] for _ in range(num_tumor_classes)]
    sensitivity_scores = [[] for _ in range(num_tumor_classes)]
    
    with torch.no_grad():
        for data, target in tqdm(loader, desc="Detailed Evaluation"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            # Convert predictions and targets from one-hot to class indices
            pred = output.argmax(dim=1)  # Shape: [B, H, W, D]
            true = target.argmax(dim=1)  # Shape: [B, H, W, D]
            
            # Calculate metrics for each sample in the batch
            for i in range(pred.shape[0]): # Iterate over batch
                p = pred[i].cpu().numpy()
                t = true[i].cpu().numpy()
                
                # Calculate for each tumor class (1, 2, 3 which correspond to indices 0, 1, 2 in our lists)
                for class_idx in range(1, NUM_CLASSES): 
                    tumor_class = class_idx
                    list_idx = class_idx - 1 # Map class 1,2,3 to list index 0,1,2
                    
                    # Get binary masks for this specific class
                    pred_mask = (p == tumor_class)
                    true_mask = (t == tumor_class)
                    
                    # Calculate intersection, union, etc.
                    intersection = np.logical_and(pred_mask, true_mask).sum()
                    union = np.logical_or(pred_mask, true_mask).sum()
                    total_true = true_mask.sum()
                    
                    # Avoid division by zero
                    dice = (2. * intersection) / (pred_mask.sum() + total_true + 1e-7)
                    iou = intersection / (union + 1e-7)
                    sensitivity = intersection / (total_true + 1e-7) # True Positive Rate
                    
                    dice_scores[list_idx].append(dice)
                    iou_scores[list_idx].append(iou)
                    sensitivity_scores[list_idx].append(sensitivity)
                    
    # Calculate mean metrics for each class across the whole dataset
    mean_dice = [np.mean(scores) for scores in dice_scores]
    mean_iou = [np.mean(scores) for scores in iou_scores]
    mean_sensitivity = [np.mean(scores) for scores in sensitivity_scores]
    
    return tissue_names, mean_dice, mean_iou, mean_sensitivity

def main():
    """Main function to run the detailed evaluation."""
    logging.info("Starting detailed model evaluation focused on tumor sub-regions.")
    
    # 1. Load the dataset
    try:
        dataset = BraTSDataset(f"{PREPROCESSED_PATH}/images", f"{PREPROCESSED_PATH}/masks")
        # Let's use the validation set for evaluation. Adjust the split if needed.
        _, val_dataset = torch.utils.data.random_split(dataset, [0.8, 0.2])
        val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
    except Exception as e:
        logging.error(f"Failed to load dataset: {e}")
        print(f"Error loading dataset: {e}")
        return

    # 2. Load the trained model
    model = UNet3D().to(DEVICE)
    try:
        model.load_state_dict(torch.load('models/best_model.pth', map_location=DEVICE))
        print("Model loaded successfully.")
        logging.info("Model weights loaded from best_model.pth")
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        print(f"Error loading model: {e}")
        return

    # 3. Run the detailed evaluation
    print("Evaluating model performance on tumor sub-regions...")
    tissue_names, mean_dice, mean_iou, mean_sensitivity = evaluate_model_detailed(model, val_loader, DEVICE)
    
    # 4. Create and display a comprehensive report
    report_data = {
        'Tumor Sub-Region': tissue_names,
        'Dice Coefficient': mean_dice,
        'IoU (Jaccard Index)': mean_iou,
        'Sensitivity (Recall)': mean_sensitivity
    }
    df_report = pd.DataFrame(report_data)
    
    # Print to console
    print("\n" + "="*60)
    print("EVALUATION REPORT: TUMOR SUB-REGION PERFORMANCE")
    print("="*60)
    print(df_report.round(4))
    print("="*60)
    # Also print mean metrics across all tumor classes
    print(f"Mean Dice (Across Tumor Classes): {np.mean(mean_dice):.4f}")
    print(f"Mean IoU (Across Tumor Classes): {np.mean(mean_iou):.4f}")
    print("="*60)
    
    # Log to file
    logging.info("Detailed Evaluation Results:\n" + df_report.to_string())
    logging.info(f"Mean Dice (Across Tumor Classes): {np.mean(mean_dice):.4f}")
    
    # 5. Save the report to a CSV file
    df_report.to_csv('detailed_tumor_metrics_report.csv', index=False)
    print("Detailed report saved to 'detailed_tumor_metrics_report.csv'")
    logging.info("Report saved to CSV.")
    
    # 6. (Optional) Create a visual bar plot for Dice scores
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Tumor Sub-Region', y='Dice Coefficient', data=df_report)
    plt.title('Dice Coefficient by Tumor Sub-Region')
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig('dice_scores_by_region.png')
    plt.close()
    print("Visualization saved to 'dice_scores_by_region.png'")

if __name__ == "__main__":
    main()