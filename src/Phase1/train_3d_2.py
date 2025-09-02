import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import os
import glob
import numpy as np
import nibabel as nib
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy
import segmentation_models_pytorch as smp
from tqdm import tqdm
import matplotlib.pyplot as plt
import logging
import torch.nn.functional as F
import pandas as pd
import seaborn as sns
import streamlit as st

# Setup logging
logging.basicConfig(filename='segmentation_log.txt', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Constants
DATASET_PATH = 'G:/Ezitech Internship/task/data/BraTS2023/BraTS2020_TrainingData'
PREPROCESSED_PATH = 'G:/Ezitech Internship/task/data/BraTS2023_Preprocessed_3D'
NUM_CLASSES = 4  # Background, Necrotic Core, Edema, Enhancing Tumor
BATCH_SIZE = 2  # Reduced for stability
LEARNING_RATE = 1e-3
EPOCHS = 10  # Reduced for testing
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Functional Requirement 1: Load and Preprocess MRI Data
scaler = MinMaxScaler()

def preprocess_data():
    """Load multi-modal MRI (T1, T1c, T2, FLAIR), normalize, crop to 128x128x128, one-hot encode masks, save as .npy."""
    # Verify DATASET_PATH exists
    if not os.path.exists(DATASET_PATH):
        error_msg = f"DATASET_PATH does not exist: {DATASET_PATH}"
        logging.error(error_msg)
        raise FileNotFoundError(error_msg)

    # Get list of patient folders
    patient_dirs = sorted([d for d in glob.glob(f"{DATASET_PATH}/*") if os.path.isdir(d)])
    
    if not patient_dirs:
        error_msg = f"No patient folders found in DATASET_PATH: {DATASET_PATH}"
        logging.error(error_msg)
        raise FileNotFoundError(error_msg)
    
    logging.info(f"Found {len(patient_dirs)} patient folders.")
    
    if len(patient_dirs) < 300:  # Expect ~369 for BraTS 2020
        logging.warning(f"Only {len(patient_dirs)} patient folders found. Expected ~369 for BraTS 2020. Check dataset integrity.")

    os.makedirs(f"{PREPROCESSED_PATH}/images", exist_ok=True)
    os.makedirs(f"{PREPROCESSED_PATH}/masks", exist_ok=True)

    processed_count = 0
    for idx, patient_dir in enumerate(tqdm(patient_dirs, desc="Preprocessing")):
        try:
            # Define file paths for the patient
            patient_id = os.path.basename(patient_dir)
            t1_path = os.path.join(patient_dir, f"{patient_id}_t1.nii")
            t1ce_path = os.path.join(patient_dir, f"{patient_id}_t1ce.nii")
            t2_path = os.path.join(patient_dir, f"{patient_id}_t2.nii")
            flair_path = os.path.join(patient_dir, f"{patient_id}_flair.nii")
            mask_path = os.path.join(patient_dir, f"{patient_id}_seg.nii")

            # Log file paths for debugging
            logging.info(f"Processing {patient_id}: T1={t1_path}, T1ce={t1ce_path}, T2={t2_path}, FLAIR={flair_path}, Mask={mask_path}")

            # Verify all files exist
            if not all(os.path.exists(p) for p in [t1_path, t1ce_path, t2_path, flair_path, mask_path]):
                # Try alternative naming
                t1_path_alt = os.path.join(patient_dir, f"{patient_id}_t1n.nii")
                t1ce_path_alt = os.path.join(patient_dir, f"{patient_id}_t1c.nii")
                t2_path_alt = os.path.join(patient_dir, f"{patient_id}_t2w.nii")
                flair_path_alt = os.path.join(patient_dir, f"{patient_id}_t2f.nii")
                mask_path_alt = os.path.join(patient_dir, f"{patient_id}_seg.nii")
                
                if all(os.path.exists(p) for p in [t1_path_alt, t1ce_path_alt, t2_path_alt, flair_path_alt, mask_path_alt]):
                    t1_path, t1ce_path, t2_path, flair_path, mask_path = t1_path_alt, t1ce_path_alt, t2_path_alt, flair_path_alt, mask_path_alt
                    logging.info(f"Using alternative naming for {patient_id}")
                else:
                    logging.warning(f"Skipping {patient_id}: Missing one or more files")
                    available_files = glob.glob(os.path.join(patient_dir, "*.nii*"))
                    logging.info(f"Available files in {patient_dir}: {available_files}")
                    continue

            # Load and normalize each modality
            temp_image_t1 = nib.load(t1_path).get_fdata()
            temp_image_t1 = scaler.fit_transform(temp_image_t1.reshape(-1, 1)).reshape(temp_image_t1.shape)
            
            temp_image_t1ce = nib.load(t1ce_path).get_fdata()
            temp_image_t1ce = scaler.fit_transform(temp_image_t1ce.reshape(-1, 1)).reshape(temp_image_t1ce.shape)
            
            temp_image_t2 = nib.load(t2_path).get_fdata()
            temp_image_t2 = scaler.fit_transform(temp_image_t2.reshape(-1, 1)).reshape(temp_image_t2.shape)
            
            temp_image_flair = nib.load(flair_path).get_fdata()
            temp_image_flair = scaler.fit_transform(temp_image_flair.reshape(-1, 1)).reshape(temp_image_flair.shape)
            
            temp_mask = nib.load(mask_path).get_fdata().astype(np.uint8)

            # Log unique labels in mask
            logging.info(f"Unique labels in {patient_id} mask: {np.unique(temp_mask)}")

            # Crop to ROI (128x128x128)
            temp_combined_images = np.stack([temp_image_t1, temp_image_t1ce, temp_image_t2, temp_image_flair], axis=3)
            temp_combined_images = temp_combined_images[56:184, 56:184, 13:141]
            temp_mask = temp_mask[56:184, 56:184, 13:141]

            # Skip if mask is mostly background
            val, counts = np.unique(temp_mask, return_counts=True)
            if (1 - (counts[0] / counts.sum())) <= 0.01:
                logging.info(f"Skipping sample {patient_id}: mostly background")
                continue

            # Remap labels [0, 1, 2, 4] to [0, 1, 2, 3]
            label_map = {0: 0, 1: 1, 2: 2, 4: 3}
            temp_mask_mapped = np.zeros_like(temp_mask, dtype=np.uint8)
            for old_label, new_label in label_map.items():
                temp_mask_mapped[temp_mask == old_label] = new_label
            temp_mask = temp_mask_mapped

            # Log remapped labels
            logging.info(f"Remapped labels in {patient_id} mask: {np.unique(temp_mask)}")

            # One-hot encode mask
            temp_mask = F.one_hot(torch.tensor(temp_mask, dtype=torch.long), num_classes=NUM_CLASSES).numpy()

            # Save as .npy
            image_save_path = f"{PREPROCESSED_PATH}/images/image_{idx}.npy"
            mask_save_path = f"{PREPROCESSED_PATH}/masks/mask_{idx}.npy"
            np.save(image_save_path, temp_combined_images)
            np.save(mask_save_path, temp_mask)
            logging.info(f"Saved preprocessed files: {image_save_path}, {mask_save_path}")
            processed_count += 1

        except Exception as e:
            logging.error(f"Error processing {patient_id}: {str(e)}")
            continue
    
    if processed_count == 0:
        error_msg = "No samples were successfully preprocessed. Check dataset files and logs."
        logging.error(error_msg)
        raise RuntimeError(error_msg)
    
    logging.info(f"Preprocessing completed. Processed {processed_count} samples.")

# Custom Dataset
class BraTSDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_files = sorted(glob.glob(f"{image_dir}/*.npy"))
        self.mask_files = sorted(glob.glob(f"{mask_dir}/*.npy"))
        if not self.image_files:
            logging.error("No preprocessed image files found.")
            raise FileNotFoundError("No preprocessed image files found.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image = np.load(self.image_files[idx]).transpose(3, 0, 1, 2)  # To CHWD
        mask = np.load(self.mask_files[idx]).transpose(3, 0, 1, 2)
        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)

# Functional Requirement 2: Develop Segmentation Model (3D U-Net)
def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
        nn.Dropout(0.1 if out_channels <= 32 else 0.3),
        nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True)
    )

class UNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=NUM_CLASSES):
        super().__init__()
        # Encoder
        self.conv1 = double_conv(in_channels, 16)
        self.pool1 = nn.MaxPool3d(2)
        self.conv2 = double_conv(16, 32)
        self.pool2 = nn.MaxPool3d(2)
        self.conv3 = double_conv(32, 64)
        self.pool3 = nn.MaxPool3d(2)
        self.conv4 = double_conv(64, 128)
        self.pool4 = nn.MaxPool3d(2)
        # Bottleneck
        self.conv5 = double_conv(128, 256)
        # Decoder
        self.up6 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.conv6 = double_conv(256, 128)
        self.up7 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.conv7 = double_conv(128, 64)
        self.up8 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.conv8 = double_conv(64, 32)
        self.up9 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.conv9 = double_conv(32, 16)
        self.out_conv = nn.Conv3d(16, out_channels, kernel_size=1)

    def forward(self, x):
        c1 = self.conv1(x)
        p1 = self.pool1(c1)
        c2 = self.conv2(p1)
        p2 = self.pool2(c2)
        c3 = self.conv3(p2)
        p3 = self.pool3(c3)
        c4 = self.conv4(p3)
        p4 = self.pool4(c4)
        c5 = self.conv5(p4)
        u6 = self.up6(c5)
        u6 = torch.cat([u6, c4], dim=1)
        c6 = self.conv6(u6)
        u7 = self.up7(c6)
        u7 = torch.cat([u7, c3], dim=1)
        c7 = self.conv7(u7)
        u8 = self.up8(c7)
        u8 = torch.cat([u8, c2], dim=1)
        c8 = self.conv8(u8)
        u9 = self.up9(c8)
        u9 = torch.cat([u9, c1], dim=1)
        c9 = self.conv9(u9)
        return self.out_conv(c9)

# Loss Functions
dice_loss = smp.losses.DiceLoss(mode="multiclass", from_logits=True, smooth=1e-5)
focal_loss = smp.losses.FocalLoss(mode="multiclass", alpha=0.25, gamma=2.0)

def combined_loss(output, target):
    target = target.argmax(dim=1)  # For loss calculation
    return dice_loss(output, target) + focal_loss(output, target)

# Training Function
def train_model(model, train_loader, val_loader):
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2, amsgrad=True)
    best_loss = float('inf')
    metrics_df = pd.DataFrame(columns=['epoch', 'train_loss', 'train_iou', 'train_acc', 'val_loss', 'val_iou', 'val_acc'])

    for epoch in range(EPOCHS):
        # Train
        model.train()
        loss_record = MeanMetric()
        iou_record = MeanMetric()
        acc_record = MulticlassAccuracy(num_classes=NUM_CLASSES, average='macro').to(DEVICE)
        for data, target in tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{EPOCHS}"):
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model(data)
            loss = combined_loss(output, target)
            loss.backward()
            optimizer.step()
            pred = output.argmax(dim=1)
            tp, fp, fn, tn = smp.metrics.get_stats(pred, target.argmax(dim=1), mode='multiclass', num_classes=NUM_CLASSES)
            iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction='macro')
            acc_record.update(pred, target.argmax(dim=1))
            loss_record.update(loss)
            iou_record.update(iou)
        train_loss, train_iou, train_acc = loss_record.compute(), iou_record.compute(), acc_record.compute()
        logging.info(f"Train Epoch {epoch+1}: Loss={train_loss:.4f}, IoU={train_iou:.4f}, Acc={train_acc:.4f}")

        # Validate
        val_loss, val_iou, val_acc = evaluate_model(model, val_loader)
        logging.info(f"Val Epoch {epoch+1}: Loss={val_loss:.4f}, IoU={val_iou:.4f}, Acc={val_acc:.4f}")

        # Save checkpoint if improved
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), 'models/best_model.pth')
            logging.info("Model saved.")

        # Log to DF for reporting
        metrics_df.loc[epoch] = [epoch+1, train_loss.item(), train_iou.item(), train_acc.item(), val_loss.item(), val_iou.item(), val_acc.item()]

    # Generate report
    metrics_df.to_csv('evaluation_report.csv', index=False)
    sns.lineplot(data=metrics_df[['train_loss', 'val_loss']])
    plt.savefig('loss_plot.png')
    plt.close()
    logging.info("Training completed. Report saved.")

# Functional Requirement 3: Evaluate Model Performance
def evaluate_model(model, loader):
    model.eval()
    loss_record = MeanMetric()
    iou_record = MeanMetric()
    acc_record = MulticlassAccuracy(num_classes=NUM_CLASSES, average='macro').to(DEVICE)
    with torch.no_grad():
        for data, target in tqdm(loader, desc="Evaluating"):
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            loss = combined_loss(output, target)
            pred = output.argmax(dim=1)
            tp, fp, fn, tn = smp.metrics.get_stats(pred, target.argmax(dim=1), mode='multiclass', num_classes=NUM_CLASSES)
            iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction='macro')
            acc_record.update(pred, target.argmax(dim=1))
            loss_record.update(loss)
            iou_record.update(iou)
    return loss_record.compute(), iou_record.compute(), acc_record.compute()

# Functional Requirement 4: Detect Tumor Sub-Regions (handled by multi-class model)

# Functional Requirement 3 & 4: Visualize Segmentation
@torch.inference_mode()
def visualize_results(model, loader, num_samples=5):
    model.eval()
    for batch_idx, (data, target) in enumerate(loader):
        if batch_idx >= num_samples:
            break
        data = data.to(DEVICE)[0:1]  # Take first sample
        pred = model(data).argmax(dim=1).cpu().numpy()[0]
        original = data.cpu().numpy()[0, 0]  # First modality (T1)
        mask = target.argmax(dim=1).cpu().numpy()[0]

        # Overlay prediction on original (middle slice)
        middle = original.shape[0] // 2
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(original[middle], cmap='gray')
        ax[0].set_title('Original MRI (T1)')
        ax[1].imshow(mask[middle], cmap='jet')
        ax[1].set_title('Ground Truth Mask')
        ax[2].imshow(original[middle], cmap='gray')
        ax[2].imshow(pred[middle], cmap='jet', alpha=0.5)
        ax[2].set_title('Predicted Overlay')
        plt.savefig(f'visualization_{batch_idx}.png')
        plt.close()
    logging.info("Visualizations saved.")

# Functional Requirement 5: User Interface (using Streamlit)
def ui():
    st.title("Brain Tumor Segmentation")
    st.write("Upload MRI scans (T1, T1c, T2, FLAIR) in .nii format")
    uploaded_files = st.file_uploader("Choose .nii files", accept_multiple_files=True, type=['nii'])
    
    if uploaded_files and len(uploaded_files) == 4:
        try:
            modalities = []
            for file in uploaded_files:
                img = nib.load(file).get_fdata()
                img = scaler.fit_transform(img.reshape(-1, 1)).reshape(img.shape)
                modalities.append(img)
            combined = np.stack(modalities, axis=3)[56:184, 56:184, 13:141]
            combined = torch.tensor(combined.transpose(3, 0, 1, 2), dtype=torch.float32).unsqueeze(0).to(DEVICE)
            
            model = UNet3D()
            model.load_state_dict(torch.load('models/best_model.pth', map_location=DEVICE))
            model.to(DEVICE)
            model.eval()
            pred = model(combined).argmax(dim=1).cpu().numpy()[0]
            
            # Visualize
            middle = combined.shape[2] // 2
            st.image(combined[0, 0, middle].cpu().numpy(), caption='Original T1 Slice', use_column_width=True)
            st.image(pred[middle], caption='Segmented Tumor', use_column_width=True, clamp=True)
            logging.info("Inference performed via UI.")
        except Exception as e:
            st.error(f"Error processing files: {str(e)}")
            logging.error(f"UI inference error: {str(e)}")
    elif uploaded_files:
        st.warning("Please upload exactly 4 .nii files (T1, T1c, T2, FLAIR).")

# Main Execution
if __name__ == "__main__":
    # preprocess_data()
    # dataset = BraTSDataset(f"{PREPROCESSED_PATH}/images", f"{PREPROCESSED_PATH}/masks")
    # train_size = int(0.8 * len(dataset))
    # train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
    # train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    model = UNet3D().to(DEVICE)
    # train_model(model, train_loader, val_loader)
    visualize_results(model, val_loader)
    # ui()
