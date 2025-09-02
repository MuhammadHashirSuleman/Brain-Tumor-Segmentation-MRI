import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
import torch
from config import *

def visualize_predictions(model, num_samples=5):
    """Visualize model predictions on sample slices"""
    dataset = BrainTumor2DDataset(f"{PREPROCESSED_PATH}/images", f"{PREPROCESSED_PATH}/masks")
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    model.eval()
    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, mask = dataset[idx]
            image = image.unsqueeze(0).to(DEVICE)
            
            prediction = model(image)
            pred_mask = prediction.argmax(dim=1).squeeze().cpu().numpy()
            true_mask = mask.argmax(dim=0).cpu().numpy()
            image = image.squeeze().cpu().numpy()[0]  # First channel
            
            # Plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(image, cmap='gray')
            axes[0].set_title('Input MRI (T1)')
            axes[0].axis('off')
            
            axes[1].imshow(true_mask, cmap='jet', vmin=0, vmax=3)
            axes[1].set_title('Ground Truth')
            axes[1].axis('off')
            
            axes[2].imshow(pred_mask, cmap='jet', vmin=0, vmax=3)
            axes[2].set_title('Prediction')
            axes[2].axis('off')
            
            plt.savefig(f'prediction_{i}.png')
            plt.close()

def reconstruct_3d_from_2d(model, patient_dir):
    """Reconstruct 3D segmentation from 2D slice predictions with post-processing"""
    import nibabel as nib
    from scipy.ndimage import gaussian_filter, label
    from sklearn.preprocessing import MinMaxScaler
    
    scaler = MinMaxScaler()
    
    # Load all MRI modalities for the patient
    modalities = {}
    mod_files = {
        't1': glob.glob(f"{patient_dir}/*t1*.nii")[0],
        't1ce': glob.glob(f"{patient_dir}/*t1ce*.nii") or glob.glob(f"{patient_dir}/*t1c*.nii"),
        't2': glob.glob(f"{patient_dir}/*t2*.nii")[0],
        'flair': glob.glob(f"{patient_dir}/*flair*.nii")[0]
    }
    
    # Handle alternative naming for t1ce
    if isinstance(mod_files['t1ce'], list):
        mod_files['t1ce'] = mod_files['t1ce'][0]
    
    # Load and preprocess each modality
    for mod_name, mod_path in mod_files.items():
        img_data = nib.load(mod_path).get_fdata()
        img_data = scaler.fit_transform(img_data.reshape(-1, 1)).reshape(img_data.shape)
        modalities[mod_name] = img_data[56:184, 56:184, 13:141]  # Crop to 128x128x128
    
    # Create combined 3D volume [H, W, D, C]
    combined_3d = np.stack([modalities['t1'], modalities['t1ce'], 
                          modalities['t2'], modalities['flair']], axis=-1)
    
    # Process each slice individually
    model.eval()
    all_predictions = []
    
    with torch.no_grad():
        for z in tqdm(range(combined_3d.shape[2]), desc="Processing slices"):
            # Get 2D slice [H, W, C]
            slice_2d = combined_3d[:, :, z, :]
            
            # Convert to tensor [C, H, W]
            slice_tensor = torch.tensor(slice_2d, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            
            # Predict
            prediction = model(slice_tensor)
            pred_mask = prediction.argmax(dim=1).squeeze().cpu().numpy()  # [H, W]
            
            all_predictions.append(pred_mask)
    
    # Stack predictions to form 3D volume [H, W, D]
    prediction_3d = np.stack(all_predictions, axis=2)
    
    # Apply 3D post-processing for consistency
    prediction_3d = apply_3d_postprocessing(prediction_3d)
    
    return prediction_3d, combined_3d

def apply_3d_postprocessing(prediction_3d):
    """Apply 3D consistency checks and smoothing"""
    from scipy.ndimage import label, binary_closing
    
    processed_3d = prediction_3d.copy()
    
    # Process each tumor class separately
    for class_idx in range(1, NUM_CLASSES):  # Skip background
        # Create binary mask for this class
        class_mask = (prediction_3d == class_idx)
        
        # Apply 3D connected components to remove small isolated predictions
        labeled_array, num_features = label(class_mask)
        
        # Remove small components (likely noise)
        for i in range(1, num_features + 1):
            component_size = np.sum(labeled_array == i)
            if component_size < 50:  # Remove very small predictions
                processed_3d[labeled_array == i] = 0
        
        # Apply mild 3D Gaussian smoothing (preserves edges)
        class_mask_processed = (processed_3d == class_idx)
        class_mask_smoothed = gaussian_filter(class_mask_processed.astype(float), sigma=0.8) > 0.3
        
        # Update processed volume
        processed_3d[class_mask_smoothed] = class_idx
        processed_3d[~class_mask_smoothed & (processed_3d == class_idx)] = 0
    
    return processed_3d

def save_3d_prediction(prediction_3d, output_path):
    """Save 3D prediction as NIfTI file"""
    import nibabel as nib
    
    # Create NIfTI image
    affine = np.eye(4)  # Identity affine matrix
    nifti_img = nib.Nifti1Image(prediction_3d.astype(np.uint8), affine)
    
    # Save file
    nib.save(nifti_img, output_path)
    print(f"3D prediction saved to: {output_path}")