import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import nibabel as nib
from sklearn.preprocessing import MinMaxScaler
import os
import glob
from tqdm import tqdm
import logging
from config import *

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def preprocess_2d_data():
    """Preprocess 3D MRI data into 2D slices with smart sampling"""
    os.makedirs(f"{PREPROCESSED_PATH}/images", exist_ok=True)
    os.makedirs(f"{PREPROCESSED_PATH}/masks", exist_ok=True)
    
    patient_dirs = sorted([d for d in glob.glob(f"{DATASET_PATH}/*") if os.path.isdir(d)])
    scaler = MinMaxScaler()
    
    slice_count = 0
    for patient_idx, patient_dir in enumerate(tqdm(patient_dirs)):
        try:
            patient_id = os.path.basename(patient_dir)
            
            # Load MRI modalities
            modalities = {}
            for mod in ['t1', 't1ce', 't2', 'flair']:
                mod_path = glob.glob(f"{patient_dir}/*{mod}*.nii")[0]
                img_data = nib.load(mod_path).get_fdata()
                img_data = scaler.fit_transform(img_data.reshape(-1, 1)).reshape(img_data.shape)
                modalities[mod] = img_data[56:184, 56:184, 13:141]  # Crop to 128x128x128
            
            # Load and process mask
            mask_path = glob.glob(f"{patient_dir}/*seg*.nii")[0]
            mask_data = nib.load(mask_path).get_fdata().astype(np.uint8)
            mask_data = mask_data[56:184, 56:184, 13:141]
            
            # Remap labels
            label_map = {0: 0, 1: 1, 2: 2, 4: 3}
            mask_remapped = np.zeros_like(mask_data)
            for old_label, new_label in label_map.items():
                mask_remapped[mask_data == old_label] = new_label
            
            # Create combined image (4 channels)
            combined_image = np.stack([modalities['t1'], modalities['t1ce'], 
                                      modalities['t2'], modalities['flair']], axis=-1)
            
            # Select meaningful slices (those with tumor tissue)
            tumor_slices = []
            for z in range(combined_image.shape[2]):
                if np.any(mask_remapped[:, :, z] > 0):  # Slice contains tumor
                    tumor_slices.append(z)
            
            # If not enough tumor slices, add some background slices
            if len(tumor_slices) < SLICES_PER_SCAN:
                all_slices = list(range(combined_image.shape[2]))
                background_slices = [s for s in all_slices if s not in tumor_slices]
                additional_slices = np.random.choice(background_slices, 
                                                   SLICES_PER_SCAN - len(tumor_slices), 
                                                   replace=False)
                tumor_slices.extend(additional_slices)
            else:
                tumor_slices = np.random.choice(tumor_slices, SLICES_PER_SCAN, replace=False)
            
            # Save each slice as separate 2D image
            for z in tumor_slices:
                image_slice = combined_image[:, :, z, :]  # [H, W, C]
                mask_slice = mask_remapped[:, :, z]       # [H, W]
                
                # One-hot encode mask
                mask_onehot = np.eye(NUM_CLASSES)[mask_slice]  # [H, W, NUM_CLASSES]
                
                # Save
                np.save(f"{PREPROCESSED_PATH}/images/slice_{slice_count}.npy", image_slice)
                np.save(f"{PREPROCESSED_PATH}/masks/slice_{slice_count}.npy", mask_onehot)
                slice_count += 1
                
        except Exception as e:
            logging.error(f"Error processing {patient_dir}: {str(e)}")
            continue
    
    logging.info(f"Preprocessing complete. Created {slice_count} 2D slices.")

if __name__ == "__main__":
    preprocess_2d_data()