import os
import glob
import nibabel as nib
import numpy as np
import logging

# Setup logging
logging.basicConfig(filename='segmentation_log.txt', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Constants
DATASET_PATH = 'G:/Ezitech Internship/task/BraTS2023/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData'

def load_mri_scans():
    """Load multi-modal MRI scans (T1, T1c, T2, FLAIR) and segmentation masks from the BraTS dataset."""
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
    
    if len(patient_dirs) < 10:
        logging.warning(f"Only {len(patient_dirs)} patient folders found. Expected ~369 for BraTS 2020. Check dataset integrity.")

    loaded_scans = []
    for idx, patient_dir in enumerate(patient_dirs):
        try:
            # Define file paths for the patient
            patient_id = os.path.basename(patient_dir)
            t1_path = os.path.join(patient_dir, f"{patient_id}_t1.nii")
            t1ce_path = os.path.join(patient_dir, f"{patient_id}_t1ce.nii")
            t2_path = os.path.join(patient_dir, f"{patient_id}_t2.nii")
            flair_path = os.path.join(patient_dir, f"{patient_id}_flair.nii")
            mask_path = os.path.join(patient_dir, f"{patient_id}_seg.nii")

            # Log file paths for debugging
            logging.info(f"Checking {patient_id}: T1={t1_path}, T1ce={t1ce_path}, T2={t2_path}, FLAIR={flair_path}, Mask={mask_path}")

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

            # Load each modality and mask
            t1_img = nib.load(t1_path).get_fdata()
            t1ce_img = nib.load(t1ce_path).get_fdata()
            t2_img = nib.load(t2_path).get_fdata()
            flair_img = nib.load(flair_path).get_fdata()
            mask = nib.load(mask_path).get_fdata().astype(np.uint8)

            # Verify shapes
            expected_shape = t1_img.shape
            if not (t1ce_img.shape == t2_img.shape == flair_img.shape == mask.shape == expected_shape):
                logging.warning(f"Shape mismatch in {patient_id}: T1={t1_img.shape}, T1c={t1ce_img.shape}, T2={t2_img.shape}, FLAIR={flair_img.shape}, Mask={mask.shape}")
                continue

            # Store loaded data
            sample = {
                't1': t1_img,
                't1ce': t1ce_img,
                't2': t2_img,
                'flair': flair_img,
                'mask': mask,
                'path': t1_path
            }
            loaded_scans.append(sample)
            logging.info(f"Loaded sample {idx}: {t1_path}, Shape={t1_img.shape}")

        except Exception as e:
            logging.error(f"Error loading {patient_id}: {str(e)}")
            continue

    if not loaded_scans:
        error_msg = "No valid samples loaded. Check dataset files and paths."
        logging.error(error_msg)
        raise RuntimeError(error_msg)

    logging.info(f"Successfully loaded {len(loaded_scans)} valid samples.")
    return loaded_scans

if __name__ == "__main__":
    try:
        scans = load_mri_scans()
        print(f"Loaded {len(scans)} samples successfully.")
        for i, sample in enumerate(scans[:5]):  # Print first 5 samples for verification
            print(f"Sample {i}: Path={sample['path']}, T1 Shape={sample['t1'].shape}, Mask Classes={np.unique(sample['mask'])}")
    except Exception as e:
        print(f"Error: {str(e)}")
        logging.error(f"Main execution error: {str(e)}")
