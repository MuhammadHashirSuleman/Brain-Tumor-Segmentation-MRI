# Configuration settings
import os
import torch


# Update these paths to match your new structure
DATASET_PATH = 'G:/Ezitech Internship/task/data/BraTS2023/BraTS2020_TrainingData'
PREPROCESSED_PATH = 'G:/Ezitech Internship/task/data/BraTS2023_Preprocessed_2D'
MODEL_SAVE_PATH = 'models/best_2d_model.pth'

# Rest of your config remains the same
NUM_CLASSES = 4
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 25
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_PRETRAINED = True
SLICES_PER_SCAN = 32