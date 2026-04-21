import os
import numpy as np
import cv2
from keras.models import load_model
from keras_unet_collection import models
import glob
from scipy.spatial.distance import directed_hausdorff
from skimage import measure
from scipy.spatial import cKDTree
import tensorflow as tf
import pandas as pd
import time

# Define Dice Loss function
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, tf.float32))
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)
    
# Dice Metric
def dice_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, tf.float32))
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)
        
# Load the trained model for UNet
model_path = 'UNet_100epochs.hdf5'

# Include all custom loss and metrics functions
unet_model = load_model(
    model_path, 
    custom_objects={
        "dice_loss": dice_loss,
        "dice_metric": dice_metric
    }
)
# Parameters
SIZE_X = 256
SIZE_Y = 256

# Load the images for prediction
image_paths = sorted(glob.glob("shayan2/*.png"))
test_images = []

# Read and process images
for img_path in image_paths:
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (SIZE_Y, SIZE_X))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    test_images.append(img)

test_images = np.array(test_images)

# Make predictions
predictions = unet_model.predict(test_images)
predicted_masks = (predictions > 0.5).astype(np.uint8)

# Create a directory to save the predicted masks
predicted_masks_dir = 'predicted_masks_unet_shayan2'
os.makedirs(predicted_masks_dir, exist_ok=True)

# Save the predicted masks
for i, pred_mask in enumerate(predicted_masks):
    # Convert predicted mask to uint8 format and save as a grayscale image
    predicted_mask_path = os.path.join(predicted_masks_dir, f"predicted_mask_{i}.png")
    cv2.imwrite(predicted_mask_path, pred_mask * 255)

print(f"Predicted masks saved to '{predicted_masks_dir}' directory.")

