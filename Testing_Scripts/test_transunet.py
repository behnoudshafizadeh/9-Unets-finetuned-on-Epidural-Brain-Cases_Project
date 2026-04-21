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
from tensorflow.keras.models import load_model

from keras_unet_collection.transformer_layers import patch_extract, patch_embedding, SwinTransformerBlock, patch_merging, patch_expanding
from keras_unet_collection.layer_utils import *
from keras_unet_collection.activations import GELU


# Dice Metric
def dice_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, tf.float32))
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)
def gelu(x):
    return 0.5 * x * (1 + tf.math.erf(x / tf.sqrt(2.0)))
# Specificity Metric
def specificity_score(y_true, y_pred):
    y_true = np.squeeze(y_true)
    y_pred = np.squeeze(y_pred)
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tn / (tn + fp + 1e-6)

# Define Dice Loss function
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, tf.float32))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, tf.float32))
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

# Define IoU metric function
def iou_score(y_true, y_pred, smooth=1e-6):
    intersection = np.sum(np.abs(y_true * y_pred))
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou

# Define Precision
def custom_precision_score(y_true, y_pred):
    true_positives = np.sum(y_true * y_pred)
    predicted_positives = np.sum(y_pred)
    precision = true_positives / (predicted_positives + 1e-6)
    return precision

# Define Recall
def recall_score(y_true, y_pred):
    true_positives = np.sum(y_true * y_pred)
    actual_positives = np.sum(y_true)
    recall = true_positives / (actual_positives + 1e-6)
    return recall

# Hausdorff Distance
def hausdorff_distance(y_true, y_pred):
    y_true = np.squeeze(y_true)
    y_pred = np.squeeze(y_pred)
    true_points = np.column_stack(np.where(y_true == 1))
    pred_points = np.column_stack(np.where(y_pred == 1))
    if len(true_points) == 0 or len(pred_points) == 0:
        return np.inf
    hd = max(directed_hausdorff(true_points, pred_points)[0], directed_hausdorff(pred_points, true_points)[0])
    return hd

# Mean Surface Distance (MSD)
def mean_surface_distance(y_true, y_pred):
    y_true = np.squeeze(y_true)
    y_pred = np.squeeze(y_pred)
    contours_true = measure.find_contours(y_true, 0.5)
    contours_pred = measure.find_contours(y_pred, 0.5)
    if len(contours_true) == 0 or len(contours_pred) == 0:
        return np.inf
    surface_distances = []
    for c1 in contours_true:
        for c2 in contours_pred:
            tree = cKDTree(c2)
            distances, _ = tree.query(c1)
            surface_distances.append(np.mean(distances))
    return np.mean(surface_distances) if surface_distances else np.inf



# Load the trained model for transunet_2d_50epochs
model_path = 'transunet_100epochs.hdf5'


# Include all custom loss and metrics functions, including custom layers
transunet_model = load_model(
    model_path, 
    custom_objects={
        'dice_loss': dice_loss,
        'dice_metric': dice_metric,
        'GELU': GELU,
        'patch_extract': patch_extract,   # Add custom layers here
        'patch_embedding': patch_embedding,
#        'SwinTransformerBlock': SwinTransformerBlock,
#        'patch_merging': patch_merging,
#        'patch_expanding': patch_expanding,
    }
)

# Parameters
SIZE_X = 256
SIZE_Y = 256

# Load the test images and masks
image_paths = sorted(glob.glob("images/val_images/*.png"))
mask_paths = sorted(glob.glob("masks/val_masks/*.png"))

test_images = []
test_masks = []

# Read images and masks
for img_path, mask_path in zip(image_paths, mask_paths):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (SIZE_Y, SIZE_X))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    test_images.append(img)

    mask = cv2.imread(mask_path, 0)
    mask = cv2.resize(mask, (SIZE_Y, SIZE_X))
    mask = mask / 255.0
    test_masks.append(mask)

test_images = np.array(test_images)
test_masks = np.array(test_masks)
test_masks = np.expand_dims(test_masks, axis=-1)

# Make predictions
predictions = transunet_model.predict(test_images)
predicted_masks = (predictions > 0.5).astype(np.uint8)

# Create a directory to save the combined images (input, ground truth, and prediction)
combined_images_dir = 'combined_results_transunet_100epochs'
os.makedirs(combined_images_dir, exist_ok=True)

# Create a directory to save the predicted masks in one folder
predicted_masks_dir = 'predicted_masks_transunet_100epochs'
os.makedirs(predicted_masks_dir, exist_ok=True)

# Initialize metrics
iou_scores = []
precisions = []
recalls = []
dice_scores = []
specificities = []
hausdorff_distances = []
mean_surface_distances = []
prediction_times = []

# Evaluate metrics and save combined images
for i in range(len(test_images)):
    gt_mask = np.squeeze(test_masks[i])
    
    # Start timing the prediction
    start_time = time.time()
    pred_mask = np.squeeze(predicted_masks[i])
    end_time = time.time()
    
    prediction_time = (end_time - start_time) * 1000  # In milliseconds

    iou = iou_score(gt_mask, pred_mask)
    precision = custom_precision_score(gt_mask, pred_mask)
    recall = recall_score(gt_mask, pred_mask)
    dice = dice_metric(gt_mask, pred_mask)
    specificity = specificity_score(gt_mask, pred_mask)
    hausdorff = hausdorff_distance(gt_mask, pred_mask)
    msd = mean_surface_distance(gt_mask, pred_mask)

    # Only append valid results
    if np.isfinite(hausdorff) and np.isfinite(msd):
        iou_scores.append(iou)
        precisions.append(precision)
        recalls.append(recall)
        dice_scores.append(dice)
        specificities.append(specificity)
        hausdorff_distances.append(hausdorff)
        mean_surface_distances.append(msd)
        prediction_times.append(prediction_time)  # Add prediction time only for valid entries

        # Convert ground truth and predicted masks to uint8 format and then to BGR color
        gt_mask_colored = cv2.cvtColor((gt_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        pred_mask_colored = cv2.cvtColor((pred_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # Combine input image, ground truth mask, and predicted mask horizontally
        combined_image = np.hstack((test_images[i], gt_mask_colored, pred_mask_colored))

        # Save the combined image
        combined_image_path = os.path.join(combined_images_dir, f"combined_result_{i}.png")
        cv2.imwrite(combined_image_path, combined_image)  # Save the combined image

        # Save the predicted mask
        predicted_mask_path = os.path.join(predicted_masks_dir, f"predicted_mask_{i}.png")
        cv2.imwrite(predicted_mask_path, pred_mask * 255)  # Save mask as a grayscale image
    else:
        print(f"Skipping test image {i} due to invalid Hausdorff or MSD values.")

# Ensure all lists are of the same length
lengths = [len(iou_scores), len(precisions), len(recalls), len(dice_scores),
           len(specificities), len(hausdorff_distances), len(mean_surface_distances), len(prediction_times)]

# Check if all lists have the same length
if len(set(lengths)) == 1:
    # Calculate average metrics
    mean_iou = np.mean(iou_scores)
    mean_precision = np.mean(precisions)
    mean_recall = np.mean(recalls)
    mean_dice = np.mean(dice_scores)
    mean_specificity = np.mean(specificities)
    mean_hausdorff = np.mean(hausdorff_distances)
    mean_msd = np.mean(mean_surface_distances)
    mean_prediction_time = np.mean(prediction_times)

    # Save individual and average metrics into a CSV file
    results = pd.DataFrame({
        'IoU': iou_scores,
        'Precision': precisions,
        'Recall': recalls,
        'Dice': dice_scores,
        'Specificity': specificities,
        'Hausdorff Distance': hausdorff_distances,
        'MSD': mean_surface_distances,
        'Prediction Time (ms)': prediction_times
    })

    # Add a row for averages
    average_row = pd.DataFrame({
        'IoU': [mean_iou],
        'Precision': [mean_precision],
        'Recall': [mean_recall],
        'Dice': [mean_dice],
        'Specificity': [mean_specificity],
        'Hausdorff Distance': [mean_hausdorff],
        'MSD': [mean_msd],
        'Prediction Time (ms)': [mean_prediction_time]
    }, index=["Mean"])

    results = pd.concat([results, average_row])
    results.to_csv('transunet-segmentation_metrics_results_100epochs.csv', index=True)
    
    # Print results
    print(f"Mean IoU: {mean_iou}")
    print(f"Mean Precision: {mean_precision}")
    print(f"Mean Recall: {mean_recall}")
    print(f"Mean Dice: {mean_dice}")
    print(f"Mean Specificity: {mean_specificity}")
    print(f"Mean Hausdorff Distance: {mean_hausdorff}")
    print(f"Mean MSD: {mean_msd}")
    print(f"Mean Prediction Time: {mean_prediction_time} milliseconds")
else:
    print("Error: Mismatch in array lengths for metrics.")

