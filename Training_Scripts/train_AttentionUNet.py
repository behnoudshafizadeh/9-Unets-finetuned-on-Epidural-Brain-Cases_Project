import os
import numpy as np
from tensorflow.keras.optimizers import Adam
from datetime import datetime 
import cv2
from PIL import Image
from keras_unet_collection import models
import glob
from sklearn.model_selection import train_test_split
import random
import tensorflow as tf
import pandas as pd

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

# Resizing images is optional, CNNs are ok with large images
SIZE_X = 256
SIZE_Y = 256

# Capture training image info as a list
train_images = []
train_masks = []

# Sort files to ensure matching between images and masks
image_files = sorted(glob.glob("images/train_images/*.png"))
mask_files = sorted(glob.glob("masks/train_masks/*.png"))

# Read images and masks from directory and preprocess them
for img_path, mask_path in zip(image_files, mask_files):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (SIZE_Y, SIZE_X))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    train_images.append(img)

    mask = cv2.imread(mask_path, 0)
    mask = cv2.resize(mask, (SIZE_Y, SIZE_X))
    mask = mask / 255.0
    train_masks.append(mask)

train_images = np.array(train_images)
train_masks = np.array(train_masks)
train_masks = np.expand_dims(train_masks, axis=-1)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(train_images, train_masks, test_size=0.10, random_state=0)

IMG_HEIGHT = X_train.shape[1]
IMG_WIDTH  = X_train.shape[2]
IMG_CHANNELS = X_train.shape[3]
input_shape = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
batch_size = 8

# Attention U-Net model with VGG16 backbone
model_att_unet = models.att_unet_2d((256, 256, 3), filter_num=[64, 128, 256, 512, 1024], 
                           n_labels=1, 
                           stack_num_down=2, stack_num_up=2, 
                           activation='ReLU', 
                           atten_activation='ReLU', attention='add', 
                           output_activation='Sigmoid', 
                           batch_norm=True, pool=False, unpool=False, 
                           backbone='VGG16', weights='imagenet', 
                           freeze_backbone=True, freeze_batch_norm=True, 
                           name='attunet')

# Compile model with Dice Loss and Dice Metric
model_att_unet.compile(loss=dice_loss, optimizer=Adam(learning_rate=1e-3), metrics=[dice_metric])

#print(model_att_unet.summary())

start3 = datetime.now() 

att_unet_history = model_att_unet.fit(X_train, y_train, 
                    verbose=1,
                    batch_size = batch_size,
                    validation_data=(X_test, y_test ), 
                    shuffle=False,
                    epochs=100)

stop3 = datetime.now()
#Execution time of the model 
execution_time_att_Unet = stop3-start3
print("Attention UNet execution time is: ", execution_time_att_Unet)

model_att_unet.save('att_UNet_100epochs.hdf5')

# Convert training history to DataFrame and save
attention_unet_history_df = pd.DataFrame(att_unet_history.history)
attention_unet_history_df.to_csv('attention_unet_history_100epochs.csv', mode='w')

