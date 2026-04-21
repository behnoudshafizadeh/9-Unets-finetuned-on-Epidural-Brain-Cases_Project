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

#Model 12: : Swinunet_2d

#help(models.swin_unet_2d)
	
model_swin_unet= models.swin_unet_2d((256,256,3), filter_num_begin=64, n_labels=1, depth=4, stack_num_down=2, stack_num_up=2, 
                            patch_size=(2, 2), num_heads=[4, 8, 8, 8], window_size=[4, 2, 2, 2], num_mlp=512, 
                            output_activation='Sigmoid', shift_window=True, name='swin_unet')
                            
                            
                            
model_swin_unet.compile(loss=dice_loss, optimizer=Adam(lr=1e-3), metrics=[dice_metric])



#print(model_swin_unet.summary())       

start2 = datetime.now() 
               
                            
model_swin_unet_history = model_swin_unet.fit(X_train, y_train, 
                    verbose=1,
                    batch_size = batch_size,
                    validation_data=(X_test, y_test ), 
                    shuffle=False,
                    epochs=100)        
                    
                    
stop2 = datetime.now()

#Execution time of the model 
execution_time_swin_unet= stop2-start2

print("Swinunet_2d execution time is: ", execution_time_swin_unet)

model_swin_unet.save('swin_unet_100epochs.hdf5')
# Convert training history to DataFrame and save
model_swin_unet_history_df = pd.DataFrame(model_swin_unet_history.history)
model_swin_unet_history_df.to_csv('model_swin_unet_history_100epochs.csv', mode='w')

