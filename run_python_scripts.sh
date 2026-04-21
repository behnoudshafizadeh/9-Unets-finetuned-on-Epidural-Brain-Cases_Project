#!/bin/bash

# This script runs the Python scripts in a specific order

# Define the path to the directory containing the Python scripts
SCRIPT_DIR="/home/bshafizadeh/nas/behnoud/Unet-Sreeni/3d reconstruction unet-server"

# List the Python files in the specific order you want to run them
python_files=(
    "train_UNet.py"
    "test_UNet.py"
    "train_AttentionUNet.py"
    "test_AttentionUNet.py"
    "train_r2unet.py"
    "test_r2unet.py"
    "train_resunet.py"
    "test_resunet.py"
    "train_swinunet.py"
    "test_swinunet.py"
    "train_transunet.py"
    "test_transunet.py"
    "train_u2net.py"
    "test_u2net.py"
    "train_unet_3plus.py"
    "test_unet_3plus.py"
    "train_UNetplus.py"
    "test_UNetplus.py"
    "train_VNet.py"
    "test_VNet.py"
    # Add more scripts here in the order you want them to be executed
)

# Loop over each file and run it
for script in "${python_files[@]}"
do
    echo "Running $SCRIPT_DIR/$script..."
    python "$SCRIPT_DIR/$script"  # Change 'python3' to 'python' if using Python 2.x
    echo "$script completed."
done

echo "All scripts have been executed in the specified order."
