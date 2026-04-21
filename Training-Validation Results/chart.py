import pandas as pd
import matplotlib.pyplot as plt

# Loading all the data files into a dictionary for easy access
file_paths = {
    "attention_unet": "attention_unet_history_100epochs.csv",
    "resunet": "resunet_history_100epochs.csv",
    "transunet": "transunet_history_100epochs.csv",
    "unet_3plus": "unet_3plus_history_100epochs_correct.csv",
    "r2_unet": "r2_unet_history_df_100epochs.csv",
    "u2net": "u2net_history_100epochs_correct.csv",
    "unet": "unet_history_100epochs.csv",
    "unet_plus": "unet_plus_history_100epochs.csv",
    "vent": "vent_history_100epochs.csv"
}

# Load all CSV files
data = {model: pd.read_csv(path) for model, path in file_paths.items()}

# Define a function to plot the required metrics
def plot_metric(metric, title, ylabel, output_filename):
    plt.figure(figsize=(8, 6))
    for model_name, df in data.items():
        if metric in df.columns:
            plt.plot(df['Unnamed: 0'], df[metric], label=model_name)
    
    plt.title(title, fontsize=16)
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.legend(title="Models", loc='upper right')
    plt.grid(True)
    
    # Save plot as a PNG file
    plt.savefig(output_filename, format='png', dpi=300)
    plt.close()

# Plotting Loss
plot_metric('loss', 'Training Loss during 100 Epochs', 'Loss', 'loss_chart.png')

# Plotting Validation Loss
plot_metric('val_loss', 'Validation Loss during 100 Epochs', 'Validation Loss', 'val_loss_chart.png')

# Plotting Dice Metric
plot_metric('dice_metric', 'Dice Metric during 100 Epochs', 'Dice Metric', 'dice_metric_chart.png')

# Plotting Validation Dice Metric
plot_metric('val_dice_metric', 'Validation Dice Metric during 100 Epochs', 'Validation Dice Metric', 'val_dice_metric_chart.png')

print("Charts generated and saved successfully.")

