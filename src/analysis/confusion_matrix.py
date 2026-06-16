import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import os

def plot_confusion_matrix(y_true, y_pred, class_names, save_path="outputs/figures/cm.png"):
    """
    Plots and saves confusion matrix.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation='vertical')
    
    plt.title("confusion matrix", fontsize=12, fontweight='normal')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
