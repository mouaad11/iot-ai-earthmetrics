"""
Window Generator: Creates sliding windows from time-series data.
"""

import numpy as np
from config import WINDOW_SIZE, STRIDE


class WindowGenerator:
    """Generates sliding windows from time-series data."""
    
    def __init__(self, window_size=WINDOW_SIZE, stride=STRIDE):
        """
        Initialize window generator.
        
        Args:
            window_size: Size of each window
            stride: Step size between windows (overlap = window_size - stride)
        """
        self.window_size = window_size
        self.stride = stride
    
    def create_windows(self, data, labels):
        """
        Create sliding windows from time-series data.
        
        Args:
            data: numpy array of shape (n_samples, n_features)
            labels: numpy array of shape (n_samples,) with point-wise labels
        
        Returns:
            Tuple of (windows, window_labels) where:
            - windows: numpy array of shape (n_windows, window_size, n_features)
            - window_labels: numpy array of shape (n_windows,) with 0=normal, 1=anomaly
        """
        windows = []
        window_labels = []
        
        for i in range(0, len(data) - self.window_size, self.stride):
            window = data[i:i+self.window_size]
            # Label window as anomaly if >20% of points are anomalous
            anomaly_ratio = np.mean(labels[i:i+self.window_size])
            label = 1 if anomaly_ratio > 0.2 else 0
            
            windows.append(window)
            window_labels.append(label)
        
        return np.array(windows), np.array(window_labels)

