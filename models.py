"""
Model Definitions: Sparse and Dense encoders for anomaly detection.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from typing import Dict, List
from config import FEATURE_ORDER


class SparseFeatureEncoder:
    """
    Sparse feature encoder that extracts interpretable features from windows.
    Selects top-k most important features for anomaly detection.
    """
    
    def __init__(self, top_k=15, sensor_names=None):
        """
        Initialize sparse encoder.
        
        Args:
            top_k: Number of top features to select
            sensor_names: Names of sensors (defaults to FEATURE_ORDER)
        """
        self.top_k = top_k
        self.sensor_names = sensor_names or FEATURE_ORDER
        self.feature_names = []
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.selected_features = None
        self.selected_indices = None
        self.fitted = False
    
    def _extract_all_features(self, window):
        """Extract all statistical features from a window."""
        features = {}
        n_sensors = window.shape[1]
        
        for sensor_idx in range(n_sensors):
            sensor_data = window[:, sensor_idx]
            sensor_name = self.sensor_names[sensor_idx]
            
            features[f"{sensor_name}_mean"] = np.mean(sensor_data)
            features[f"{sensor_name}_std"] = np.std(sensor_data)
            features[f"{sensor_name}_min"] = np.min(sensor_data)
            features[f"{sensor_name}_max"] = np.max(sensor_data)
            features[f"{sensor_name}_range"] = np.ptp(sensor_data)
            features[f"{sensor_name}_median"] = np.median(sensor_data)
            
            if len(sensor_data) > 1:
                features[f"{sensor_name}_trend"] = (sensor_data[-1] - sensor_data[0]) / len(sensor_data)
            
            features[f"{sensor_name}_iqr"] = np.percentile(sensor_data, 75) - np.percentile(sensor_data, 25)
        
        return features
    
    def fit(self, windows, labels=None):
        """
        Fit the encoder on training windows.
        
        Args:
            windows: numpy array of shape (n_windows, window_size, n_features)
            labels: optional labels for supervised feature selection
        """
        all_features = []
        for window in windows:
            feats = self._extract_all_features(window)
            all_features.append(list(feats.values()))
        
        all_features = np.array(all_features)
        self.feature_names = list(self._extract_all_features(windows[0]).keys())
        
        self.scaler.fit(all_features)
        
        if labels is not None:
            # Supervised feature selection: use between-class variance
            normal_feats = all_features[labels == 0]
            anomaly_feats = all_features[labels == 1]
            normal_mean = np.mean(normal_feats, axis=0)
            anomaly_mean = np.mean(anomaly_feats, axis=0)
            total_var = np.var(all_features, axis=0)
            between_class_var = (normal_mean - anomaly_mean) ** 2
            self.feature_importance = between_class_var / (total_var + 1e-8)
        else:
            # Unsupervised: use variance
            self.feature_importance = np.var(all_features, axis=0)
        
        top_indices = np.argsort(self.feature_importance)[-self.top_k:]
        self.selected_features = [self.feature_names[i] for i in top_indices]
        self.selected_indices = top_indices
        self.fitted = True
        return self
    
    def encode(self, window) -> Dict[str, float]:
        """
        Encode a window into sparse feature representation.
        
        Args:
            window: numpy array of shape (window_size, n_features)
        
        Returns:
            Dictionary mapping feature names to normalized values
        """
        if not self.fitted:
            raise ValueError("Encoder must be fitted first")
        
        all_feats = self._extract_all_features(window)
        all_values = np.array([all_feats[name] for name in self.feature_names])
        normalized = self.scaler.transform(all_values.reshape(1, -1))[0]
        selected_values = normalized[self.selected_indices]
        selected_values = np.maximum(0, selected_values)  # ReLU
        norm = np.linalg.norm(selected_values) + 1e-8
        selected_values = selected_values / norm  # L2 normalization
        
        return {feat: float(val) for feat, val in zip(self.selected_features, selected_values)}


class WindowAutoencoder(nn.Module):
    """
    Dense autoencoder that learns to reconstruct normal patterns.
    High reconstruction error = anomaly.
    
    This is the MAIN MODEL used for predictions.
    """
    
    def __init__(self, input_dim, latent_dim=32):
        """
        Initialize autoencoder.
        
        Args:
            input_dim: Input dimension (window_size * n_features)
            latent_dim: Latent space dimension
        """
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, latent_dim)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )
    
    def forward(self, x):
        """
        Forward pass through autoencoder.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        
        Returns:
            Tuple of (reconstructed, latent) tensors
        """
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

