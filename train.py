"""
Training Script: Trains sparse and dense encoders on IoT data.
"""

import json
import pickle
import torch
import torch.optim as optim
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from torch.serialization import add_safe_globals

from config import (
    FEATURE_ORDER, WINDOW_SIZE, STRIDE, SPARSE_TOP_K,
    N_SAMPLES, ANOMALY_RATE, LATENT_DIM, BATCH_SIZE,
    LEARNING_RATE, WEIGHT_DECAY, N_EPOCHS,
    SPARSE_ENCODER_PATH, DENSE_ENCODER_PATH, METADATA_PATH
)
from data_generator import generate_iot_training_data
from windowing import WindowGenerator
from models import SparseFeatureEncoder, WindowAutoencoder


def train_models():
    """Main training function."""
    print("="*80)
    print("SPLADE-IoT: Training Anomaly Detection Models")
    print("="*80)
    print("\n📋 Configuration:")
    print(f"   Expected fields: {FEATURE_ORDER}")
    print(f"   Window size: {WINDOW_SIZE} timesteps")
    print(f"   Number of features: {len(FEATURE_ORDER)}\n")
    
    # Step 1: Generate training data
    print("[1/5] Generating training data...")
    sensor_data, labels = generate_iot_training_data(
        n_samples=N_SAMPLES,
        n_sensors=len(FEATURE_ORDER),
        anomaly_rate=ANOMALY_RATE
    )
    
    # Step 2: Create windows
    print("[2/5] Creating sliding windows...")
    windower = WindowGenerator(window_size=WINDOW_SIZE, stride=STRIDE)
    windows, window_labels = windower.create_windows(sensor_data, labels)
    print(f"   ✓ Created {len(windows)} windows of shape {windows[0].shape}\n")
    
    # Step 3: Train sparse encoder
    print("[3/5] Training Sparse Encoder...")
    sparse_encoder = SparseFeatureEncoder(top_k=SPARSE_TOP_K, sensor_names=FEATURE_ORDER)
    sparse_encoder.fit(windows, window_labels)
    print(f"   ✓ Selected {len(sparse_encoder.selected_features)} most important features\n")
    
    # Step 4: Train dense autoencoder
    print("[4/5] Training Dense Autoencoder (Main Model)...")
    
    # Prepare data for dense model
    window_flat = windows.reshape(len(windows), -1)
    scaler_dense = StandardScaler()
    window_flat_scaled = scaler_dense.fit_transform(window_flat)
    
    # Train on normal windows only
    normal_indices = np.where(window_labels == 0)[0]
    X_train_dense = window_flat_scaled[normal_indices]
    
    X_train_tensor = torch.FloatTensor(X_train_dense)
    dataset = torch.utils.data.TensorDataset(X_train_tensor)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    input_dim = window_flat.shape[1]
    autoencoder = WindowAutoencoder(input_dim=input_dim, latent_dim=LATENT_DIM)
    optimizer = optim.Adam(autoencoder.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = torch.nn.MSELoss()
    
    autoencoder.train()
    for epoch in range(N_EPOCHS):
        epoch_loss = 0
        for batch, in train_loader:
            optimizer.zero_grad()
            reconstructed, _ = autoencoder(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = epoch_loss / len(train_loader)
            print(f"   Epoch {epoch+1}/{N_EPOCHS} | Loss: {avg_loss:.6f}")
    
    autoencoder.eval()
    print("   ✓ Model training complete\n")
    
    # Step 5: Save models
    print("[5/5] Saving trained models...")
    
    with open(SPARSE_ENCODER_PATH, 'wb') as f:
        pickle.dump(sparse_encoder, f)
    
    torch.save({
        'model_state_dict': autoencoder.state_dict(),
        'scaler': scaler_dense,
        'input_dim': input_dim,
        'latent_dim': LATENT_DIM,
        'window_shape': windows[0].shape
    }, DENSE_ENCODER_PATH)
    
    metadata = {
        'feature_order': FEATURE_ORDER,
        'window_size': WINDOW_SIZE,
        'n_sensors': len(FEATURE_ORDER),
        'timestamp': datetime.now().isoformat()
    }
    
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("   ✓ Models saved to disk")
    print(f"   ✓ Sparse encoder: {SPARSE_ENCODER_PATH}")
    print(f"   ✓ Dense encoder: {DENSE_ENCODER_PATH}")
    print(f"   ✓ Metadata: {METADATA_PATH}\n")
    
    print("="*80)
    print("✅ Training complete! Models are ready for inference.")
    print("="*80)
    
    return sparse_encoder, autoencoder, scaler_dense


if __name__ == "__main__":
    train_models()

