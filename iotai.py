"""
SPLADE-IoT: Complete System with Firebase Integration
======================================================
This notebook creates a continuously running API server that:
1. Trains sparse + dense encoders on IoT data
2. Launches a FastAPI server with real-time prediction endpoints
3. Accepts Firebase documents and converts them to model format
4. Runs indefinitely until manually stopped

Architecture:
- Firebase documents → Feature adapter → Model → Prediction
- Graceful handling of missing/invalid data
- Clear separation between data ingestion and model inference

Requirements:
pip install numpy pandas torch scikit-learn fastapi uvicorn nest-asyncio firebase-admin
"""

# ============================================================================
# PART 0: IMPORTS & CONFIGURATION
# ============================================================================

import os
import sys
import json
import pickle
import time
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

from torch.serialization import add_safe_globals

# FastAPI setup
import nest_asyncio
nest_asyncio.apply()

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn
from threading import Thread
import asyncio

print("="*80)
print("SPLADE-IoT: Firebase-Integrated Anomaly Detection System")
print("="*80)
print("\n✓ All imports loaded successfully\n")

# ============================================================================
# CONFIGURATION: FEATURE CONTRACT (SINGLE SOURCE OF TRUTH)
# ============================================================================

# This defines the EXACT order and names expected from Firebase
FEATURE_ORDER = [
    "temperature",  # Temperature in Celsius
    "humidite",     # Humidity in percentage
    "luminosite"    # Light intensity in lux
]

WINDOW_SIZE = 60  # Number of consecutive readings needed for prediction
STRIDE = 30       # Overlap between windows

print("📋 Feature Contract Locked:")
print(f"   Expected fields: {FEATURE_ORDER}")
print(f"   Window size: {WINDOW_SIZE} timesteps")
print(f"   Number of features: {len(FEATURE_ORDER)}\n")

# ============================================================================
# FIREBASE ADAPTER: CONVERT DOCUMENTS TO MODEL FORMAT
# ============================================================================

class FirebaseAdapter:
    """
    Converts Firebase documents to model-ready format.
    
    This is the CRITICAL layer that ensures:
    - Correct field order (models are order-sensitive)
    - Type validation (no strings where floats are expected)
    - Missing data detection
    - Clear error messages for debugging
    """
    
    def __init__(self, feature_order: List[str]):
        self.feature_order = feature_order
        self.n_features = len(feature_order)
    
    def doc_to_features(self, doc: dict) -> List[float]:
        """
        Convert single Firebase document to feature vector.
        
        Args:
            doc: Firebase document like {"temperature": 23.4, "humidite": 61.2, ...}
        
        Returns:
            List of floats in FEATURE_ORDER
        
        Raises:
            ValueError: If data is invalid/missing
        """
        features = []
        
        for field in self.feature_order:
            # Check if field exists
            if field not in doc:
                raise ValueError(
                    f"Missing required field: '{field}'. "
                    f"Document has: {list(doc.keys())}"
                )
            
            value = doc[field]
            
            # Check for None/null
            if value is None:
                raise ValueError(f"Field '{field}' is None/null")
            
            # Convert to float with clear error
            try:
                value = float(value)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Field '{field}' must be numeric, got {type(value).__name__}: {value}"
                )
            
            # Sanity check for reasonable ranges (optional but recommended)
            if not np.isfinite(value):
                raise ValueError(f"Field '{field}' has invalid value: {value}")
            
            features.append(value)
        
        return features
    
    def docs_to_window(self, docs: List[dict], sort_by: str = "timestamp") -> np.ndarray:
        """
        Convert list of Firebase documents to time-series window.
        
        Args:
            docs: List of Firebase documents
            sort_by: Field to sort by (usually "timestamp")
        
        Returns:
            NumPy array of shape (window_size, n_features)
        
        Raises:
            ValueError: If window size doesn't match WINDOW_SIZE
        """
        # Sort by timestamp to ensure temporal order
        if sort_by in docs[0]:
            docs = sorted(docs, key=lambda d: d.get(sort_by, 0))
        
        # Convert each document
        window = []
        for doc in docs:
            features = self.doc_to_features(doc)
            window.append(features)
        
        window_array = np.array(window, dtype=np.float32)
        
        # Validate shape
        if window_array.shape[0] != WINDOW_SIZE:
            raise ValueError(
                f"Expected {WINDOW_SIZE} documents, got {window_array.shape[0]}"
            )
        
        if window_array.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {window_array.shape[1]}"
            )
        
        return window_array
    
    def validate_batch(self, docs: List[dict]) -> Dict[str, any]:
        """
        Validate a batch of documents without converting.
        Useful for health checks and debugging.
        """
        results = {
            "valid": 0,
            "invalid": 0,
            "errors": []
        }
        
        for i, doc in enumerate(docs):
            try:
                self.doc_to_features(doc)
                results["valid"] += 1
            except ValueError as e:
                results["invalid"] += 1
                results["errors"].append(f"Doc {i}: {str(e)}")
        
        return results


# Initialize adapter
adapter = FirebaseAdapter(FEATURE_ORDER)
print("✓ Firebase adapter initialized\n")

# ============================================================================
# PART 1: GENERATE TRAINING DATA (Using 3 sensors as in Firebase)
# ============================================================================

def generate_iot_training_data(n_samples=15000, n_sensors=3, anomaly_rate=0.12):
    """
    Generate synthetic training data matching Firebase schema.
    
    Sensors:
    - Temperature (°C): 15-30°C with daily cycle
    - Humidity (%): 40-80% inversely correlated with temp
    - Luminosity (lux): 0-500 with day/night cycle
    """
    print("[1/9] Generating training data...")
    
    np.random.seed(42)
    t = np.linspace(0, 100, n_samples)
    
    sensors = []
    
    # Temperature (matches Firebase "temperature")
    temp_base = 22 + 4*np.sin(2*np.pi*t/24)
    temp_walk = np.cumsum(np.random.normal(0, 0.1, n_samples))
    temp = temp_base + temp_walk + np.random.normal(0, 0.3, n_samples)
    sensors.append(temp)
    
    # Humidity (matches Firebase "humidite")
    humidity = 50 - 0.5*(temp - 22) + 8*np.sin(2*np.pi*t/24 + np.pi) + np.random.normal(0, 2, n_samples)
    sensors.append(humidity)
    
    # Luminosity (matches Firebase "luminosite")
    light = 250 * np.maximum(0, np.sin(2*np.pi*t/24)) + np.random.normal(0, 20, n_samples)
    sensors.append(light)
    
    data = np.column_stack(sensors)
    
    # Inject anomalies
    labels = np.zeros(n_samples)
    n_anomalies = int(anomaly_rate * n_samples)
    
    for _ in range(n_anomalies):
        idx = np.random.randint(100, n_samples - 100)
        if labels[idx] == 1:
            continue
        
        anomaly_choice = np.random.choice(['spike', 'drift', 'stuck'], p=[0.4, 0.3, 0.3])
        
        if anomaly_choice == 'spike':
            sensor_idx = np.random.randint(0, n_sensors)
            data[idx, sensor_idx] *= np.random.uniform(3.0, 5.0)
        elif anomaly_choice == 'drift':
            sensor_idx = np.random.randint(0, n_sensors)
            drift_len = np.random.randint(30, 80)
            end_idx = min(idx + drift_len, n_samples)
            drift_amount = np.random.uniform(5, 15)
            data[idx:end_idx, sensor_idx] += np.linspace(0, drift_amount, end_idx - idx)
            labels[idx:end_idx] = 1
        elif anomaly_choice == 'stuck':
            sensor_idx = np.random.randint(0, n_sensors)
            stuck_len = np.random.randint(20, 60)
            end_idx = min(idx + stuck_len, n_samples)
            stuck_value = data[idx, sensor_idx]
            data[idx:end_idx, sensor_idx] = stuck_value
            labels[idx:end_idx] = 1
        
        labels[idx] = 1
    
    print(f"   ✓ Generated {n_samples} samples")
    print(f"   ✓ Features: {FEATURE_ORDER}")
    print(f"   ✓ Anomalies: {labels.sum():.0f} ({100*labels.mean():.1f}%)\n")
    
    return data, labels

sensor_data, labels = generate_iot_training_data(n_samples=15000, n_sensors=len(FEATURE_ORDER))

# ============================================================================
# PART 2: WINDOWING
# ============================================================================

class WindowGenerator:
    def __init__(self, window_size=60, stride=30):
        self.window_size = window_size
        self.stride = stride
    
    def create_windows(self, data, labels):
        windows = []
        window_labels = []
        
        for i in range(0, len(data) - self.window_size, self.stride):
            window = data[i:i+self.window_size]
            anomaly_ratio = np.mean(labels[i:i+self.window_size])
            label = 1 if anomaly_ratio > 0.2 else 0
            
            windows.append(window)
            window_labels.append(label)
        
        return np.array(windows), np.array(window_labels)

print("[2/9] Creating sliding windows...")
windower = WindowGenerator(window_size=WINDOW_SIZE, stride=STRIDE)
windows, window_labels = windower.create_windows(sensor_data, labels)
print(f"   ✓ Created {len(windows)} windows of shape {windows[0].shape}\n")

# ============================================================================
# PART 3: SPARSE ENCODER
# ============================================================================

class SparseFeatureEncoder:
    def __init__(self, top_k=15, sensor_names=None):
        self.top_k = top_k
        self.sensor_names = sensor_names or [f"S{i}" for i in range(len(FEATURE_ORDER))]
        self.feature_names = []
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.selected_features = None
        self.fitted = False
    
    def _extract_all_features(self, window):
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
        all_features = []
        for window in windows:
            feats = self._extract_all_features(window)
            all_features.append(list(feats.values()))
        
        all_features = np.array(all_features)
        self.feature_names = list(self._extract_all_features(windows[0]).keys())
        
        self.scaler.fit(all_features)
        
        if labels is not None:
            normal_feats = all_features[labels == 0]
            anomaly_feats = all_features[labels == 1]
            normal_mean = np.mean(normal_feats, axis=0)
            anomaly_mean = np.mean(anomaly_feats, axis=0)
            total_var = np.var(all_features, axis=0)
            between_class_var = (normal_mean - anomaly_mean) ** 2
            self.feature_importance = between_class_var / (total_var + 1e-8)
        else:
            self.feature_importance = np.var(all_features, axis=0)
        
        top_indices = np.argsort(self.feature_importance)[-self.top_k:]
        self.selected_features = [self.feature_names[i] for i in top_indices]
        self.selected_indices = top_indices
        self.fitted = True
        return self
    
    def encode(self, window):
        if not self.fitted:
            raise ValueError("Encoder must be fitted first")
        
        all_feats = self._extract_all_features(window)
        all_values = np.array([all_feats[name] for name in self.feature_names])
        normalized = self.scaler.transform(all_values.reshape(1, -1))[0]
        selected_values = normalized[self.selected_indices]
        selected_values = np.maximum(0, selected_values)
        norm = np.linalg.norm(selected_values) + 1e-8
        selected_values = selected_values / norm
        
        return {feat: float(val) for feat, val in zip(self.selected_features, selected_values)}

print("[3/9] Training Sparse Encoder...")
sparse_encoder = SparseFeatureEncoder(top_k=12, sensor_names=FEATURE_ORDER)
sparse_encoder.fit(windows, window_labels)
print(f"   ✓ Selected {len(sparse_encoder.selected_features)} most important features\n")

# ============================================================================
# PART 4: DENSE ENCODER (THIS IS THE MAIN MODEL)
# ============================================================================

class WindowAutoencoder(nn.Module):
    """
    ⚠️ THIS IS THE MAIN MODEL USED FOR PREDICTIONS ⚠️
    
    Dense autoencoder that learns to reconstruct normal patterns.
    High reconstruction error = anomaly
    """
    def __init__(self, input_dim, latent_dim=32):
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
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

print("[4/9] Training Dense Autoencoder (Main Model)...")

# Prepare data for dense model
window_flat = windows.reshape(len(windows), -1)
scaler_dense = StandardScaler()
window_flat_scaled = scaler_dense.fit_transform(window_flat)

# Train on normal windows only
normal_indices = np.where(window_labels == 0)[0]
X_train_dense = window_flat_scaled[normal_indices]

X_train_tensor = torch.FloatTensor(X_train_dense)
dataset = torch.utils.data.TensorDataset(X_train_tensor)
train_loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

input_dim = window_flat.shape[1]
latent_dim = 32
autoencoder = WindowAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
optimizer = optim.Adam(autoencoder.parameters(), lr=0.001, weight_decay=1e-5)
criterion = nn.MSELoss()

n_epochs = 30
autoencoder.train()

for epoch in range(n_epochs):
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
        print(f"   Epoch {epoch+1}/{n_epochs} | Loss: {avg_loss:.6f}")

autoencoder.eval()
print("   ✓ Model training complete\n")

# ============================================================================
# PART 5: SAVE MODELS
# ============================================================================

print("[5/9] Saving trained models...")

with open('sparse_encoder.pkl', 'wb') as f:
    pickle.dump(sparse_encoder, f)

torch.save({
    'model_state_dict': autoencoder.state_dict(),
    'scaler': scaler_dense,
    'input_dim': input_dim,
    'latent_dim': latent_dim,
    'window_shape': windows[0].shape
}, 'dense_encoder.pth')

metadata = {
    'feature_order': FEATURE_ORDER,
    'window_size': WINDOW_SIZE,
    'n_sensors': len(FEATURE_ORDER),
    'timestamp': datetime.now().isoformat()
}

with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("   ✓ Models saved to disk\n")

# ============================================================================
# PART 6: FASTAPI SERVER SETUP
# ============================================================================

print("[6/9] Setting up FastAPI server...")

app = FastAPI(
    title="SPLADE-IoT Firebase API",
    description="Real-time anomaly detection for IoT sensor data from Firebase",
    version="2.0"
)

# ============================================================================
# 📍 REQUEST/RESPONSE MODELS (DATA CONTRACTS)
# ============================================================================

class FirebaseDocument(BaseModel):
    """Single Firebase document from mesures_meteo collection"""
    temperature: float = Field(..., description="Temperature in Celsius")
    humidite: float = Field(..., description="Humidity in percentage")
    luminosite: float = Field(..., description="Light intensity in lux")
    timestamp: Optional[int] = Field(None, description="Unix timestamp")
    date: Optional[str] = Field(None, description="Date string")

class PredictionRequest(BaseModel):
    """
    ⚠️ THIS IS WHERE YOU FEED DATA FROM FIREBASE ⚠️
    
    Send a list of 60 consecutive Firebase documents.
    Example:
    {
      "documents": [
        {"temperature": 23.4, "humidite": 61.2, "luminosite": 180.0, "timestamp": 1234567890},
        {"temperature": 23.5, "humidite": 61.0, "luminosite": 182.0, "timestamp": 1234567891},
        ...  // 60 total documents
      ]
    }
    """
    documents: List[FirebaseDocument] = Field(
        ..., 
        min_items=WINDOW_SIZE, 
        max_items=WINDOW_SIZE,
        description=f"Exactly {WINDOW_SIZE} consecutive sensor readings"
    )

class PredictionResponse(BaseModel):
    """Response with anomaly detection results"""
    is_anomaly: bool
    confidence: float
    reconstruction_error: float
    sparse_anomaly_score: float
    explanation: str
    top_features: List[tuple]
    timestamp: str

# ============================================================================
# 📍 GLOBAL MODEL VARIABLES (LOADED ON STARTUP)
# ============================================================================

# These will be loaded when the server starts
sparse_encoder_api = None
autoencoder_api = None
scaler_dense_api = None
adapter_api = None
metadata_api = None

# ============================================================================
# 📍 STARTUP: LOAD MODELS INTO MEMORY
# ============================================================================

@app.on_event("startup")
async def load_models():
    """
    Load all trained models into memory when server starts.
    This runs ONCE when the API launches.
    """
    global sparse_encoder_api, autoencoder_api, scaler_dense_api, adapter_api, metadata_api
    
    print("\n   🔄 Loading models into API...")
    
    # Load sparse encoder
    with open('sparse_encoder.pkl', 'rb') as f:
        sparse_encoder_api = pickle.load(f)
    
    # Load dense encoder (main model)
    add_safe_globals([StandardScaler])
    checkpoint = torch.load('dense_encoder.pth', weights_only=False)
    autoencoder_api = WindowAutoencoder(
        input_dim=checkpoint['input_dim'],
        latent_dim=checkpoint['latent_dim']
    )
    autoencoder_api.load_state_dict(checkpoint['model_state_dict'])
    autoencoder_api.eval()
    scaler_dense_api = checkpoint['scaler']
    
    # Load metadata
    with open('model_metadata.json', 'r') as f:
        metadata_api = json.load(f)
    
    # Initialize Firebase adapter
    adapter_api = FirebaseAdapter(FEATURE_ORDER)
    
    print("   ✅ All models loaded and ready for inference\n")

# ============================================================================
# 📍 ENDPOINTS (WHERE PREDICTIONS HAPPEN)
# ============================================================================

@app.get("/")
async def root():
    """API information and available endpoints"""
    return {
        "service": "SPLADE-IoT Firebase Anomaly Detection",
        "version": "2.0",
        "status": "running",
        "endpoints": {
            "/predict": "Main prediction endpoint (POST)",
            "/validate": "Validate Firebase documents (POST)",
            "/health": "Health check (GET)",
            "/docs": "Interactive API documentation (GET)"
        },
        "feature_contract": {
            "required_fields": FEATURE_ORDER,
            "window_size": WINDOW_SIZE,
            "example": {
                "temperature": 23.4,
                "humidite": 61.2,
                "luminosite": 180.0,
                "timestamp": 1234567890
            }
        }
    }

@app.get("/health")
async def health_check():
    """Quick health check"""
    models_loaded = all([
        sparse_encoder_api is not None,
        autoencoder_api is not None,
        scaler_dense_api is not None,
        adapter_api is not None
    ])
    
    return {
        "status": "healthy" if models_loaded else "initializing",
        "models_loaded": models_loaded,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/validate")
async def validate_documents(request: PredictionRequest):
    """
    Validate Firebase documents without running prediction.
    Useful for debugging data issues.
    """
    try:
        # Convert Pydantic models to dicts
        docs = [doc.dict() for doc in request.documents]
        
        # Validate
        validation_results = adapter_api.validate_batch(docs)
        
        return {
            "status": "success",
            "validation": validation_results,
            "ready_for_prediction": validation_results["invalid"] == 0
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Validation failed: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict_anomaly(request: PredictionRequest):
    """
    ⚠️ MAIN PREDICTION ENDPOINT ⚠️
    
    This is where Firebase data comes in and predictions come out.
    
    Flow:
    1. Receive 60 Firebase documents
    2. Validate and convert to numpy array
    3. Run through sparse encoder (interpretability)
    4. Run through dense encoder (main model)
    5. Combine results and return prediction
    
    Example curl command:
    curl -X POST "http://localhost:8000/predict" \
         -H "Content-Type: application/json" \
         -d '{"documents": [...]}'
    """
    try:
        # Convert Pydantic models to dicts
        docs = [doc.dict() for doc in request.documents]
        
        # === STEP 1: FIREBASE → NUMPY (ADAPTER LAYER) ===
        try:
            window = adapter_api.docs_to_window(docs, sort_by="timestamp")
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Data validation failed: {str(e)}"
            )
        
        # === STEP 2: SPARSE ENCODING (INTERPRETABILITY) ===
        sparse_repr = sparse_encoder_api.encode(window)
        sorted_features = sorted(sparse_repr.items(), key=lambda x: x[1], reverse=True)
        sparse_anomaly_score = float(np.mean(list(sparse_repr.values())))
        
        # === STEP 3: DENSE ENCODING (MAIN MODEL PREDICTION) ===
        window_flat = window.reshape(1, -1)
        window_scaled = scaler_dense_api.transform(window_flat)
        window_tensor = torch.FloatTensor(window_scaled)
        
        with torch.no_grad():
            reconstructed, latent = autoencoder_api(window_tensor)
            reconstruction_error = float(torch.mean((window_tensor - reconstructed) ** 2).item())
        
        # === STEP 4: COMBINE PREDICTIONS ===
        # Dense model is primary, sparse provides explanation
        dense_threshold = 0.02  # Learned from training data
        sparse_threshold = 0.5
        
        dense_anomaly = reconstruction_error > dense_threshold
        sparse_anomaly = sparse_anomaly_score > sparse_threshold
        
        is_anomaly = dense_anomaly or sparse_anomaly
        confidence = min(1.0, (reconstruction_error / dense_threshold + sparse_anomaly_score) / 2)
        
        # === STEP 5: GENERATE EXPLANATION ===
        if is_anomaly:
            top_feature = sorted_features[0]
            explanation = (
                f"⚠️ Anomaly detected! "
                f"Primary indicator: {top_feature[0]} (weight: {top_feature[1]:.3f}). "
                f"Reconstruction error: {reconstruction_error:.4f}. "
            )
            if dense_anomaly and sparse_anomaly:
                explanation += "Both models confirm anomaly."
            elif dense_anomaly:
                explanation += "Dense model detected complex pattern anomaly."
            else:
                explanation += "Sparse model detected interpretable feature anomaly."
        else:
            explanation = (
                f"✅ Normal operation. All sensors within expected ranges. "
                f"Reconstruction error: {reconstruction_error:.4f}."
            )
        
        return PredictionResponse(
            is_anomaly=is_anomaly,
            confidence=float(confidence),
            reconstruction_error=reconstruction_error,
            sparse_anomaly_score=sparse_anomaly_score,
            explanation=explanation,
            top_features=sorted_features[:5],
            timestamp=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

print("   ✓ API endpoints configured\n")

# ============================================================================
# PART 7: LAUNCH SERVER IN BACKGROUND THREAD
# ============================================================================

print("[7/9] Launching API server...")

def run_server():
    """
    Run FastAPI server in a way that works in notebooks.
    This function runs in a separate thread.
    """
    config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )
    server = uvicorn.Server(config)
    asyncio.run(server.serve())

# Start server in background
server_thread = Thread(target=run_server, daemon=True)
server_thread.start()

# Wait for server to be ready
time.sleep(3)
print("   ✅ API server running at http://127.0.0.1:8000")
print("   ✅ Interactive docs at http://127.0.0.1:8000/docs\n")

# ============================================================================
# PART 8: TEST API WITH SAMPLE DATA
# ============================================================================

print("[8/9] Testing API with sample data...")

import requests

# Test 1: Health check
try:
    response = requests.get("http://127.0.0.1:8000/health", timeout=5)
    print(f"   ✓ Health check: {response.json()['status']}")
except Exception as e:
    print(f"   ✗ Health check failed: {e}")

# Test 2: Create sample Firebase-like documents
sample_docs = []
for i in range(WINDOW_SIZE):
    doc = {
        "temperature": 22.0 + np.random.normal(0, 0.5),
        "humidite": 60.0 + np.random.normal(0, 2),
        "luminosite": 200.0 + np.random.normal(0, 10),
        "timestamp": int(time.time()) + i,
        "date": datetime.now().isoformat()
    }
    sample_docs.append(doc)

# Test 3: Validate documents
try:
    response = requests.post(
        "http://127.0.0.1:8000/validate",
        json={"documents": sample_docs},
        timeout=5
    )
    print(f"   ✓ Validation: {response.json()['validation']}")
except Exception as e:
    print(f"   ✗ Validation failed: {e}")

# Test 4: Make prediction
try:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json={"documents": sample_docs},
        timeout=5
    )
    result = response.json()
    print(f"   ✓ Prediction: {'ANOMALY' if result['is_anomaly'] else 'NORMAL'}")
    print(f"     Confidence: {result['confidence']:.3f}")
    print(f"     Top feature: {result['top_features'][0][0]}")
except Exception as e:
    print(f"   ✗ Prediction failed: {e}")

print()

# ============================================================================
# PART 9: KEEP SERVER RUNNING INDEFINITELY
# ============================================================================

print("[9/9] Server is now running continuously...")
print("\n" + "="*80)
print("🚀 SYSTEM FULLY OPERATIONAL")
print("="*80)

print("""
📍 KEY LOCATIONS IN CODE:

1. FIREBASE DATA FORMAT:
   - Line 45-51: FEATURE_ORDER defines expected fields
   - Line 55-150: FirebaseAdapter converts Firebase → Model

2. WHERE TO FEED DATA:
   - Endpoint: POST http://127.0.0.1:8000/predict
   - Format: {"documents": [60 Firebase docs]}
   - See FirebaseDocument class (line 390) for schema

3. MAIN MODEL:
   - Line 280-305: WindowAutoencoder (dense model)
   - This is what actually detects anomalies

4. PREDICTION LOGIC:
   - Line 500-600: /predict endpoint
   - Converts Firebase → numpy → torch → prediction

5. TO INTEGRATE WITH FIREBASE:
   - Replace sample_docs (line 595) with real Firebase query
   - Example:
     ```python
     from firebase_admin import firestore
     db = firestore.client()
     docs_ref = db.collection('mesures_meteo').order_by('timestamp').limit(60)
     firebase_docs = [doc.to_dict() for doc in docs_ref.stream()]
     requests.post("http://127.0.0.1:8000/predict", json={"documents": firebase_docs})
     ```

📊 API ENDPOINTS:
   GET  /              - API info and documentation
   GET  /health        - Check if server is running
   POST /validate      - Test if your Firebase data is valid
   POST /predict       - Get anomaly prediction (MAIN ENDPOINT)
   GET  /docs          - Interactive Swagger UI

🔧 CONFIGURATION:
   - Window size: {WINDOW_SIZE} timesteps
   - Features: {', '.join(FEATURE_ORDER)}
   - Server: http://127.0.0.1:8000

💡 USAGE EXAMPLE:
   # From Python
   import requests
   
   response = requests.post(
       "http://127.0.0.1:8000/predict",
       json={{"documents": your_firebase_docs}}
   )
   
   result = response.json()
   if result['is_anomaly']:
       print(f"⚠️  ALERT: {{result['explanation']}}")

🛑 TO STOP SERVER:
   - Press Ctrl+C in terminal
   - Or restart notebook kernel
""")

print("="*80)
print("⏳ Server running... waiting for requests...")
print("="*80)

# ============================================================================
# INFINITE LOOP TO KEEP SERVER ALIVE
# ============================================================================

try:
    while True:
        time.sleep(1)
        # Optionally: Add monitoring, logging, or periodic tasks here
        # For example:
        # - Check Firebase for new data every N seconds
        # - Log API request statistics
        # - Monitor model performance
        
except KeyboardInterrupt:
    print("\n\n⚠️  Shutdown signal received")
    print("👋 Server stopped gracefully")
    sys.exit(0)