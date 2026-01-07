"""
Configuration constants for SPLADE-IoT system.
This is the single source of truth for feature order and model parameters.
"""

# Feature contract: EXACT order and names expected from Firebase
FEATURE_ORDER = [
    "temperature",  # Temperature in Celsius
    "humidite",     # Humidity in percentage
    "luminosite"    # Light intensity in lux
]

# Window parameters
WINDOW_SIZE = 60  # Number of consecutive readings needed for prediction
STRIDE = 30       # Overlap between windows

# Model parameters
LATENT_DIM = 32
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
N_EPOCHS = 30

# Sparse encoder parameters
SPARSE_TOP_K = 12

# Training data parameters
N_SAMPLES = 15000
ANOMALY_RATE = 0.12

# Model file paths
SPARSE_ENCODER_PATH = 'sparse_encoder.pkl'
DENSE_ENCODER_PATH = 'dense_encoder.pth'
METADATA_PATH = 'model_metadata.json'

# API configuration
API_HOST = "127.0.0.1"
API_PORT = 8000

# Anomaly detection thresholds
DENSE_THRESHOLD = 0.02  # Learned from training data
SPARSE_THRESHOLD = 0.5

