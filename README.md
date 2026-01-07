# SPLADE-IoT: Anomaly Detection System

A complete IoT anomaly detection system with Firebase integration, featuring sparse and dense encoders for real-time sensor data analysis.

## Project Structure

```
iot_ai/
├── config.py              # Configuration constants
├── firebase_adapter.py     # Firebase document conversion
├── data_generator.py       # Training data generation
├── windowing.py           # Sliding window generation
├── models.py              # Model definitions (Sparse & Dense encoders)
├── train.py               # Training script
├── api.py                 # FastAPI server
├── run_api.py             # Entry point for running API
├── static/                # Web interface files
│   ├── index.html         # Main dashboard HTML
│   ├── styles.css         # Professional styling
│   └── app.js             # Interactive JavaScript
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train Models

First, train the models on synthetic data:

```bash
python train.py
```

This will generate:
- `sparse_encoder.pkl` - Sparse feature encoder
- `dense_encoder.pth` - Dense autoencoder model
- `model_metadata.json` - Model metadata

### 2. Run API Server

Start the FastAPI server:

```bash
python run_api.py
```

The server will be available at:
- **Web Dashboard**: http://127.0.0.1:8000 (Interactive web interface)
- **API**: http://127.0.0.1:8000/api (JSON API)
- **Interactive docs**: http://127.0.0.1:8000/docs (Swagger UI)

### 3. Use Web Dashboard

Open your browser and navigate to http://127.0.0.1:8000 to access the professional web interface featuring:

- **Dashboard Tab**: Real-time system statistics, charts, and activity logs
- **Predict Tab**: Interactive anomaly prediction with data input/validation
- **Complete Guide Tab**: Comprehensive documentation with expandable sections
- **API Reference Tab**: Detailed API endpoint documentation

The web interface provides:
- Visual statistics and metrics
- Interactive charts (Chart.js)
- Real-time API health monitoring
- Data validation and prediction interface
- Complete implementation guide with code examples

### 3. Make Predictions

Send POST requests to `/predict` with Firebase documents:

```python
import requests

# Example: 60 consecutive sensor readings
documents = [
    {"temperature": 23.4, "humidite": 61.2, "luminosite": 180.0, "timestamp": 1234567890},
    {"temperature": 23.5, "humidite": 61.0, "luminosite": 182.0, "timestamp": 1234567891},
    # ... 60 total documents
]

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"documents": documents}
)

result = response.json()
if result['is_anomaly']:
    print(f"⚠️  ALERT: {result['explanation']}")
```

## API Endpoints

- `GET /` - Web dashboard (HTML interface)
- `GET /api` - API information (JSON)
- `GET /health` - Health check
- `POST /validate` - Validate Firebase documents
- `POST /predict` - Get anomaly prediction (main endpoint)
- `GET /firebase/status` - Check Firebase connection status
- `GET /firebase/data` - Get latest data from Firebase
- `GET /firebase/statistics` - Get Firebase collection statistics
- `POST /firebase/predict` - Get prediction from latest Firebase data
- `GET /docs` - Interactive Swagger UI

## Configuration

### Firebase Setup

1. Place your Firebase service account JSON file as `firebase-credentials.json` in the project root
2. The system will automatically detect and initialize Firebase on startup
3. Alternatively, set `FIREBASE_CREDENTIALS_PATH` environment variable

### Model Configuration

Edit `config.py` to customize:
- Feature order and names
- Window size and stride
- Model parameters (latent dim, batch size, etc.)
- Training parameters
- API host and port

## Features

- **Sparse Encoder**: Extracts interpretable features for explainability
- **Dense Autoencoder**: Deep learning model for complex pattern detection
- **Firebase Integration**: Real-time data retrieval from Firebase Firestore
- **Live Dashboard**: Professional web interface with real-time updates
- **Real-time API**: FastAPI server for production use
- **Data Validation**: Comprehensive validation of input data
- **Auto-refresh**: Automatic data updates every 30 seconds
- **Live Charts**: Real-time visualization of sensor data
- **Statistics**: Comprehensive sensor statistics and metrics

## Requirements

See `requirements.txt` for full list. Main dependencies:
- PyTorch
- FastAPI
- NumPy, Pandas
- scikit-learn

