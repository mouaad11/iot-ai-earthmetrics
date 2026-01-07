"""
FastAPI Server: Real-time anomaly detection API for IoT sensor data.
"""

import json
import pickle
import time
import numpy as np
import torch
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.preprocessing import StandardScaler
from torch.serialization import add_safe_globals
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from config import (
    FEATURE_ORDER, WINDOW_SIZE, DENSE_THRESHOLD, SPARSE_THRESHOLD,
    SPARSE_ENCODER_PATH, DENSE_ENCODER_PATH, METADATA_PATH
)
from firebase_adapter import FirebaseAdapter
from models import SparseFeatureEncoder, WindowAutoencoder
from firebase_service import FirebaseService
from firebase_service import FirebaseService


# Initialize FastAPI app
app = FastAPI(
    title="SPLADE-IoT Firebase API",
    description="Real-time anomaly detection for IoT sensor data from Firebase",
    version="2.0"
)

# Serve static files
static_dir = os.path.join(os.path.dirname(__file__), 'static')
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    
    @app.get("/")
    async def serve_dashboard():
        """Serve the dashboard HTML"""
        return FileResponse(os.path.join(static_dir, 'index.html'))

# Global model variables (loaded on startup)
sparse_encoder_api = None
autoencoder_api = None
scaler_dense_api = None
adapter_api = None
metadata_api = None
firebase_service = None


# ============================================================================
# Request/Response Models (Data Contracts)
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
    Request model for prediction endpoint.
    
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
    sensor_readings: Optional[dict] = None  # Actual sensor values
    anomaly_timestamps: Optional[List[str]] = None  # Which timestamps are anomalous
    window_statistics: Optional[dict] = None  # Statistical summary


# ============================================================================
# Startup: Load Models into Memory
# ============================================================================

@app.on_event("startup")
async def load_models():
    """Load all trained models into memory when server starts."""
    global sparse_encoder_api, autoencoder_api, scaler_dense_api, adapter_api, metadata_api, firebase_service
    
    print("\n🔄 Loading models into API...")
    
    try:
        # Load sparse encoder
        with open(SPARSE_ENCODER_PATH, 'rb') as f:
            sparse_encoder_api = pickle.load(f)
        
        # Load dense encoder (main model)
        add_safe_globals([StandardScaler])
        checkpoint = torch.load(DENSE_ENCODER_PATH, weights_only=False)
        autoencoder_api = WindowAutoencoder(
            input_dim=checkpoint['input_dim'],
            latent_dim=checkpoint['latent_dim']
        )
        autoencoder_api.load_state_dict(checkpoint['model_state_dict'])
        autoencoder_api.eval()
        scaler_dense_api = checkpoint['scaler']
        
        # Load metadata
        with open(METADATA_PATH, 'r') as f:
            metadata_api = json.load(f)
        
        # Initialize Firebase adapter
        adapter_api = FirebaseAdapter(FEATURE_ORDER)
        
        # Initialize Firebase service (try to find credentials, but always have a service)
        try:
            # Try common locations for Firebase credentials
            possible_paths = [
                'firebase-credentials.json',
                'firebase-adminsdk.json',
                os.path.join(os.path.dirname(__file__), 'firebase-credentials.json')
            ]
            
            # Also check if user provided path via environment variable
            env_path = os.getenv('FIREBASE_CREDENTIALS_PATH')
            if env_path:
                possible_paths.insert(0, env_path)
            
            credentials_found = False
            for path in possible_paths:
                if os.path.exists(path):
                    try:
                        firebase_service = FirebaseService(path)
                        # Check if it actually initialized (not using mock data)
                        if firebase_service.initialized and not firebase_service.use_mock_data:
                            credentials_found = True
                            print(f"✅ Firebase service initialized with: {path}")
                            break
                        else:
                            # If it fell back to mock data, continue trying other paths
                            print(f"⚠️  Firebase at {path} failed, trying next...")
                    except Exception as path_error:
                        print(f"⚠️  Error with {path}: {path_error}")
                        continue
            
            # Always ensure we have a service (with mock data if Firebase failed)
            if not credentials_found or firebase_service is None or firebase_service.use_mock_data:
                print("📊 Using mock data for demonstration (Firebase unavailable or quota exceeded)")
                print("   Place your Firebase service account JSON as 'firebase-credentials.json' to use real data")
                firebase_service = FirebaseService(use_mock_data=True)
        except Exception as e:
            print(f"⚠️  Error initializing Firebase: {e}")
            print("📊 Falling back to mock data immediately")
            # Always create service with mock data on error
            firebase_service = FirebaseService(use_mock_data=True)
        
        print("✅ All models loaded and ready for inference\n")
    except FileNotFoundError as e:
        print(f"❌ Error: Model files not found. Please run train.py first.")
        print(f"   Missing: {e.filename}\n")
    except Exception as e:
        print(f"❌ Error loading models: {e}\n")


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/api")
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
    if adapter_api is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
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
    Main prediction endpoint.
    
    This is where Firebase data comes in and predictions come out.
    
    Flow:
    1. Receive 60 Firebase documents
    2. Validate and convert to numpy array
    3. Run through sparse encoder (interpretability)
    4. Run through dense encoder (main model)
    5. Combine results and return prediction
    """
    if any([sparse_encoder_api is None, autoencoder_api is None, 
            scaler_dense_api is None, adapter_api is None]):
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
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
        dense_anomaly = reconstruction_error > DENSE_THRESHOLD
        sparse_anomaly = sparse_anomaly_score > SPARSE_THRESHOLD
        
        is_anomaly = dense_anomaly or sparse_anomaly
        confidence = min(1.0, (reconstruction_error / DENSE_THRESHOLD + sparse_anomaly_score) / 2)
        
        # === STEP 5: ANALYZE SENSOR READINGS ===
        # Calculate statistics from actual sensor values
        temps = [d.get('temperature', 0) for d in docs if 'temperature' in d]
        humids = [d.get('humidite', 0) for d in docs if 'humidite' in d]
        lights = [d.get('luminosite', 0) for d in docs if 'luminosite' in d]
        
        sensor_readings = {
            "temperature": {
                "current": temps[-1] if temps else None,
                "min": min(temps) if temps else None,
                "max": max(temps) if temps else None,
                "avg": sum(temps) / len(temps) if temps else None,
                "std": float(np.std(temps)) if temps else None
            },
            "humidite": {
                "current": humids[-1] if humids else None,
                "min": min(humids) if humids else None,
                "max": max(humids) if humids else None,
                "avg": sum(humids) / len(humids) if humids else None,
                "std": float(np.std(humids)) if humids else None
            },
            "luminosite": {
                "current": lights[-1] if lights else None,
                "min": min(lights) if lights else None,
                "max": max(lights) if lights else None,
                "avg": sum(lights) / len(lights) if lights else None,
                "std": float(np.std(lights)) if lights else None
            }
        }
        
        # Find anomalous timestamps (readings that deviate significantly)
        anomaly_timestamps = []
        if is_anomaly and temps and humids and lights:
            temp_mean = sensor_readings["temperature"]["avg"]
            temp_std = sensor_readings["temperature"]["std"]
            humid_mean = sensor_readings["humidite"]["avg"]
            humid_std = sensor_readings["humidite"]["std"]
            light_mean = sensor_readings["luminosite"]["avg"]
            light_std = sensor_readings["luminosite"]["std"]
            
            for i, doc in enumerate(docs):
                is_outlier = False
                reasons = []
                
                if 'temperature' in doc and temp_std > 0:
                    temp_z = abs((doc['temperature'] - temp_mean) / temp_std)
                    if temp_z > 2.5:  # 2.5 standard deviations
                        is_outlier = True
                        reasons.append(f"Temperature {doc['temperature']:.1f}°C (z-score: {temp_z:.2f})")
                
                if 'humidite' in doc and humid_std > 0:
                    humid_z = abs((doc['humidite'] - humid_mean) / humid_std)
                    if humid_z > 2.5:
                        is_outlier = True
                        reasons.append(f"Humidity {doc['humidite']:.1f}% (z-score: {humid_z:.2f})")
                
                if 'luminosite' in doc and light_std > 0:
                    light_z = abs((doc['luminosite'] - light_mean) / light_std)
                    if light_z > 2.5:
                        is_outlier = True
                        reasons.append(f"Luminosity {doc['luminosite']:.0f} lux (z-score: {light_z:.2f})")
                
                if is_outlier:
                    timestamp_str = "Unknown"
                    if 'timestamp' in doc:
                        try:
                            ts = doc['timestamp']
                            if isinstance(ts, (int, float)):
                                ts = ts * 1000 if ts < 10000000000 else ts
                            timestamp_str = datetime.fromtimestamp(ts / 1000 if ts > 10000000000 else ts).strftime('%Y-%m-%d %H:%M:%S')
                        except:
                            timestamp_str = str(doc.get('timestamp', 'Unknown'))
                    
                    anomaly_timestamps.append({
                        "timestamp": timestamp_str,
                        "index": i,
                        "reasons": reasons,
                        "readings": {
                            "temperature": doc.get('temperature'),
                            "humidite": doc.get('humidite'),
                            "luminosite": doc.get('luminosite')
                        }
                    })
        
        # === STEP 6: GENERATE ENHANCED EXPLANATION ===
        if is_anomaly:
            # Build detailed explanation
            explanation_parts = ["⚠️ ANOMALY DETECTED"]
            
            # Add sensor readings context
            if sensor_readings["temperature"]["current"] is not None:
                temp_curr = sensor_readings["temperature"]["current"]
                temp_avg = sensor_readings["temperature"]["avg"]
                temp_dev = temp_curr - temp_avg
                explanation_parts.append(
                    f"Current temperature: {temp_curr:.1f}°C "
                    f"(avg: {temp_avg:.1f}°C, deviation: {temp_dev:+.1f}°C)"
                )
            
            if sensor_readings["humidite"]["current"] is not None:
                humid_curr = sensor_readings["humidite"]["current"]
                humid_avg = sensor_readings["humidite"]["avg"]
                humid_dev = humid_curr - humid_avg
                explanation_parts.append(
                    f"Current humidity: {humid_curr:.1f}% "
                    f"(avg: {humid_avg:.1f}%, deviation: {humid_dev:+.1f}%)"
                )
            
            if sensor_readings["luminosite"]["current"] is not None:
                light_curr = sensor_readings["luminosite"]["current"]
                light_avg = sensor_readings["luminosite"]["avg"]
                light_dev = light_curr - light_avg
                explanation_parts.append(
                    f"Current luminosity: {light_curr:.0f} lux "
                    f"(avg: {light_avg:.0f} lux, deviation: {light_dev:+.0f} lux)"
                )
            
            # Add top feature interpretation
            if sorted_features:
                top_feature = sorted_features[0]
                feature_name = top_feature[0]
                # Parse feature name to get sensor and statistic
                if '_' in feature_name:
                    sensor_name, stat_name = feature_name.split('_', 1)
                    explanation_parts.append(
                        f"Primary indicator: {sensor_name} {stat_name} "
                        f"(anomaly weight: {top_feature[1]:.3f})"
                    )
            
            # Add anomaly timestamps
            if anomaly_timestamps:
                explanation_parts.append(f"\nAnomalous readings detected at {len(anomaly_timestamps)} timestamp(s):")
                for anom in anomaly_timestamps[:3]:  # Show first 3
                    explanation_parts.append(
                        f"  • {anom['timestamp']}: {', '.join(anom['reasons'])}"
                    )
                if len(anomaly_timestamps) > 3:
                    explanation_parts.append(f"  ... and {len(anomaly_timestamps) - 3} more")
            
            # Add model confirmation
            if dense_anomaly and sparse_anomaly:
                explanation_parts.append("Both sparse and dense models confirm the anomaly.")
            elif dense_anomaly:
                explanation_parts.append("Dense autoencoder detected complex pattern deviation.")
            else:
                explanation_parts.append("Sparse encoder detected statistical anomaly.")
            
            explanation = "\n".join(explanation_parts)
        else:
            # Normal operation with context
            explanation_parts = ["✅ NORMAL OPERATION"]
            
            if sensor_readings["temperature"]["current"] is not None:
                explanation_parts.append(
                    f"Temperature: {sensor_readings['temperature']['current']:.1f}°C "
                    f"(range: {sensor_readings['temperature']['min']:.1f} - {sensor_readings['temperature']['max']:.1f}°C)"
                )
            
            if sensor_readings["humidite"]["current"] is not None:
                explanation_parts.append(
                    f"Humidity: {sensor_readings['humidite']['current']:.1f}% "
                    f"(range: {sensor_readings['humidite']['min']:.1f} - {sensor_readings['humidite']['max']:.1f}%)"
                )
            
            if sensor_readings["luminosite"]["current"] is not None:
                explanation_parts.append(
                    f"Luminosity: {sensor_readings['luminosite']['current']:.0f} lux "
                    f"(range: {sensor_readings['luminosite']['min']:.0f} - {sensor_readings['luminosite']['max']:.0f} lux)"
                )
            
            explanation = "\n".join(explanation_parts)
        
        # Window statistics
        window_statistics = {
            "window_size": len(docs),
            "time_span": {
                "start": docs[0].get('timestamp') if docs else None,
                "end": docs[-1].get('timestamp') if docs else None
            },
            "sensor_statistics": sensor_readings
        }
        
        return PredictionResponse(
            is_anomaly=is_anomaly,
            confidence=float(confidence),
            reconstruction_error=reconstruction_error,
            sparse_anomaly_score=sparse_anomaly_score,
            explanation=explanation,
            top_features=sorted_features[:5],
            timestamp=datetime.now().isoformat(),
            sensor_readings=sensor_readings,
            anomaly_timestamps=[a["timestamp"] for a in anomaly_timestamps] if anomaly_timestamps else None,
            window_statistics=window_statistics
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/firebase/status")
async def firebase_status():
    """Check Firebase connection status"""
    # Always ensure firebase_service exists (create with mock data if needed)
    global firebase_service
    if firebase_service is None:
        firebase_service = FirebaseService(use_mock_data=True)
    
    return {
        "connected": firebase_service.initialized and not firebase_service.use_mock_data,
        "message": "Firebase connected" if (firebase_service.initialized and not firebase_service.use_mock_data) else "Using mock data (Firebase unavailable or quota exceeded)",
        "using_mock_data": firebase_service.use_mock_data
    }


@app.get("/firebase/data")
async def get_firebase_data(limit: int = WINDOW_SIZE):
    """Get latest data from Firebase or mock data"""
    # Always ensure firebase_service exists (create with mock data if needed)
    global firebase_service
    if firebase_service is None:
        firebase_service = FirebaseService(use_mock_data=True)
    
    try:
        data = firebase_service.get_latest_readings(limit=limit)
        return {
            "count": len(data),
            "data": data,
            "timestamp": datetime.now().isoformat(),
            "using_mock_data": firebase_service.use_mock_data
        }
    except Exception as e:
        # If error occurs, fall back to mock data
        print(f"⚠️  Error in get_firebase_data: {e}, using mock data")
        firebase_service = FirebaseService(use_mock_data=True)
        data = firebase_service.get_latest_readings(limit=limit)
        return {
            "count": len(data),
            "data": data,
            "timestamp": datetime.now().isoformat(),
            "using_mock_data": True
        }


@app.get("/firebase/statistics")
async def get_firebase_statistics():
    """Get statistics about Firebase collection or mock data"""
    # Always ensure firebase_service exists (create with mock data if needed)
    global firebase_service
    if firebase_service is None:
        firebase_service = FirebaseService(use_mock_data=True)
    
    try:
        stats = firebase_service.get_statistics()
        stats["using_mock_data"] = firebase_service.use_mock_data
        return stats
    except Exception as e:
        # If error occurs, fall back to mock data
        print(f"⚠️  Error in get_firebase_statistics: {e}, using mock data")
        firebase_service = FirebaseService(use_mock_data=True)
        stats = firebase_service.get_statistics()
        stats["using_mock_data"] = True
        return stats


@app.post("/firebase/predict")
async def predict_from_firebase():
    """Get latest data from Firebase (or mock data) and make prediction"""
    # Always ensure firebase_service exists (create with mock data if needed)
    global firebase_service
    if firebase_service is None:
        firebase_service = FirebaseService(use_mock_data=True)
    
    if any([sparse_encoder_api is None, autoencoder_api is None, 
            scaler_dense_api is None, adapter_api is None]):
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
    try:
        # Get latest readings from Firebase or mock data
        docs = firebase_service.get_latest_readings(limit=WINDOW_SIZE)
        
        if len(docs) < WINDOW_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Not enough data in Firebase. Need {WINDOW_SIZE} readings, got {len(docs)}"
            )
        
        # Convert Firebase documents to prediction format
        # Remove 'id' field if present
        prediction_docs = []
        for doc in docs:
            doc_copy = {k: v for k, v in doc.items() if k != 'id'}
            prediction_docs.append(doc_copy)
        
        # Use existing prediction logic
        window = adapter_api.docs_to_window(prediction_docs, sort_by="timestamp")
        
        # Sparse encoding
        sparse_repr = sparse_encoder_api.encode(window)
        sorted_features = sorted(sparse_repr.items(), key=lambda x: x[1], reverse=True)
        sparse_anomaly_score = float(np.mean(list(sparse_repr.values())))
        
        # Dense encoding
        window_flat = window.reshape(1, -1)
        window_scaled = scaler_dense_api.transform(window_flat)
        window_tensor = torch.FloatTensor(window_scaled)
        
        with torch.no_grad():
            reconstructed, latent = autoencoder_api(window_tensor)
            reconstruction_error = float(torch.mean((window_tensor - reconstructed) ** 2).item())
        
        # Combine predictions
        dense_anomaly = reconstruction_error > DENSE_THRESHOLD
        sparse_anomaly = sparse_anomaly_score > SPARSE_THRESHOLD
        is_anomaly = dense_anomaly or sparse_anomaly
        confidence = min(1.0, (reconstruction_error / DENSE_THRESHOLD + sparse_anomaly_score) / 2)
        
        # Analyze sensor readings (same enhanced logic)
        temps = [d.get('temperature', 0) for d in prediction_docs if 'temperature' in d]
        humids = [d.get('humidite', 0) for d in prediction_docs if 'humidite' in d]
        lights = [d.get('luminosite', 0) for d in prediction_docs if 'luminosite' in d]
        
        sensor_readings = {
            "temperature": {
                "current": temps[-1] if temps else None,
                "min": min(temps) if temps else None,
                "max": max(temps) if temps else None,
                "avg": sum(temps) / len(temps) if temps else None,
                "std": float(np.std(temps)) if temps else None
            },
            "humidite": {
                "current": humids[-1] if humids else None,
                "min": min(humids) if humids else None,
                "max": max(humids) if humids else None,
                "avg": sum(humids) / len(humids) if humids else None,
                "std": float(np.std(humids)) if humids else None
            },
            "luminosite": {
                "current": lights[-1] if lights else None,
                "min": min(lights) if lights else None,
                "max": max(lights) if lights else None,
                "avg": sum(lights) / len(lights) if lights else None,
                "std": float(np.std(lights)) if lights else None
            }
        }
        
        # Find anomalous timestamps
        anomaly_timestamps = []
        if is_anomaly and temps and humids and lights:
            temp_mean = sensor_readings["temperature"]["avg"]
            temp_std = sensor_readings["temperature"]["std"]
            humid_mean = sensor_readings["humidite"]["avg"]
            humid_std = sensor_readings["humidite"]["std"]
            light_mean = sensor_readings["luminosite"]["avg"]
            light_std = sensor_readings["luminosite"]["std"]
            
            for i, doc in enumerate(prediction_docs):
                is_outlier = False
                reasons = []
                
                if 'temperature' in doc and temp_std > 0:
                    temp_z = abs((doc['temperature'] - temp_mean) / temp_std)
                    if temp_z > 2.5:
                        is_outlier = True
                        reasons.append(f"Temperature {doc['temperature']:.1f}°C (z-score: {temp_z:.2f})")
                
                if 'humidite' in doc and humid_std > 0:
                    humid_z = abs((doc['humidite'] - humid_mean) / humid_std)
                    if humid_z > 2.5:
                        is_outlier = True
                        reasons.append(f"Humidity {doc['humidite']:.1f}% (z-score: {humid_z:.2f})")
                
                if 'luminosite' in doc and light_std > 0:
                    light_z = abs((doc['luminosite'] - light_mean) / light_std)
                    if light_z > 2.5:
                        is_outlier = True
                        reasons.append(f"Luminosity {doc['luminosite']:.0f} lux (z-score: {light_z:.2f})")
                
                if is_outlier:
                    timestamp_str = "Unknown"
                    if 'timestamp' in doc:
                        try:
                            ts = doc['timestamp']
                            if isinstance(ts, (int, float)):
                                ts = ts * 1000 if ts < 10000000000 else ts
                            timestamp_str = datetime.fromtimestamp(ts / 1000 if ts > 10000000000 else ts).strftime('%Y-%m-%d %H:%M:%S')
                        except:
                            timestamp_str = str(doc.get('timestamp', 'Unknown'))
                    
                    anomaly_timestamps.append({
                        "timestamp": timestamp_str,
                        "index": i,
                        "reasons": reasons,
                        "readings": {
                            "temperature": doc.get('temperature'),
                            "humidite": doc.get('humidite'),
                            "luminosite": doc.get('luminosite')
                        }
                    })
        
        # Generate enhanced explanation
        if is_anomaly:
            explanation_parts = ["⚠️ ANOMALY DETECTED"]
            
            if sensor_readings["temperature"]["current"] is not None:
                temp_curr = sensor_readings["temperature"]["current"]
                temp_avg = sensor_readings["temperature"]["avg"]
                temp_dev = temp_curr - temp_avg
                explanation_parts.append(
                    f"Current temperature: {temp_curr:.1f}°C "
                    f"(avg: {temp_avg:.1f}°C, deviation: {temp_dev:+.1f}°C)"
                )
            
            if sensor_readings["humidite"]["current"] is not None:
                humid_curr = sensor_readings["humidite"]["current"]
                humid_avg = sensor_readings["humidite"]["avg"]
                humid_dev = humid_curr - humid_avg
                explanation_parts.append(
                    f"Current humidity: {humid_curr:.1f}% "
                    f"(avg: {humid_avg:.1f}%, deviation: {humid_dev:+.1f}%)"
                )
            
            if sensor_readings["luminosite"]["current"] is not None:
                light_curr = sensor_readings["luminosite"]["current"]
                light_avg = sensor_readings["luminosite"]["avg"]
                light_dev = light_curr - light_avg
                explanation_parts.append(
                    f"Current luminosity: {light_curr:.0f} lux "
                    f"(avg: {light_avg:.0f} lux, deviation: {light_dev:+.0f} lux)"
                )
            
            if sorted_features:
                top_feature = sorted_features[0]
                feature_name = top_feature[0]
                if '_' in feature_name:
                    sensor_name, stat_name = feature_name.split('_', 1)
                    explanation_parts.append(
                        f"Primary indicator: {sensor_name} {stat_name} "
                        f"(anomaly weight: {top_feature[1]:.3f})"
                    )
            
            if anomaly_timestamps:
                explanation_parts.append(f"\nAnomalous readings detected at {len(anomaly_timestamps)} timestamp(s):")
                for anom in anomaly_timestamps[:3]:
                    explanation_parts.append(
                        f"  • {anom['timestamp']}: {', '.join(anom['reasons'])}"
                    )
                if len(anomaly_timestamps) > 3:
                    explanation_parts.append(f"  ... and {len(anomaly_timestamps) - 3} more")
            
            if dense_anomaly and sparse_anomaly:
                explanation_parts.append("Both sparse and dense models confirm the anomaly.")
            elif dense_anomaly:
                explanation_parts.append("Dense autoencoder detected complex pattern deviation.")
            else:
                explanation_parts.append("Sparse encoder detected statistical anomaly.")
            
            explanation = "\n".join(explanation_parts)
        else:
            explanation_parts = ["✅ NORMAL OPERATION"]
            
            if sensor_readings["temperature"]["current"] is not None:
                explanation_parts.append(
                    f"Temperature: {sensor_readings['temperature']['current']:.1f}°C "
                    f"(range: {sensor_readings['temperature']['min']:.1f} - {sensor_readings['temperature']['max']:.1f}°C)"
                )
            
            if sensor_readings["humidite"]["current"] is not None:
                explanation_parts.append(
                    f"Humidity: {sensor_readings['humidite']['current']:.1f}% "
                    f"(range: {sensor_readings['humidite']['min']:.1f} - {sensor_readings['humidite']['max']:.1f}%)"
                )
            
            if sensor_readings["luminosite"]["current"] is not None:
                explanation_parts.append(
                    f"Luminosity: {sensor_readings['luminosite']['current']:.0f} lux "
                    f"(range: {sensor_readings['luminosite']['min']:.0f} - {sensor_readings['luminosite']['max']:.0f} lux)"
                )
            
            explanation = "\n".join(explanation_parts)
        
        window_statistics = {
            "window_size": len(prediction_docs),
            "time_span": {
                "start": prediction_docs[0].get('timestamp') if prediction_docs else None,
                "end": prediction_docs[-1].get('timestamp') if prediction_docs else None
            },
            "sensor_statistics": sensor_readings
        }
        
        return PredictionResponse(
            is_anomaly=is_anomaly,
            confidence=float(confidence),
            reconstruction_error=reconstruction_error,
            sparse_anomaly_score=sparse_anomaly_score,
            explanation=explanation,
            top_features=sorted_features[:5],
            timestamp=datetime.now().isoformat(),
            sensor_readings=sensor_readings,
            anomaly_timestamps=[a["timestamp"] for a in anomaly_timestamps] if anomaly_timestamps else None,
            window_statistics=window_statistics
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

