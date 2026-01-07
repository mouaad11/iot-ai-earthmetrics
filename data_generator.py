"""
Training Data Generator: Creates synthetic IoT sensor data for training.
"""

import numpy as np
from config import FEATURE_ORDER, N_SAMPLES, ANOMALY_RATE


def generate_iot_training_data(n_samples=N_SAMPLES, n_sensors=None, anomaly_rate=ANOMALY_RATE):
    """
    Generate synthetic training data matching Firebase schema.
    
    Sensors:
    - Temperature (°C): 15-30°C with daily cycle
    - Humidity (%): 40-80% inversely correlated with temp
    - Luminosity (lux): 0-500 with day/night cycle
    
    Args:
        n_samples: Number of samples to generate
        n_sensors: Number of sensors (defaults to len(FEATURE_ORDER))
        anomaly_rate: Proportion of samples that should be anomalies
    
    Returns:
        Tuple of (data, labels) where:
        - data: numpy array of shape (n_samples, n_sensors)
        - labels: numpy array of shape (n_samples,) with 0=normal, 1=anomaly
    """
    if n_sensors is None:
        n_sensors = len(FEATURE_ORDER)
    
    print(f"[Data Generation] Generating {n_samples} samples...")
    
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

