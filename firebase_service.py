"""
Firebase Service: Real-time data retrieval from Firebase Firestore.
"""

import os
import json
import random
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import firebase_admin
from firebase_admin import credentials, firestore
from dotenv import load_dotenv
from config import FEATURE_ORDER, WINDOW_SIZE

# Load environment variables from .env file
load_dotenv()


class FirebaseService:
    """Service for interacting with Firebase Firestore."""
    
    def __init__(self, credentials_path: str = None, use_mock_data: bool = False):
        """
        Initialize Firebase service.
        
        Args:
            credentials_path: Path to Firebase service account JSON file
            use_mock_data: If True, use mock data instead of Firebase
        """
        self.db = None
        self.initialized = False
        self.use_mock_data = use_mock_data
        
        if use_mock_data:
            self.initialized = True
            print("📊 Using mock data (Firebase disabled)")
        elif credentials_path and os.path.exists(credentials_path):
            self.initialize(credentials_path)
        else:
            # Try to get path from environment variable
            env_path = os.getenv('FIREBASE_CREDENTIALS_PATH')
            if env_path and os.path.exists(env_path):
                self.initialize(env_path)
            else:
                # Try default path
                default_path = 'firebase-credentials.json'
                if os.path.exists(default_path):
                    self.initialize(default_path)
                else:
                    # Fallback to mock data if no credentials found
                    self.use_mock_data = True
                    self.initialized = True
                    print("📊 No Firebase credentials found, using mock data")
    
    def initialize(self, credentials_path: str):
        """Initialize Firebase Admin SDK with quick timeout for quota issues."""
        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(credentials_path)
                firebase_admin.initialize_app(cred)
            
            # Quick test query to check if quota is exceeded
            # Use a very small limit and timeout to fail fast
            self.db = firestore.client()
            
            # Try a minimal query to test connection (with timeout handling)
            try:
                # This will fail quickly if quota is exceeded
                test_query = self.db.collection("mesures_meteo").limit(1)
                list(test_query.stream())  # Force execution
            except Exception as query_error:
                # If query fails (quota, permission, etc.), use mock data
                error_msg = str(query_error).lower()
                if 'quota' in error_msg or 'limit' in error_msg or 'permission' in error_msg:
                    print(f"⚠️  Firebase quota/permission issue detected: {query_error}")
                    print("📊 Switching to mock data immediately")
                    self.initialized = False
                    self.use_mock_data = True
                    return
                # Re-raise if it's a different error
                raise
            
            self.initialized = True
            self.use_mock_data = False
            print(f"✅ Firebase initialized successfully")
        except Exception as e:
            error_msg = str(e).lower()
            print(f"❌ Error initializing Firebase: {e}")
            # Check if it's a quota/permission error
            if 'quota' in error_msg or 'limit' in error_msg or 'permission' in error_msg or 'resource' in error_msg:
                print("📊 Firebase quota exceeded or permission denied - using mock data immediately")
            else:
                print("📊 Falling back to mock data")
            self.initialized = False
            self.use_mock_data = True
    
    def _generate_mock_data(self, limit: int = WINDOW_SIZE) -> List[Dict]:
        """Generate realistic mock IoT sensor data."""
        now = int(datetime.now().timestamp())
        documents = []
        
        # Generate data with realistic patterns
        base_temp = 22.0
        base_humid = 60.0
        base_light = 200.0
        
        # Use a seed based on current time to get consistent but varying data
        random.seed(now // 60)  # Change every minute
        np.random.seed(now // 60)
        
        for i in range(limit):
            # Time progression (1 minute intervals)
            timestamp = now - (limit - i) * 60
            
            # Add realistic variations
            # Temperature: daily cycle + small random
            temp = base_temp + 3 * np.sin(2 * np.pi * (i / 1440)) + random.uniform(-0.5, 0.5)
            
            # Humidity: inversely correlated with temp + variation
            humid = base_humid - 0.5 * (temp - base_temp) + random.uniform(-2, 2)
            humid = max(30, min(80, humid))  # Clamp to reasonable range
            
            # Light: day/night cycle
            hour_of_day = (i // 60) % 24
            if 6 <= hour_of_day <= 18:
                light = base_light + random.uniform(-20, 20)
            else:
                light = random.uniform(0, 30)  # Night time
            
            documents.append({
                'temperature': round(temp, 1),
                'humidite': round(humid, 1),
                'luminosite': round(light, 0),
                'timestamp': timestamp,
                'id': f'mock_{i}'
            })
        
        return documents
    
    def get_latest_readings(self, collection_name: str = "mesures_meteo", 
                           limit: int = WINDOW_SIZE) -> List[Dict]:
        """
        Get latest N readings from Firebase or mock data.
        
        Args:
            collection_name: Name of the Firestore collection
            limit: Number of documents to retrieve
        
        Returns:
            List of document dictionaries
        """
        # Always use mock data if flag is set
        if self.use_mock_data:
            return self._generate_mock_data(limit)
        
        if not self.initialized:
            # Fallback to mock data immediately
            self.use_mock_data = True
            return self._generate_mock_data(limit)
        
        try:
            # Query latest documents ordered by timestamp
            docs_ref = self.db.collection(collection_name)\
                .order_by('timestamp', direction=firestore.Query.DESCENDING)\
                .limit(limit)
            
            docs = docs_ref.stream()
            
            # Convert to list of dicts
            documents = []
            for doc in docs:
                doc_data = doc.to_dict()
                doc_data['id'] = doc.id
                documents.append(doc_data)
            
            # Reverse to get oldest first (for proper time ordering)
            documents.reverse()
            
            # If we got fewer documents than requested, supplement with mock data
            if len(documents) < limit:
                print(f"⚠️ Only got {len(documents)} documents, supplementing with mock data")
                mock_data = self._generate_mock_data(limit - len(documents))
                documents.extend(mock_data)
            
            return documents
        
        except Exception as e:
            error_msg = str(e).lower()
            # Check for quota/permission errors
            if 'quota' in error_msg or 'limit' in error_msg or 'permission' in error_msg or 'resource' in error_msg:
                print(f"❌ Firebase quota/permission error: {e}")
                print("📊 Switching to mock data permanently")
                self.use_mock_data = True
                self.initialized = False
            else:
                print(f"❌ Error fetching from Firebase: {e}")
                print("📊 Falling back to mock data")
            return self._generate_mock_data(limit)
    
    def get_readings_by_time_range(self, collection_name: str = "mesures_meteo",
                                   hours: int = 1) -> List[Dict]:
        """
        Get readings from the last N hours.
        
        Args:
            collection_name: Name of the Firestore collection
            hours: Number of hours to look back
        
        Returns:
            List of document dictionaries
        """
        if not self.initialized:
            raise RuntimeError("Firebase not initialized.")
        
        try:
            # Calculate timestamp threshold
            threshold = datetime.now() - timedelta(hours=hours)
            threshold_timestamp = int(threshold.timestamp())
            
            # Query documents within time range
            docs_ref = self.db.collection(collection_name)\
                .where('timestamp', '>=', threshold_timestamp)\
                .order_by('timestamp')\
                .stream()
            
            documents = []
            for doc in docs_ref:
                doc_data = doc.to_dict()
                doc_data['id'] = doc.id
                documents.append(doc_data)
            
            return documents
        
        except Exception as e:
            print(f"❌ Error fetching from Firebase: {e}")
            return []
    
    def get_all_readings(self, collection_name: str = "mesures_meteo") -> List[Dict]:
        """
        Get all readings from the collection.
        
        Args:
            collection_name: Name of the Firestore collection
        
        Returns:
            List of document dictionaries
        """
        if not self.initialized:
            raise RuntimeError("Firebase not initialized.")
        
        try:
            docs_ref = self.db.collection(collection_name)\
                .order_by('timestamp')\
                .stream()
            
            documents = []
            for doc in docs_ref:
                doc_data = doc.to_dict()
                doc_data['id'] = doc.id
                documents.append(doc_data)
            
            return documents
        
        except Exception as e:
            print(f"❌ Error fetching from Firebase: {e}")
            return []
    
    def get_statistics(self, collection_name: str = "mesures_meteo") -> Dict:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with statistics
        """
        if self.use_mock_data or not self.initialized:
            # Generate mock statistics
            mock_data = self._generate_mock_data(100)  # Generate more for better stats
            temps = [r.get('temperature', 0) for r in mock_data]
            humids = [r.get('humidite', 0) for r in mock_data]
            lights = [r.get('luminosite', 0) for r in mock_data]
            
            return {
                "total_readings": len(mock_data),
                "latest_reading": mock_data[-1] if mock_data else None,
                "collection_name": collection_name,
                "temperature": {
                    "min": min(temps) if temps else 0,
                    "max": max(temps) if temps else 0,
                    "avg": sum(temps) / len(temps) if temps else 0,
                    "count": len(temps)
                },
                "humidite": {
                    "min": min(humids) if humids else 0,
                    "max": max(humids) if humids else 0,
                    "avg": sum(humids) / len(humids) if humids else 0,
                    "count": len(humids)
                },
                "luminosite": {
                    "min": min(lights) if lights else 0,
                    "max": max(lights) if lights else 0,
                    "avg": sum(lights) / len(lights) if lights else 0,
                    "count": len(lights)
                },
                "time_range": {
                    "oldest": mock_data[0].get('timestamp') if mock_data else None,
                    "newest": mock_data[-1].get('timestamp') if mock_data else None
                }
            }
        
        try:
            # Get latest reading
            latest = self.get_latest_readings(collection_name, limit=1)
            latest_reading = latest[0] if latest else None
            
            # Get all readings for stats
            all_readings = self.get_all_readings(collection_name)
            
            if not all_readings:
                return {
                    "total_readings": 0,
                    "latest_reading": None,
                    "collection_name": collection_name
                }
            
            # Calculate statistics
            temps = [r.get('temperature', 0) for r in all_readings if 'temperature' in r]
            humids = [r.get('humidite', 0) for r in all_readings if 'humidite' in r]
            lights = [r.get('luminosite', 0) for r in all_readings if 'luminosite' in r]
            
            stats = {
                "total_readings": len(all_readings),
                "latest_reading": latest_reading,
                "collection_name": collection_name,
                "temperature": {
                    "min": min(temps) if temps else 0,
                    "max": max(temps) if temps else 0,
                    "avg": sum(temps) / len(temps) if temps else 0,
                    "count": len(temps)
                },
                "humidite": {
                    "min": min(humids) if humids else 0,
                    "max": max(humids) if humids else 0,
                    "avg": sum(humids) / len(humids) if humids else 0,
                    "count": len(humids)
                },
                "luminosite": {
                    "min": min(lights) if lights else 0,
                    "max": max(lights) if lights else 0,
                    "avg": sum(lights) / len(lights) if lights else 0,
                    "count": len(lights)
                },
                "time_range": {
                    "oldest": all_readings[0].get('timestamp') if all_readings else None,
                    "newest": all_readings[-1].get('timestamp') if all_readings else None
                }
            }
            
            return stats
        
        except Exception as e:
            print(f"❌ Error calculating statistics: {e}")
            print("📊 Falling back to mock statistics")
            # Return mock stats on error
            mock_data = self._generate_mock_data(100)
            temps = [r.get('temperature', 0) for r in mock_data]
            humids = [r.get('humidite', 0) for r in mock_data]
            lights = [r.get('luminosite', 0) for r in mock_data]
            
            return {
                "total_readings": len(mock_data),
                "latest_reading": mock_data[-1] if mock_data else None,
                "collection_name": collection_name,
                "temperature": {
                    "min": min(temps) if temps else 0,
                    "max": max(temps) if temps else 0,
                    "avg": sum(temps) / len(temps) if temps else 0,
                    "count": len(temps)
                },
                "humidite": {
                    "min": min(humids) if humids else 0,
                    "max": max(humids) if humids else 0,
                    "avg": sum(humids) / len(humids) if humids else 0,
                    "count": len(humids)
                },
                "luminosite": {
                    "min": min(lights) if lights else 0,
                    "max": max(lights) if lights else 0,
                    "avg": sum(lights) / len(lights) if lights else 0,
                    "count": len(lights)
                }
            }

