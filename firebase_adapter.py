"""
Firebase Adapter: Converts Firebase documents to model-ready format.

This is the CRITICAL layer that ensures:
- Correct field order (models are order-sensitive)
- Type validation (no strings where floats are expected)
- Missing data detection
- Clear error messages for debugging
"""

from typing import List, Dict
import numpy as np
from config import FEATURE_ORDER, WINDOW_SIZE


class FirebaseAdapter:
    """Converts Firebase documents to model-ready format."""
    
    def __init__(self, feature_order: List[str] = None):
        """
        Initialize adapter with feature order.
        
        Args:
            feature_order: List of feature names in expected order.
                          Defaults to FEATURE_ORDER from config.
        """
        self.feature_order = feature_order or FEATURE_ORDER
        self.n_features = len(self.feature_order)
    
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
        if len(docs) == 0:
            raise ValueError("Empty document list")
        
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
        
        Returns:
            Dictionary with validation results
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

