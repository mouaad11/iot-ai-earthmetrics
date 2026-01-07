"""
Entry point for running the FastAPI server.
"""

import sys
import time
import uvicorn
import nest_asyncio
from config import API_HOST, API_PORT

# Apply nest_asyncio for Jupyter compatibility
nest_asyncio.apply()

from api import app


def main():
    """Run the FastAPI server."""
    print("="*80)
    print("SPLADE-IoT: Firebase-Integrated Anomaly Detection System")
    print("="*80)
    print(f"\n🚀 Starting API server at http://{API_HOST}:{API_PORT}")
    print(f"📚 Interactive docs at http://{API_HOST}:{API_PORT}/docs\n")
    
    try:
        uvicorn.run(
            app,
            host=API_HOST,
            port=API_PORT,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Shutdown signal received")
        print("👋 Server stopped gracefully")
        sys.exit(0)


if __name__ == "__main__":
    main()

