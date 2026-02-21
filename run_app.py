#!/usr/bin/env python3
"""
Launch YOLO Vision Studio with PPE Detection
============================================
Convenience script to launch the Streamlit app with proper environment setup.
"""

import subprocess
import sys
from pathlib import Path
import os

def main():
    """Launch the Streamlit app."""
    print("🚀 Launching YOLO Vision Studio with PPE Detection")
    print("=" * 60)
    
    # Check if we're in the right directory
    app_file = Path("app.py")
    if not app_file.exists():
        print("❌ Error: app.py not found in current directory")
        print("Please run this script from the yolo-streamlit-detection-tracking directory")
        return
    
    # Check if PPE model exists
    ppe_model = Path("weights/ppe_best.pt")
    if not ppe_model.exists():
        print("⚠️ Warning: PPE model not found!")
        print("Run 'python download_ppe_model.py' first to download the PPE model")
        print("Continuing anyway - other models will still work...")
    else:
        print("✅ PPE model found")
    
    # Launch Streamlit
    print("\n🌐 Starting Streamlit server...")
    print("📱 The app will open in your default browser")
    print("🏗️ Select 'PPE Safety Detection' to test the new feature")
    print("\n" + "="*60)
    
    try:
        # Launch streamlit
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], check=True)
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error launching Streamlit: {e}")
        print("Make sure Streamlit is installed: pip install streamlit")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")

if __name__ == "__main__":
    main()