#!/usr/bin/env python3
"""
Download PPE Detection Model for Construction Site Safety
========================================================
Downloads the custom-trained YOLOv8 model for PPE detection from the
Construction Site Safety repository.
"""

import os
import requests
from pathlib import Path
import zipfile
import tempfile
import shutil

# Configuration
REPO_URL = "https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection"
MODEL_DOWNLOAD_URL = "https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection/raw/main/models/best.pt"
WEIGHTS_DIR = Path(__file__).parent / "weights"

# PPE Classes (from the repository)
PPE_CLASSES = [
    'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 
    'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'
]

def download_ppe_model():
    """Download the PPE detection model."""
    print("Downloading PPE Detection Model...")
    
    # Ensure weights directory exists
    WEIGHTS_DIR.mkdir(exist_ok=True)
    
    model_path = WEIGHTS_DIR / "ppe_best.pt"
    
    # Check if model already exists
    if model_path.exists():
        print(f"PPE model already exists at: {model_path}")
        return str(model_path)
    
    try:
        # Download the model
        print(f"Downloading from: {MODEL_DOWNLOAD_URL}")
        response = requests.get(MODEL_DOWNLOAD_URL, stream=True)
        response.raise_for_status()
        
        # Save the model
        with open(model_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"PPE model downloaded successfully to: {model_path}")
        print(f"Model size: {model_path.stat().st_size / (1024*1024):.1f} MB")
        
        return str(model_path)
        
    except Exception as e:
        print(f"Failed to download PPE model: {e}")
        print(f"You can manually download from: {MODEL_DOWNLOAD_URL}")
        print(f"Save it as: {model_path}")
        return None

def create_ppe_config():
    """Create PPE-specific configuration."""
    config_content = f"""# PPE Detection Configuration
# Generated automatically by download_ppe_model.py

PPE_CLASSES = {PPE_CLASSES}

PPE_CLASS_DESCRIPTIONS = {{
    'Hardhat': 'Worker wearing safety helmet',
    'Mask': 'Worker wearing face mask/respirator',
    'NO-Hardhat': 'Worker NOT wearing safety helmet',
    'NO-Mask': 'Worker NOT wearing face mask',
    'NO-Safety Vest': 'Worker NOT wearing safety vest',
    'Person': 'Person/Worker detected',
    'Safety Cone': 'Traffic/Safety cone',
    'Safety Vest': 'Worker wearing safety vest',
    'machinery': 'Construction machinery',
    'vehicle': 'Construction vehicle'
}}

PPE_SAFETY_VIOLATIONS = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
PPE_SAFETY_COMPLIANCE = ['Hardhat', 'Mask', 'Safety Vest']

# Color coding for different PPE classes
PPE_COLORS = {{
    'Hardhat': '#00FF00',        # Green - Safe
    'Mask': '#00FF00',           # Green - Safe
    'Safety Vest': '#00FF00',    # Green - Safe
    'NO-Hardhat': '#FF0000',     # Red - Violation
    'NO-Mask': '#FF0000',        # Red - Violation
    'NO-Safety Vest': '#FF0000', # Red - Violation
    'Person': '#FFFF00',         # Yellow - Neutral
    'Safety Cone': '#FFA500',    # Orange - Equipment
    'machinery': '#800080',      # Purple - Machinery
    'vehicle': '#0000FF'         # Blue - Vehicle
}}
"""
    
    config_file = Path(__file__).parent / "ppe_config.py"
    with open(config_file, 'w') as f:
        f.write(config_content)
    
    print(f"PPE configuration created: {config_file}")

def main():
    """Main function to download PPE model and setup configuration."""
    print("Setting up PPE Detection for Construction Site Safety")
    print("=" * 60)
    
    # Download the model
    model_path = download_ppe_model()
    
    # Create configuration
    create_ppe_config()
    
    if model_path:
        print("\nPPE Detection setup complete!")
        print(f"Model location: {model_path}")
        print(f"Classes detected: {', '.join(PPE_CLASSES)}")
        print("\nUsage:")
        print("   1. Select 'PPE Detection' task in the Streamlit app")
        print("   2. Upload construction site images")
        print("   3. Monitor safety compliance automatically")
        print("\nSafety Violations Detected:")
        print("   - NO-Hardhat, NO-Mask, NO-Safety Vest")
        print("Safety Compliance Detected:")
        print("   - Hardhat, Mask, Safety Vest")
    else:
        print("\nSetup incomplete. Please download the model manually.")

if __name__ == "__main__":
    main()