#!/usr/bin/env python3
"""
Test PPE Detection Model
========================
Quick test to verify the PPE model is working correctly.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

import config
from model_loader import load_model
from ultralytics import YOLO

def test_ppe_model():
    """Test if PPE model loads and can make predictions."""
    print("Testing PPE Detection Model...")
    print("=" * 50)
    
    try:
        # Test model loading
        print("1. Loading PPE model...")
        model_path = config.resolve_model_path(config.PPE_MODEL)
        print(f"   Model path: {model_path}")
        
        model = YOLO(model_path)
        print("   ✅ Model loaded successfully!")
        
        # Check model info
        print(f"   Model type: {type(model)}")
        
        # Test model names/classes
        if hasattr(model, 'names') and model.names:
            print(f"   Model classes: {list(model.names.values())}")
            print(f"   Number of classes: {len(model.names)}")
            
            # Verify expected PPE classes
            expected_classes = set(config.PPE_CLASSES)
            model_classes = set(model.names.values())
            
            if expected_classes.issubset(model_classes):
                print("   ✅ All expected PPE classes found in model!")
            else:
                missing = expected_classes - model_classes
                print(f"   ⚠️ Missing classes: {missing}")
        
        print("\n2. Testing model prediction capability...")
        
        # Create a dummy image for testing
        import numpy as np
        dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Test prediction
        results = model.predict(dummy_image, conf=0.1, verbose=False)
        print("   ✅ Model prediction test successful!")
        
        if results and len(results) > 0:
            result = results[0]
            print(f"   Result type: {type(result)}")
            print(f"   Has boxes: {hasattr(result, 'boxes') and result.boxes is not None}")
            print(f"   Has names: {hasattr(result, 'names') and result.names is not None}")
        
        print("\n🎉 PPE Model Test PASSED!")
        print("The model is ready for use in the Streamlit app.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ PPE Model Test FAILED: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you ran 'python download_ppe_model.py' first")
        print("2. Check if the model file exists in the weights/ directory")
        print("3. Verify your ultralytics installation")
        return False

def main():
    """Main test function."""
    success = test_ppe_model()
    
    if success:
        print("\n🚀 Ready to use PPE Detection!")
        print("Run: streamlit run app.py")
        print("Then select '🏗️ PPE Safety Detection' from the Task dropdown")
    else:
        print("\n🔧 Please fix the issues above before using PPE detection.")

if __name__ == "__main__":
    main()