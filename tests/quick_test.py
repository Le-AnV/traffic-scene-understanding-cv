#!/usr/bin/env python3
"""
Quick test để verify basic functionality
"""

import sys
import os
from pathlib import Path

# Set PYTHONPATH to project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def test_basic_functionality():
    """Test basic functionality without full inference."""
    print("🧪 Testing Basic Functionality (No Model Loading)")
    
    # Test imports
    try:
        from app.config import IMAGE_EXTENSIONS, LOCAL_ONLY
        print(f"✅ Config import successful")
        print(f"   IMAGE_EXTENSIONS: {sorted(IMAGE_EXTENSIONS)}")
        print(f"   LOCAL_ONLY: {LOCAL_ONLY}")
    except Exception as e:
        print(f"❌ Config import failed: {e}")
        return False
    
    # Test basic memory monitoring
    try:
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        print(f"✅ Memory monitoring working")
        print(f"   Current memory: {memory_mb:.2f} MB") 
        
    except Exception as e:
        print(f"❌ Memory monitoring failed: {e}")
        return False
    
    return True

def main():
    print("🚀 Quick Test - No Limits, Real Measurements Only")
    print("=" * 50)
    
    success = test_basic_functionality()
    
    if success:
        print("\n✅ Basic tests passed!")
        print("\nℹ️  To run full tests (requires model files):")
        print("   python run_simple_tests.py")
        print("\nℹ️  Or run individual tests:")
        print("   python tests/test_functional_simple.py")
        print("   python tests/test_performance_simple.py") 
        print("   python tests/test_memory_simple.py")
        print("\n📝 Note: Memory tests now measure REAL usage with NO LIMITS")
        return 0
    else:
        print("\n❌ Basic tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())