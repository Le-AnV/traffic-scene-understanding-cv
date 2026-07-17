"""Performance tests - End-to-End Latency measurement."""

import sys
import time
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.services.inference_service import inference_service


def test_e2e_latency_inference(test_image_path):
    """Test end-to-end inference latency."""
    print(f"\n🚀 Testing E2E Latency with image: {Path(test_image_path).name}")
    
    # Measure total inference time
    start_time = time.perf_counter()
    
    result = inference_service.process_media(test_image_path, "image")
    
    end_time = time.perf_counter()
    total_latency = end_time - start_time
    
    # Verify result
    assert result is not None
    assert result["media_type"] == "image"
    assert "outputs" in result
    assert len(result["outputs"]) == 3  # segmentation, depth, fusion
    
    # Print results
    print(f"✅ End-to-End Latency: {total_latency:.2f} seconds")
    print(f"✅ Media ID: {result['media_id']}")
    print(f"✅ Outputs generated: {list(result['outputs'].keys())}")
    
    return total_latency


def test_multiple_inference_latency(test_image_path, large_test_image_path):
    """Test latency with different image sizes."""
    print(f"\n📏 Testing Multiple Image Sizes")
    
    test_cases = [
        ("Small Image", test_image_path),
        ("Large Image", large_test_image_path)
    ]
    
    results = {}
    
    for size_name, image_path in test_cases:
        print(f"\n  Processing {size_name}...")
        
        start_time = time.perf_counter()
        result = inference_service.process_media(image_path, "image")
        end_time = time.perf_counter()
        
        latency = end_time - start_time
        results[size_name] = latency
        
        assert result is not None
        print(f"  ✅ {size_name}: {latency:.2f}s")
    
    print(f"\n📊 Latency Summary:")
    for size_name, latency in results.items():
        print(f"  • {size_name}: {latency:.2f}s")
    
    return results


def test_repeated_inference_consistency(test_image_path):
    """Test latency consistency across multiple runs."""
    print(f"\n🔄 Testing Inference Consistency (3 runs)")
    
    latencies = []
    
    for i in range(3):
        print(f"  Run {i+1}/3...")
        
        start_time = time.perf_counter()
        result = inference_service.process_media(test_image_path, "image")
        end_time = time.perf_counter()
        
        latency = end_time - start_time
        latencies.append(latency)
        
        assert result is not None
        print(f"    ✅ Run {i+1}: {latency:.2f}s")
        
        # Small delay between runs
        time.sleep(1)
    
    # Calculate statistics
    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    
    print(f"\n📈 Consistency Analysis:")
    print(f"  • Average: {avg_latency:.2f}s")
    print(f"  • Min: {min_latency:.2f}s") 
    print(f"  • Max: {max_latency:.2f}s")
    print(f"  • Variation: {max_latency - min_latency:.2f}s")
    
    return {
        "average": avg_latency,
        "min": min_latency, 
        "max": max_latency,
        "all_times": latencies
    }


if __name__ == "__main__":
    # Test với demo images
    demo_dir = Path("assets/demo")
    
    print("🚀 Performance Testing Started")
    print("=" * 50)
    
    if demo_dir.exists():
        demo_images = list(demo_dir.glob("*.png")) + list(demo_dir.glob("*.jpg"))
        if demo_images:
            test_img = str(demo_images[0])
            large_img = str(demo_images[1]) if len(demo_images) > 1 else test_img
            
            print(f"📸 Using test images:")
            print(f"   • Small: {Path(test_img).name}")
            print(f"   • Large: {Path(large_img).name}")
            
            try:
                print(f"\n⚠️  Performance tests require model loading (slow)...")
                print(f"   Running basic latency test...")
                
                # Just run one basic test 
                latency = test_e2e_latency_inference(test_img)
                
                print(f"\n📊 Quick Performance Summary:")
                print(f"   • Single inference: {latency:.2f}s")
                
                print(f"\n✅ Performance test completed!")
                print(f"\nℹ️  For full performance testing, uncomment other tests in this file")
                
            except Exception as e:
                print(f"\n❌ Performance test failed: {e}")
                print(f"   This is expected if model files are not available")
        else:
            print("❌ No demo images found in assets/demo/")
            print("   Performance tests require demo images to run")
    else:
        print("❌ Demo directory not found: assets/demo/")
        print("   Performance tests require demo images")
    
    print(f"\nℹ️  Note: Performance tests load models and may take time")