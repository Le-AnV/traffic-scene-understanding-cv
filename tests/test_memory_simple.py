"""Memory usage tests - Real memory consumption measurement."""

import gc
import sys
import time
from pathlib import Path

import psutil
import torch

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.services.inference_service import inference_service


class MemoryMonitor:
    """Simple memory monitoring utility."""
    
    def __init__(self):
        self.process = psutil.Process()
        self.initial_memory = 0
        self.peak_memory = 0
        
    def start_monitoring(self):
        """Start memory monitoring."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.initial_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        self.peak_memory = self.initial_memory
        
    def update_peak(self):
        """Update peak memory if current usage is higher."""
        current_memory = self.process.memory_info().rss / 1024 / 1024
        if current_memory > self.peak_memory:
            self.peak_memory = current_memory
            
    def get_current_usage(self):
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024
    
    def get_gpu_usage(self):
        """Get GPU memory usage if available."""
        if torch.cuda.is_available():
            return {
                "allocated": torch.cuda.memory_allocated() / 1024 / 1024,
                "reserved": torch.cuda.memory_reserved() / 1024 / 1024,
                "max_allocated": torch.cuda.max_memory_allocated() / 1024 / 1024
            }
        return {"allocated": 0, "reserved": 0, "max_allocated": 0}
    
    def get_summary(self):
        """Get memory usage summary."""
        final_memory = self.get_current_usage()
        gpu_usage = self.get_gpu_usage()
        
        return {
            "initial_mb": self.initial_memory,
            "final_mb": final_memory, 
            "peak_mb": self.peak_memory,
            "increase_mb": final_memory - self.initial_memory,
            "peak_increase_mb": self.peak_memory - self.initial_memory,
            "gpu_allocated_mb": gpu_usage["allocated"],
            "gpu_reserved_mb": gpu_usage["reserved"],
            "gpu_max_allocated_mb": gpu_usage["max_allocated"]
        }


def test_memory_usage_single_inference(test_image_path):
    """Test memory usage for single inference."""
    print(f"\n🧠 Testing Memory Usage - Single Inference")
    print(f"Image: {Path(test_image_path).name}")
    
    monitor = MemoryMonitor()
    monitor.start_monitoring()
    
    print(f"Initial Memory: {monitor.initial_memory:.2f} MB")
    
    # Run inference
    result = inference_service.process_media(test_image_path, "image")
    monitor.update_peak()
    
    assert result is not None
    
    # Get final memory stats
    summary = monitor.get_summary()
    
    print(f"\n📊 Memory Usage Results:")
    print(f"  • Initial: {summary['initial_mb']:.2f} MB")
    print(f"  • Final: {summary['final_mb']:.2f} MB") 
    print(f"  • Peak: {summary['peak_mb']:.2f} MB")
    print(f"  • Memory Increase: {summary['increase_mb']:.2f} MB")
    print(f"  • Peak Increase: {summary['peak_increase_mb']:.2f} MB")
    
    if torch.cuda.is_available():
        print(f"\n🎮 GPU Memory Usage:")
        print(f"  • Allocated: {summary['gpu_allocated_mb']:.2f} MB")
        print(f"  • Reserved: {summary['gpu_reserved_mb']:.2f} MB")
        print(f"  • Max Allocated: {summary['gpu_max_allocated_mb']:.2f} MB")
    else:
        print(f"\n🎮 GPU: Not available")
    
    return summary


def test_memory_usage_different_sizes(test_image_path, large_test_image_path):
    """Test memory usage with different image sizes."""
    print(f"\n📏 Testing Memory Usage - Different Image Sizes")
    
    test_cases = [
        ("Small Image", test_image_path),
        ("Large Image", large_test_image_path)
    ]
    
    results = {}
    
    for size_name, image_path in test_cases:
        print(f"\n  Processing {size_name}...")
        
        monitor = MemoryMonitor()
        monitor.start_monitoring()
        
        # Run inference
        result = inference_service.process_media(image_path, "image")
        monitor.update_peak()
        
        assert result is not None
        
        summary = monitor.get_summary()
        results[size_name] = summary
        
        print(f"    ✅ Memory Increase: {summary['increase_mb']:.2f} MB")
        print(f"    ✅ Peak Usage: {summary['peak_mb']:.2f} MB")
        if torch.cuda.is_available():
            print(f"    ✅ GPU Usage: {summary['gpu_allocated_mb']:.2f} MB")
    
    print(f"\n📊 Size Comparison:")
    for size_name, summary in results.items():
        print(f"  • {size_name}:")
        print(f"    - Memory: {summary['increase_mb']:.2f} MB")
        print(f"    - Peak: {summary['peak_mb']:.2f} MB")
        if torch.cuda.is_available():
            print(f"    - GPU: {summary['gpu_allocated_mb']:.2f} MB")
    
    return results


def test_memory_leak_detection(test_image_path):
    """Test for memory leaks through repeated inference."""
    print(f"\n🔍 Testing Memory Leak Detection (5 runs)")
    
    memory_measurements = []
    gpu_measurements = []
    
    for i in range(5):
        print(f"  Run {i+1}/5...")
        
        monitor = MemoryMonitor()
        monitor.start_monitoring()
        
        # Run inference
        result = inference_service.process_media(test_image_path, "image")
        assert result is not None
        
        summary = monitor.get_summary()
        memory_measurements.append(summary['increase_mb'])
        gpu_measurements.append(summary['gpu_allocated_mb'])
        
        print(f"    ✅ Memory: {summary['increase_mb']:.2f} MB")
        if torch.cuda.is_available():
            print(f"    ✅ GPU: {summary['gpu_allocated_mb']:.2f} MB")
        
        # Force cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Small delay
        time.sleep(1)
    
    # Analyze for leaks (NO LIMITS - just report)
    avg_memory = sum(memory_measurements) / len(memory_measurements)
    memory_trend = memory_measurements[-1] - memory_measurements[0]
    
    print(f"\n🔬 Memory Analysis (No Limits - Real Usage):")
    print(f"  • Memory measurements: {[f'{m:.1f}' for m in memory_measurements]} MB")
    print(f"  • Average memory: {avg_memory:.2f} MB")
    print(f"  • Memory trend (last - first): {memory_trend:.2f} MB")
    
    if torch.cuda.is_available():
        avg_gpu = sum(gpu_measurements) / len(gpu_measurements)
        gpu_trend = gpu_measurements[-1] - gpu_measurements[0]
        print(f"  • GPU measurements: {[f'{g:.1f}' for g in gpu_measurements]} MB")
        print(f"  • Average GPU: {avg_gpu:.2f} MB")
        print(f"  • GPU trend: {gpu_trend:.2f} MB")
    
    # Just report trend, no thresholds
    if memory_trend > 0:
        print(f"  📈 Memory trending up: +{memory_trend:.2f} MB over 5 runs")
    elif memory_trend < 0:
        print(f"  📉 Memory trending down: {memory_trend:.2f} MB over 5 runs")
    else:
        print(f"  ➡️  Memory stable across runs")
    
    return {
        "measurements": memory_measurements,
        "average": avg_memory,
        "trend": memory_trend,
        "gpu_measurements": gpu_measurements if torch.cuda.is_available() else []
    }


def test_system_memory_info():
    """Display system memory information."""
    print(f"\n💻 System Memory Information")
    
    # System memory
    memory = psutil.virtual_memory()
    print(f"  • Total RAM: {memory.total / 1024**3:.2f} GB")
    print(f"  • Available RAM: {memory.available / 1024**3:.2f} GB")
    print(f"  • Used RAM: {memory.used / 1024**3:.2f} GB")
    print(f"  • Memory Usage: {memory.percent:.1f}%")
    
    # GPU memory
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"\n🎮 GPU Information:")
        print(f"  • GPU Count: {gpu_count}")
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            total_memory = props.total_memory / 1024**3
            print(f"  • GPU {i}: {props.name}, {total_memory:.2f} GB")
    else:
        print(f"\n🎮 GPU: CUDA not available")


if __name__ == "__main__":
    # Test với demo images
    demo_dir = Path("assets/demo")
    
    print("🧠 Memory Usage Testing Started")
    print("=" * 50)
    
    if demo_dir.exists():
        demo_images = list(demo_dir.glob("*.png")) + list(demo_dir.glob("*.jpg"))
        if demo_images:
            test_img = str(demo_images[0])
            large_img = str(demo_images[1]) if len(demo_images) > 1 else test_img
            
            try:
                # Show system info first
                test_system_memory_info()
                
                print(f"\n⚠️  Memory tests require model loading (slow)...")
                print(f"   Running basic memory measurement...")
                
                # Just run one basic test
                summary = test_memory_usage_single_inference(test_img)
                
                print(f"\n📊 Quick Memory Summary:")
                print(f"   • Memory increase: {summary['increase_mb']:.2f} MB")
                print(f"   • Peak memory: {summary['peak_mb']:.2f} MB")
                if torch.cuda.is_available():
                    print(f"   • GPU memory: {summary['gpu_allocated_mb']:.2f} MB")
                
                print(f"\n✅ Memory test completed!")
                print(f"\nℹ️  For full memory testing, uncomment other tests in this file")
                
            except Exception as e:
                print(f"\n❌ Memory test failed: {e}")
                print(f"   This is expected if model files are not available")
        else:
            print("❌ No demo images found in assets/demo/")
            print("   Memory tests require demo images to run")
    else:
        print("❌ Demo directory not found: assets/demo/")
        print("   Memory tests require demo images")
    
    print(f"\nℹ️  Note: Memory measurements show REAL usage with NO LIMITS")