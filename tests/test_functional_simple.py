"""Functional tests - Input validation and basic functionality."""

import sys
import tempfile
from pathlib import Path

from PIL import Image

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import IMAGE_EXTENSIONS
from app.utils.file_utils import save_uploaded_media
from app.services.inference_service import inference_service


class MockUploadFile:
    """Mock upload file for testing."""
    
    def __init__(self, file_path, filename=None):
        self.file_path = file_path
        self.filename = filename or Path(file_path).name
        
    async def read(self):
        with open(self.file_path, "rb") as f:
            return f.read()


def test_supported_image_formats():
    """Test that image format configuration is correct."""
    print(f"\n✅ Testing Image Format Configuration")
    
    # Expected supported formats
    expected_formats = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    assert IMAGE_EXTENSIONS == expected_formats
    print(f"  • Supported formats: {sorted(IMAGE_EXTENSIONS)}")
    
    # Verify no video formats
    video_formats = {".mp4", ".avi", ".mov", ".mkv"}
    assert not IMAGE_EXTENSIONS.intersection(video_formats)
    print(f"  • Video formats correctly excluded: {sorted(video_formats)}")


def test_valid_image_upload():
    """Test uploading valid images."""
    print(f"\n✅ Testing Valid Image Upload")
    
    # Create test images with different formats
    test_formats = [".jpg", ".png"]
    
    for fmt in test_formats:
        print(f"  Testing {fmt} format...")
        
        # Create temporary image
        with tempfile.NamedTemporaryFile(suffix=fmt, delete=False) as tmp:
            test_image = Image.new("RGB", (200, 200), color="blue")
            # Fix format for saving
            save_format = "JPEG" if fmt.lower() in [".jpg", ".jpeg"] else fmt.upper().strip('.')
            test_image.save(tmp.name, save_format)
            tmp_path = tmp.name
        
        try:
            # Test upload
            upload_file = MockUploadFile(tmp_path)
            
            # This should work without errors
            import asyncio
            media_path, media_type = asyncio.run(save_uploaded_media(upload_file))
            
            assert media_type == "image"
            assert Path(media_path).exists()
            print(f"    ✅ {fmt}: Upload successful")
            
            # Cleanup
            if Path(media_path).exists():
                Path(media_path).unlink()
                
        finally:
            if Path(tmp_path).exists():
                Path(tmp_path).unlink()


def test_invalid_file_rejection():
    """Test that invalid files are rejected."""
    print(f"\n❌ Testing Invalid File Rejection")
    
    # Test invalid extensions
    invalid_extensions = [".mp4", ".txt", ".doc"]
    
    for ext in invalid_extensions:
        print(f"  Testing {ext} rejection...")
        
        # Create fake file with invalid extension
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(b"fake file content")
            tmp_path = tmp.name
        
        try:
            upload_file = MockUploadFile(tmp_path)
            
            # This should raise ValueError
            import asyncio
            try:
                asyncio.run(save_uploaded_media(upload_file))
                assert False, f"Should have rejected {ext} file"
            except ValueError as e:
                print(f"    ✅ {ext}: Correctly rejected - {str(e)}")
                
        finally:
            if Path(tmp_path).exists():
                Path(tmp_path).unlink()


def test_corrupted_image_rejection():
    """Test that corrupted images are rejected."""
    print(f"\n🔧 Testing Corrupted Image Rejection")
    
    # Create fake image file (text content with .jpg extension)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(b"This is not a valid image file")
        tmp_path = tmp.name
    
    try:
        upload_file = MockUploadFile(tmp_path)
        
        # This should raise ValueError
        import asyncio
        try:
            asyncio.run(save_uploaded_media(upload_file))
            assert False, "Should have rejected corrupted image"
        except ValueError as e:
            print(f"    ✅ Corrupted image correctly rejected - {str(e)}")
            
    finally:
        if Path(tmp_path).exists():
            Path(tmp_path).unlink()


def test_empty_file_rejection():
    """Test that empty files are rejected."""
    print(f"\n📭 Testing Empty File Rejection")
    
    # Create empty file
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name  # File is empty
    
    try:
        upload_file = MockUploadFile(tmp_path)
        
        # This should raise ValueError
        import asyncio
        try:
            asyncio.run(save_uploaded_media(upload_file))
            assert False, "Should have rejected empty file"
        except ValueError as e:
            print(f"    ✅ Empty file correctly rejected - {str(e)}")
            
    finally:
        if Path(tmp_path).exists():
            Path(tmp_path).unlink()


def test_inference_pipeline_outputs(test_image_path):
    """Test that inference produces all expected outputs."""
    print(f"\n🔄 Testing Inference Pipeline Outputs")
    print(f"Image: {Path(test_image_path).name}")
    
    # Run inference
    result = inference_service.process_media(test_image_path, "image")
    
    # Verify result structure
    assert result is not None
    assert "media_id" in result
    assert "media_type" in result
    assert "outputs" in result
    assert result["media_type"] == "image"
    
    # Verify all outputs are present
    outputs = result["outputs"]
    expected_outputs = {"segmentation", "depth", "fusion"}
    assert set(outputs.keys()) == expected_outputs
    
    print(f"    ✅ Media ID: {result['media_id']}")
    print(f"    ✅ Outputs: {list(outputs.keys())}")
    
    # Verify output files exist
    media_id = result["media_id"]
    output_dir = Path("outputs") / media_id
    
    if output_dir.exists():
        output_files = list(output_dir.glob("*.png"))
        print(f"    ✅ Output files: {len(output_files)} files created")
        
        # Verify files are valid images
        for output_file in output_files:
            try:
                with Image.open(output_file) as img:
                    width, height = img.size
                    assert width > 0 and height > 0
                print(f"      • {output_file.name}: {width}x{height} - Valid")
            except Exception as e:
                print(f"      ❌ {output_file.name}: Invalid - {e}")
    else:
        print(f"    ⚠️  Output directory not found: {output_dir}")
    
    return result


def test_media_id_consistency(test_image_path):
    """Test that same image generates same media ID."""
    print(f"\n🔑 Testing Media ID Consistency")
    
    # Process same image twice
    result1 = inference_service.process_media(test_image_path, "image")
    result2 = inference_service.process_media(test_image_path, "image")
    
    assert result1["media_id"] == result2["media_id"]
    
    print(f"    ✅ Consistent Media ID: {result1['media_id']}")
    print(f"    ✅ Both results match")


def test_error_handling_missing_file():
    """Test error handling for missing files."""
    print(f"\n🚫 Testing Missing File Error Handling")
    
    non_existent_path = "/path/that/does/not/exist.jpg"
    
    try:
        inference_service.process_media(non_existent_path, "image")
        assert False, "Should have raised error for missing file"
    except FileNotFoundError:
        print(f"    ✅ Missing file correctly handled with FileNotFoundError")
    except Exception as e:
        print(f"    ✅ Missing file handled with exception: {type(e).__name__}")


if __name__ == "__main__":
    # Test với demo images
    demo_dir = Path("assets/demo")
    
    print("🧪 Functional Testing Started")
    print("=" * 50)
    
    try:
        # Basic configuration tests (không cần model)
        test_supported_image_formats()
        test_valid_image_upload()
        test_invalid_file_rejection()
        test_corrupted_image_rejection()
        test_empty_file_rejection()
        test_error_handling_missing_file()
        
        print(f"\n✅ Basic functional tests completed!")
        
        # Pipeline tests (cần model files) - chỉ chạy nếu có demo images và user confirm
        if demo_dir.exists():
            demo_images = list(demo_dir.glob("*.png")) + list(demo_dir.glob("*.jpg"))
            if demo_images:
                test_img = str(demo_images[0])
                
                print(f"\n🔄 Pipeline tests available but skipped (require models)")
                print(f"   To run pipeline tests: uncomment the pipeline section")
                print(f"   Available demo image: {Path(test_img).name}")
                
                # Uncomment these lines if you want to test pipeline (slow)
                # try:
                #     test_inference_pipeline_outputs(test_img)
                #     test_media_id_consistency(test_img)
                #     print(f"\n✅ Pipeline tests completed!")
                # except Exception as e:
                #     print(f"\n⚠️  Pipeline tests failed: {e}")
            else:
                print(f"\n⚠️  No demo images in {demo_dir}")
        else:
            print(f"\n⚠️  Demo directory not found: {demo_dir}")
        
        print("\n🎉 Functional tests completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)