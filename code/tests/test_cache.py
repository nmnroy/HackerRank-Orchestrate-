import pytest
import tempfile
from pathlib import Path
from code.pipeline.cache import VisionCache
from code.models import VisionReport

@pytest.fixture
def temp_cache_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)

@pytest.fixture
def sample_image_path(tmp_path):
    img = tmp_path / "test_img.jpg"
    img.write_bytes(b"fake image bytes")
    return img

def test_cache_miss_then_hit(temp_cache_dir, sample_image_path):
    cache = VisionCache(temp_cache_dir)
    
    # First get should be miss
    assert cache.get(sample_image_path, "car", None) is None
    
    report = VisionReport(
        image_id="test_img",
        image_path=str(sample_image_path),
        objects_detected=["car"],
        confidence=0.9
    )
    
    cache.set(sample_image_path, "car", None, report)
    
    # Second get should be hit
    cached_report = cache.get(sample_image_path, "car", None)
    assert cached_report is not None
    assert cached_report.objects_detected == ["car"]

def test_cache_key_changes_with_different_claim_object(temp_cache_dir, sample_image_path):
    cache = VisionCache(temp_cache_dir)
    
    report1 = VisionReport(
        image_id="test_img",
        image_path=str(sample_image_path),
        objects_detected=["car"],
        confidence=0.9
    )
    
    cache.set(sample_image_path, "car", None, report1)
    
    # Different claim object, should be miss
    assert cache.get(sample_image_path, "laptop", None) is None

def test_corrupted_cache_entry_treated_as_miss(temp_cache_dir, sample_image_path):
    cache = VisionCache(temp_cache_dir)
    
    # Set a valid entry to generate the key
    report = VisionReport(
        image_id="test_img",
        image_path=str(sample_image_path),
        objects_detected=["car"],
        confidence=0.9
    )
    cache.set(sample_image_path, "car", None, report)
    
    # Corrupt the cache file
    key = cache._compute_key(sample_image_path, "car", None)
    cache_file = temp_cache_dir / f"{key}.json"
    cache_file.write_text("invalid json")
    
    # Should treat as miss and return None
    assert cache.get(sample_image_path, "car", None) is None
    
    # Should have deleted the corrupted file
    assert not cache_file.exists()
