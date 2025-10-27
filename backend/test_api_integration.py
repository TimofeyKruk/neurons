"""
Simple script to test the API endpoints.
"""

import requests
import time
from pathlib import Path

BASE_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint."""
    print("\n1. Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    assert response.status_code == 200
    print("   ✅ Health check passed")


def test_submit_job(logo_path: str, video_path: str):
    """Test job submission."""
    print("\n2. Testing job submission...")
    
    if not Path(logo_path).exists():
        print(f"   ❌ Logo file not found: {logo_path}")
        return None
    
    if not Path(video_path).exists():
        print(f"   ❌ Video file not found: {video_path}")
        return None
    
    files = {
        'logo': open(logo_path, 'rb'),
        'video': open(video_path, 'rb')
    }
    
    response = requests.post(f"{BASE_URL}/api/v1/process", files=files)
    print(f"   Status: {response.status_code}")
    
    if response.status_code == 202:
        result = response.json()
        print(f"   Job ID: {result['job_id']}")
        print(f"   Status: {result['status']}")
        print("   ✅ Job submitted successfully")
        return result['job_id']
    else:
        print(f"   ❌ Failed: {response.json()}")
        return None


def test_job_status(job_id: str):
    """Test job status checking."""
    print(f"\n3. Testing job status (Job ID: {job_id})...")
    
    max_attempts = 120
    for attempt in range(max_attempts):
        response = requests.get(f"{BASE_URL}/api/v1/status/{job_id}")
        
        if response.status_code == 200:
            result = response.json()
            status = result['status']
            progress = result['progress']
            message = result['message']
            
            print(f"   [{attempt+1}] Status: {status}, Progress: {progress}%, Message: {message}")
            
            if status == "completed":
                print("   ✅ Job completed successfully")
                return True
            elif status == "failed":
                print(f"   ❌ Job failed: {result.get('error', 'Unknown error')}")
                return False
            
            time.sleep(3)
        else:
            print(f"   ❌ Status check failed: {response.status_code}")
            return False
    
    print("   ⚠️ Job still processing after timeout")
    return False


def test_job_result(job_id: str):
    """Test getting job results."""
    print(f"\n4. Testing job result (Job ID: {job_id})...")
    
    response = requests.get(f"{BASE_URL}/api/v1/result/{job_id}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"   Status: {result['status']}")
        print(f"   Video Info: {result['video_info']}")
        print(f"   Frames with detections: {len(result['frame_detections'])}")
        print(f"   Detection Summary: {result['detection_summary']}")
        print("   ✅ Result retrieved successfully")
        return True
    else:
        print(f"   ❌ Failed to get result: {response.status_code}")
        return False


def test_stats():
    """Test statistics endpoint."""
    print("\n5. Testing statistics endpoint...")
    response = requests.get(f"{BASE_URL}/api/v1/stats")
    
    if response.status_code == 200:
        result = response.json()
        print(f"   Stats: {result}")
        print("   ✅ Statistics retrieved successfully")
        return True
    else:
        print(f"   ❌ Failed to get stats: {response.status_code}")
        return False


def main():
    """Run all tests."""
    print("=" * 80)
    print("API Testing Script")
    print("=" * 80)
    
    # Test health
    try:
        test_health()
    except Exception as e:
        print(f"   ❌ Health check failed: {e}")
        print("\n⚠️ Make sure the backend is running:")
        print("   cd backend && python run.py")
        return
    
    # Test stats
    test_stats()
    
    # You need to provide actual file paths here
    logo_path = "../video_examples/neurons_logo.jpg"  # Adjust path
    video_path = "../video_examples/Video_2.mp4"  # Adjust path
    
    print("\n" + "=" * 80)
    print("To test job submission, provide valid file paths:")
    print(f"  Logo: {logo_path}")
    print(f"  Video: {video_path}")
    print("=" * 80)
    
    # Test job submission
    job_id = test_submit_job(logo_path, video_path)
    
    if job_id:
        # Test status checking
        if test_job_status(job_id):
            # Test result retrieval
            test_job_result(job_id)
    
    print("\n" + "=" * 80)
    print("Testing Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()

