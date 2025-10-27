# Backend - Logo Detection API

FastAPI service for detecting logos in videos using SIFT and AKAZE feature matching.

## Quick Start

### Docker
```bash
docker build -t logo-detection-backend .
docker run -p 8000:8000 logo-detection-backend
```

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# Or
python run.py
```

Access API documentation at http://localhost:8000/docs

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/v1/process` | POST | Submit video processing job |
| `/api/v1/status/{job_id}` | GET | Check job status |
| `/api/v1/result/{job_id}` | GET | Get detection results |
| `/api/v1/stats` | GET | System statistics |

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `8000` | Server port |
| `MAX_WORKERS` | `5` | Concurrent processing workers |
| `DEBUG` | `True` | Debug mode |


## Detection Algorithm

1. **Feature Detection**: SIFT + AKAZE
2. **Feature Matching**: FLANN (SIFT) + BFMatcher (AKAZE)
3. **Homography**: USAC_MAGSAC with 15 minimum matches
4. **Output**: 4-point polygon coordinates per frame