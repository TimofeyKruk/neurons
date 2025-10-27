# Frontend - Logo Detection UI

Streamlit web interface for uploading videos and visualizing logo detection results.

## Quick Start

### Docker
```bash
docker build -t logo-detection-frontend .
docker run -p 8501:8501 -e API_BASE_URL=http://backend:8000 logo-detection-frontend
```

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Set backend URL
export API_BASE_URL=http://localhost:8000

# Run application
streamlit run app.py
```

Access application at http://localhost:8501

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `API_BASE_URL` | `http://localhost:8000` | Backend API URL |
| `STREAMLIT_SERVER_PORT` | `8501` | Frontend port |
| `STREAMLIT_SERVER_ADDRESS` | `0.0.0.0` | Server address |

## Features

- Upload logo images (JPG, PNG) and videos (MP4)
- Real-time processing status with progress bar
- Download annotated videos with bounding boxes
- Detection statistics display
- Backend health monitoring

## User Flow

1. Upload logo image and video file
2. Submit processing job
3. Monitor progress (polls every 3 seconds)
4. View and download annotated video

## Video Processing

The frontend:
- Sends files to backend API
- Polls for job completion
- Retrieves detection coordinates
- Draws green bounding boxes on frames
- Generates downloadable MP4

Bounding box settings in `app/config.py`:
```python
bbox_color: tuple = (20, 240, 50)  # BGR: Green
bbox_thickness: int = 3
poll_interval: float = 3.0  # seconds
```

