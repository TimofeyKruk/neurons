# Logo Detection Service

A video processing service that detects logos in videos using computer vision. Built with FastAPI backend and Streamlit frontend.

## Overview

This service allows you to:
- Upload a logo image and a video file
- Automatically detect the logo in video frames
- Download annotated videos with bounding boxes around detected logos

**Technology Stack:**
- **Backend**: FastAPI, OpenCV, SIFT/AKAZE feature matching
- **Frontend**: Streamlit
- **Deployment**: Docker, docker-compose

## 🌱 Quick Start with Docker 🌱

**Prerequisites**: Docker Desktop must be installed and running. [Download Docker Desktop](https://www.docker.com/products/docker-desktop/)

The fastest way to get started:

```bash
# Start both backend and frontend
docker-compose up --build

# Access the application
# Frontend: http://localhost:8501
# Backend API: http://localhost:8000
# API Documentation: http://localhost:8000/docs
```
Frontend: http://localhost:8501  
Backend API: http://localhost:8000  


Stop the services:
```bash
docker-compose down
```

## Architecture

```
┌─────────────────┐         ┌──────────────────┐
│  Streamlit UI   │ ──────► │   FastAPI        │
│  (Port 8501)    │  HTTP   │   (Port 8000)    │
└─────────────────┘         └──────────────────┘
                                      │
                            ┌─────────▼─────────┐
                            │  Video Processor  │
                            │  - SIFT/AKAZE     │
                            │  - Feature Match  │
                            │  - Homography     │
                            └───────────────────┘
```

**Processing Flow:**
1. User uploads logo + video via Streamlit UI
2. Frontend sends files to backend API
3. Backend creates a job and processes asynchronously
4. Frontend polls for job status
5. Once complete, frontend retrieves detection results
6. Frontend draws bounding boxes on video
7. User downloads annotated video

## Local Development

### Prerequisites
- Python 3.10+
- OpenCV system dependencies (for local development)

### Backend Development

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# Or
python run.py

# Backend will be available at http://localhost:8000
# API docs at http://localhost:8000/docs
```

### Frontend Development

```bash
cd frontend

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set backend URL
export API_BASE_URL=http://localhost:8000

# Run frontend
streamlit run app.py

# Frontend will be available at http://localhost:8501
```

See [backend/README.md](backend/README.md) and [frontend/README.md](frontend/README.md) for detailed documentation.

## Configuration

### Environment Variables

**Backend:**
- `HOST`: Server host (default: `0.0.0.0`)
- `PORT`: Server port (default: `8000`)
- `MAX_WORKERS`: Concurrent processing workers (default: `5`)
- `DEBUG`: Debug mode (default: `False`)

**Frontend:**
- `API_BASE_URL`: Backend API URL (default: `http://localhost:8000`)

### docker-compose.yml

Modify `docker-compose.yml` to change:
- Port mappings
- Worker count
- Environment variables
- Volume mounts

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/v1/process` | POST | Submit processing job |
| `/api/v1/status/{job_id}` | GET | Check job status |
| `/api/v1/result/{job_id}` | GET | Get processing result |
| `/api/v1/stats` | GET | Get system statistics |

Full API documentation: http://localhost:8000/docs
