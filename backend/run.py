"""
Simple script to run the FastAPI backend server.
"""

import uvicorn
from app import settings

if __name__ == "__main__":
    print("=" * 80)
    print(f"Starting {settings.api_title} v{settings.api_version}")
    print(f"Server: http://{settings.host}:{settings.port}")
    print(f"API Docs: http://{settings.host}:{settings.port}/docs")
    print(f"Max Workers: {settings.max_workers}")
    print("=" * 80)
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info"
    )

