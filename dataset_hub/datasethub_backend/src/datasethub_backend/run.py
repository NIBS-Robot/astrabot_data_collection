#!/usr/bin/env python3
"""
Simple script to run the FastAPI application with uvicorn.
This can be used as an alternative to running main.py directly.
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "datasethub_backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
