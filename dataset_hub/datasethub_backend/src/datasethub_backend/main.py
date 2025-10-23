from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from contextlib import asynccontextmanager
import uvicorn
from .routers import dataset_router, files_router
from .auth.router import auth_router
from .branches.router import branches_router
from .repos.router import repos_router
from .inspection import inspection_router
from .repo_inspection import repo_inspection_router
from .performance_middleware import PerformanceMiddleware, get_metrics


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("[STARTUP] DatasetHub backend starting (database-free, SSO-only)")
    yield
    # Shutdown - cleanup all resources
    print("[SHUTDOWN] Cleaning up resources...")

    # Cleanup storage connections
    from .config import _lakefs_instance, _storage_instance

    if _lakefs_instance:
        _lakefs_instance.close()

    if _storage_instance:
        await _storage_instance.close()

    # Shutdown process pools to avoid semaphore leaks
    from .inspection.job_manager import job_manager

    job_manager.shutdown()

    print("[SHUTDOWN] Cleanup complete")


class LakeFSCleanupMiddleware(BaseHTTPMiddleware):
    """Middleware to cleanup idle LakeFS connections after requests."""

    async def dispatch(self, request, call_next):
        response = await call_next(request)
        # Cleanup idle connections after request completes
        try:
            from .config import _lakefs_instance

            if _lakefs_instance:
                _lakefs_instance.cleanup_idle_connections()
        except Exception:
            pass  # Don't fail the request if cleanup fails
        return response


app = FastAPI(
    title="Data Label Backend API",
    description="FastAPI backend for data labeling operations",
    version="0.1.0",
    docs_url="/docs",  # Swagger UI endpoint
    redoc_url="/redoc",  # ReDoc endpoint
    lifespan=lifespan,
)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add LakeFS cleanup middleware (before performance middleware to ensure cleanup happens)
app.add_middleware(LakeFSCleanupMiddleware)

# Add performance monitoring middleware
app.add_middleware(PerformanceMiddleware)

# Include routers
app.include_router(auth_router)
app.include_router(dataset_router)
app.include_router(files_router)
app.include_router(branches_router)
app.include_router(repos_router)
app.include_router(inspection_router)
app.include_router(repo_inspection_router)


@app.get("/")
async def root():
    """Root endpoint that redirects to the API documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "message": "Data Label Backend is running"}


@app.get("/performance")
async def performance_stats():
    """Get performance metrics for all endpoints."""
    metrics = get_metrics()
    return {
        "endpoints": metrics.get_stats(),
        "summary": {
            "total_requests": sum(metrics.request_counts.values()),
            "total_errors": sum(metrics.error_counts.values()),
        },
    }


@app.post("/performance/reset")
async def reset_performance_stats():
    """Reset performance metrics."""
    metrics = get_metrics()
    metrics.reset()
    return {"status": "success", "message": "Performance metrics reset"}


def main():
    """Run the FastAPI application with uvicorn."""
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")


if __name__ == "__main__":
    main()
