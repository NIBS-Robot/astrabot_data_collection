from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
from .routers import dataset_router, files_router
from .auth.router import auth_router
from .database import create_db_and_tables
from .branches.router import branches_router
from .repos.router import repos_router
from .inspection import inspection_router
from .repo_inspection import repo_inspection_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    create_db_and_tables()
    yield
    # Shutdown (if needed)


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


def main():
    """Run the FastAPI application with uvicorn."""
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")


if __name__ == "__main__":
    main()
