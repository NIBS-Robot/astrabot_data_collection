from sqlmodel import SQLModel, Session, create_engine
from typing import Annotated
from fastapi import Depends
import os

# SQLite database URL
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")

# Create engine
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)


def create_db_and_tables():
    """Create database tables."""
    SQLModel.metadata.create_all(engine)


def get_session():
    """Database session dependency."""
    with Session(engine) as session:
        yield session


# Type alias for session dependency
SessionDep = Annotated[Session, Depends(get_session)]
