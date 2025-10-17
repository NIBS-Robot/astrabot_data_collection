from sqlmodel import SQLModel, Session, create_engine
from typing import Annotated
from fastapi import Depends
from sqlalchemy import inspect, text
import os

# SQLite database URL
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")

# Create engine
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)


def migrate_database():
    inspector = inspect(engine)

    if not inspector.has_table("users"):
        print("[DB] Users table does not exist, will create new schema")
        return False

    columns = [col["name"] for col in inspector.get_columns("users")]
    if "hashed_password" in columns:
        print("[DB] Detected old schema with hashed_password column")
        print(
            "[DB] Migrating to new SSO-only schema (dropping and recreating users table)"
        )

        with engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS users"))

        # Users will be recreated on first SSO login,
        # so we don't really need to migrate user data
        print("[DB] Old users table dropped successfully")
        return True

    print("[DB] Schema is up to date")
    return False


def create_db_and_tables():
    migrate_database()
    SQLModel.metadata.create_all(engine)
    print("[DB] Database tables created/updated successfully")


def get_session():
    """Database session dependency."""
    with Session(engine) as session:
        yield session


# Type alias for session dependency
SessionDep = Annotated[Session, Depends(get_session)]
