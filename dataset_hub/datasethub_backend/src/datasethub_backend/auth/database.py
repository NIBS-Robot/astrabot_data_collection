from sqlmodel import Session, select
from typing import Optional
from datetime import datetime, timezone
from .models import User, UserCreate
from .utils import get_password_hash
from .db_models import UserDB


class SQLUserDB:
    """SQLAlchemy-based user database."""

    def create_user(self, session: Session, user_create: UserCreate) -> User:
        """Create a new user."""
        # Check if user already exists
        existing_user = session.exec(
            select(UserDB).where(UserDB.email == user_create.email)
        ).first()
        if existing_user:
            raise ValueError("User with this email already exists")

        existing_username = session.exec(
            select(UserDB).where(UserDB.username == user_create.username)
        ).first()
        if existing_username:
            raise ValueError("User with this username already exists")

        hashed_password = get_password_hash(user_create.password)

        db_user = UserDB(
            email=user_create.email,
            username=user_create.username,
            full_name=user_create.full_name,
            hashed_password=hashed_password,
            is_active=True,
            created_at=datetime.now(timezone.utc),
        )

        session.add(db_user)
        session.commit()
        session.refresh(db_user)

        # Return User model without hashed password
        return User(
            id=db_user.id,
            email=db_user.email,
            username=db_user.username,
            full_name=db_user.full_name,
            is_active=db_user.is_active,
            created_at=db_user.created_at,
        )

    def get_user_by_email(self, session: Session, email: str) -> Optional[UserDB]:
        """Get user by email including hashed password."""
        return session.exec(select(UserDB).where(UserDB.email == email)).first()

    def get_user_by_id(self, session: Session, user_id: str) -> Optional[User]:
        """Get user by ID."""
        db_user = session.exec(select(UserDB).where(UserDB.id == user_id)).first()
        if db_user:
            return User(
                id=db_user.id,
                email=db_user.email,
                username=db_user.username,
                full_name=db_user.full_name,
                is_active=db_user.is_active,
                created_at=db_user.created_at,
            )
        return None


# Global instance
user_db = SQLUserDB()
