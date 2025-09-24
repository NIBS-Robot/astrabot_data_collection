from fastapi import HTTPException, status, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from .utils import verify_token
from .database import user_db
from .models import User
from ..database import SessionDep


security = HTTPBearer(auto_error=False)


async def get_current_user_optional(
    session: SessionDep, credentials: HTTPAuthorizationCredentials = Depends(security)
) -> User | None:
    """Get current user from JWT token, return None if no token or invalid."""
    if not credentials:
        return None

    try:
        token_data = verify_token(credentials.credentials)
        db_user = user_db.get_user_by_email(session, token_data.email)
        if db_user is None:
            return None

        user = User(
            id=db_user.id,
            email=db_user.email,
            username=db_user.username,
            full_name=db_user.full_name,
            is_active=db_user.is_active,
            created_at=db_user.created_at,
        )
        return user
    except HTTPException:
        return None


async def require_auth(
    session: SessionDep, credentials: HTTPAuthorizationCredentials = Depends(security)
) -> User:
    """Require authentication, raise 401 if not authenticated."""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        token_data = verify_token(credentials.credentials)
        db_user = user_db.get_user_by_email(session, token_data.email)
        if db_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found"
            )

        user = User(
            id=db_user.id,
            email=db_user.email,
            username=db_user.username,
            full_name=db_user.full_name,
            is_active=db_user.is_active,
            created_at=db_user.created_at,
        )
        return user
    except HTTPException as e:
        if e.status_code == status.HTTP_401_UNAUTHORIZED:
            raise e
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token"
        )
