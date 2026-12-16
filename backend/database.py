from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from backend.config import settings
from backend.models import Base, User
from backend.security import hash_password


connect_args = (
    {"check_same_thread": False}
    if settings.DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()

    try:
        accounts = [
            {
                "username": "doctor",
                "password": settings.DOCTOR_PASSWORD,
                "role": "doctor"
            },
            {
                "username": "ta_admin",
                "password": settings.TA_ADMIN_PASSWORD,
                "role": "ta"
            }
        ]

        for account in accounts:
            password = account["password"]

            if not password:
                continue

            user = db.query(User).filter(
                User.username == account["username"]
            ).first()

            if user:
                user.password_hash = hash_password(password)
                user.role = account["role"]

            else:
                new_user = User(
                    username=account["username"],
                    password_hash=hash_password(password),
                    role=account["role"]
                )
                db.add(new_user)

        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()