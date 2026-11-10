
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlmodel import Session

# backend/.env
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

if not ENV_PATH.is_file():
    raise FileNotFoundError(
        f"Environment file not found: {ENV_PATH}"
    )

load_dotenv(dotenv_path=ENV_PATH, override=True)

required_variables = [
    "DB_HOST",
    "DB_PORT",
    "DB_NAME",
    "DB_USER",
    "DB_PASSWORD",
]

missing = [
    name for name in required_variables
    if not os.getenv(name)
]

if missing:
    raise RuntimeError(
        f"Missing environment variables: {missing}"
    )

DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=os.environ["DB_USER"],
    password=os.environ["DB_PASSWORD"],
    host=os.environ["DB_HOST"],
    port=int(os.environ["DB_PORT"]),
    database=os.environ["DB_NAME"],
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)

def get_session():
    with Session(engine) as session:
        yield session
