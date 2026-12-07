from __future__ import annotations

import time

from sqlalchemy.exc import OperationalError

from .db import Base, engine
from .services import initialize_defaults


def initialize_database(retries: int = 30, delay: float = 2.0) -> None:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            Base.metadata.create_all(bind=engine)
            initialize_defaults()
            print("База данных инициализирована.")
            return
        except OperationalError as exc:
            last_error = exc
            print(f"Ожидание PostgreSQL: попытка {attempt}/{retries}...")
            time.sleep(delay)
    raise RuntimeError("Не удалось подключиться к PostgreSQL.") from last_error


if __name__ == "__main__":
    initialize_database()
