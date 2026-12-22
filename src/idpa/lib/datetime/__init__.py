from datetime import UTC, datetime


def timestamp():
    return datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S-%f")
