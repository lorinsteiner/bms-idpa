from datetime import datetime, timezone
from idpa.lib.datetime import timestamp

def file_name(prefix: str, extension: str):
    return f"{prefix}_{timestamp()}.{extension}"