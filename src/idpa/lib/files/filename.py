from idpa.lib.datetime import timestamp


def filename(prefix: str, extension: str) -> str:
    clean_extension = extension.strip(".")
    return f"{prefix}_{timestamp()}.{clean_extension}"
