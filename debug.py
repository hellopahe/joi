_DEBUG = False

def set_debug(enabled: bool):
    global _DEBUG
    _DEBUG = enabled

def is_debug():
    return _DEBUG

def log(tag: str, msg: str):
    if _DEBUG:
        print(f"[{tag}] {msg}")

