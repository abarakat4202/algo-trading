from typing import Any
from core.app import Application

# Use a function to defer the import
def _app(key: str = None) -> Application|Any:
    """Helper to access the app or a service."""
    from core.bootstrap import GLOBAL_APP
    if key:
        return GLOBAL_APP.make(key)
    return GLOBAL_APP

app = _app()
__all__ = ['app', 'Application']