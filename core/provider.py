from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.app import Application

class ServiceProvider(ABC):
    def __init__(self, app: "Application"):
        self.app = app

    @abstractmethod
    def register(self):
        """Register bindings in the container."""
        pass

    def boot(self):
        """Optional post-registration hook."""
        pass