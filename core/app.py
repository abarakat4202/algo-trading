from typing import Optional, Type
from core.container import Container
from typing import TYPE_CHECKING
from typing import Dict, Any

if TYPE_CHECKING:
    from core.provider import ServiceProvider

class Application(Container):
    """Main Application container managing service providers."""

    def __init__(self, config_path: str = "config.yaml"):
        super().__init__()
        self.providers = []
        self.booted = False
        self.config_path = config_path
        self.config = None

    def register_provider(self, provider_cls: Type["ServiceProvider"]):
        provider = provider_cls(self)
        provider.register()
        self.providers.append(provider)
        if self.booted:
            provider.boot()

    def boot(self, config_path: Optional[str] = None):
        if config_path:
            self.config_path = config_path

        for provider in self.providers:
            provider.boot()
        self.booted = True
