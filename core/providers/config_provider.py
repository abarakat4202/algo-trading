from core.provider import ServiceProvider
from core.config import Config

class ConfigServiceProvider(ServiceProvider):
    def register(self):
        # You can preload defaults or load from a file here
        def _make_config():
            cfg = Config({
                "app": {"name": "TradingApp", "env": "development", "debug": True},
                "database": {"host": "localhost", "port": 3306},
            })
            cfg.load_config(self.app.config_path)
            self.app.config = cfg
            return cfg

        self.app.bind("config", _make_config)

    def boot(self):
        config = self.app.make("config")
        if config.get("app.debug"):
            print(f"✅ ConfigServiceProvider booted — {config.get('app.name')} ({config.get('app.env')})")
