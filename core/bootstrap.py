import os
from core.app import Application
from core.providers.app_provider import AppServiceProvider
from core.providers.config_provider import ConfigServiceProvider
from core.providers.logger_provider import LoggerServiceProvider
from core.providers.typer_provider import TyperServiceProvider

DEFAULT_CONFIG_PATH = "config.yaml"

def create_app(config_path: str):
    print(f"Creating app with config: {config_path}")
    app = Application(config_path=config_path)
    # Register providers in correct order
    app.register_provider(ConfigServiceProvider)
    app.register_provider(LoggerServiceProvider)
    app.register_provider(AppServiceProvider)
    app.register_provider(TyperServiceProvider)

    return app


def get_config_path():
    import sys
    config_path = DEFAULT_CONFIG_PATH
    changed = False
    if "--config" in sys.argv:
        i = sys.argv.index("--config")
        if i + 1 < len(sys.argv):
            config_path = sys.argv[i + 1]
            changed = True
    if changed:
        if not os.path.exists(config_path):
            print(f"Config file not found: {config_path}, using default config")
            return DEFAULT_CONFIG_PATH
        return config_path
    else:
        print("Config not provided, using default config")
        return DEFAULT_CONFIG_PATH
        
# Create global app instance
GLOBAL_APP = create_app(get_config_path())
# Boot all providers
GLOBAL_APP.boot()
GLOBAL_APP.logger.info("App booted successfully!")    