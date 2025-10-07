from core.app import Application
from core.providers.app_provider import AppServiceProvider
from core.providers.config_provider import ConfigServiceProvider
from core.providers.logger_provider import LoggerServiceProvider

def create_app(config_path: str = None):
    app = Application(config_path=config_path)
    
    # Register providers in correct order
    app.register_provider(ConfigServiceProvider)
    app.register_provider(LoggerServiceProvider)
    app.register_provider(AppServiceProvider)
    
    # Boot all providers
    app.boot()
    app.logger.info("App booted successfully!")    
    return app

# Create global app instance
GLOBAL_APP = create_app("config.yaml")