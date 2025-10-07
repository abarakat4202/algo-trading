from logging import Logger
from core.provider import ServiceProvider
from utils.logging import setup_logging

class LoggerServiceProvider(ServiceProvider):
    def register(self):
        self.app.singleton(
            'logger',
            lambda: setup_logging(self.app.config.get('logging', {
                'log_file': 'logs/app.log',
                'level': 'INFO',
            }), __name__)
        )

    def boot(self):
        pass