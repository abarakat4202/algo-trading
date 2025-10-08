import inspect
from logging import Logger
import sys
from core.provider import ServiceProvider
from utils.logging import setup_logging

class LoggerServiceProvider(ServiceProvider):
    def register(self):
        self.app.bind(
            'logger',
            lambda **args: setup_logging(self.app.config.get('logging', {
                'log_file': 'logs/app.log',
                'level': 'INFO',
            }), **args)
        )

    def boot(self):
        self.app.logger = self.app.make("logger", name=self.app.config.get('app.name'))
        pass