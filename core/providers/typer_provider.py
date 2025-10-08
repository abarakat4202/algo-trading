from core.provider import ServiceProvider
import typer

class TyperServiceProvider(ServiceProvider):
    def register(self):
        self.app.bind("typer", lambda: typer.Typer(help=self.app.config.get('app.name')))

    def boot(self):
        pass