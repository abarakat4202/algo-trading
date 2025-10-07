"""
Dependency Injection Container for managing service instances.

Provides a simple, lightweight DI container that supports:
- Service registration (singleton and transient)
- Automatic dependency resolution
- Factory functions
- Thread-safe service retrieval
"""
import logging
import threading
from typing import Any, Callable, Dict, Optional, Type, TypeVar
from data.interfaces import IDataPipelineOrchestrator
from data.orchestrator import DataPipelineOrchestrator
from utils.logging import setup_logging

T = TypeVar('T')

class Container:
    """
    Lightweight dependency injection container.
    
    Supports:
    - Singleton services (shared instance)
    - Transient services (new instance per request)
    - Factory functions
    - Thread-safe access
    """
    
    def __init__(self):
        self._instances: Dict[Any, Any] = {}
        self._bindings: Dict[Any, Callable] = {}
        self._singletons: Dict[Any, Any] = {}
        self._lock = threading.Lock()
        self.logger = logging.getLogger(self.__class__.__name__)

    def bind(self, key: str, resolver: Callable, singleton: bool = False):
        """Bind a service key to a resolver function."""
        with self._lock:
            self._bindings[key] = resolver
            if singleton and key not in self._singletons:
                self._singletons[key] = resolver
    
    def singleton(self, key: Any, resolver: Callable) -> None:
        """Register a singleton service (shared instance)."""
        self.bind(key, resolver, singleton=True)
    
    def instance(self, key: str, instance: Any):
        """Directly store an instance."""
        self._instances[key] = instance
    
    def register_transient(self, key: Any, implementation: Type[T]) -> None:
        """Register transient service."""
        with self._lock:
            self._singletons[key] = implementation
            self.logger.debug(f"Registered transient: {key}")
    
    def resolve(self, key: Any) -> Any:
        with self._lock:
            if key in self._instances:
                return self._instances[key]

            if key in self._singletons:
                instance = self._singletons[key]()
                self._instances[key] = instance
                return instance

            if key in self._bindings:
                return self._bindings[key]()

        raise ValueError(f"Service not registered: {key}")
    
    def make(self, key: Any) -> T:
        return self.resolve(key)

    def clear(self) -> None:
        """Clear all registered services (useful for testing)."""
        with self._lock:
            self._instances.clear()
            self._singletons.clear()
            self._bindings.clear()
            self.logger.debug("Container cleared")


