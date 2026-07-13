class Registry:
    """Simple name-to-class registry used as a decorator."""

    def __init__(self):
        self._registry = {}

    def register(self, name: str):
        def decorator(cls):
            self._registry[name] = cls
            return cls
        return decorator

    def get(self, name: str):
        if name not in self._registry:
            raise KeyError(f"'{name}' not found in registry. Available: {list(self._registry)}")
        return self._registry[name]

    def __contains__(self, name: str):
        return name in self._registry


judge_registry = Registry()
