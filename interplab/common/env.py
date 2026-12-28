"""Settings read from the environment under two prefixes: ``INTERPLAB_`` first, then ``FACTORY_``, the older one that some checkouts still set."""
import os

PREFIXES = ("INTERPLAB_", "FACTORY_")


def get(name, default=None, env=None):
    """The first value set, for example ``get("ANTHROPIC_KEY")``."""
    env = os.environ if env is None else env
    return next((env[p + name] for p in PREFIXES if p + name in env), default)


def on(name, env=None):
    """True when the switch is "1" under either prefix, so a switch that is set is never missed."""
    env = os.environ if env is None else env
    return any(env.get(p + name) == "1" for p in PREFIXES)
