"""Minimal SageMaker standards compatibility layer for local vLLM serving.

The NPU evaluation path imports vLLM's OpenAI server, which imports SageMaker
router helpers unconditionally. The actual AgentRFT validation server does not
use SageMaker endpoints, so these identity decorators are sufficient and keep
the environment independent from the optional external package.
"""


def _identity_decorator(func=None, *args, **kwargs):
    if func is None:
        def decorate(inner):
            return inner

        return decorate
    return func


def register_ping_handler(func=None, *args, **kwargs):
    return _identity_decorator(func, *args, **kwargs)


def register_invocation_handler(func=None, *args, **kwargs):
    return _identity_decorator(func, *args, **kwargs)


def stateful_session_manager(*args, **kwargs):
    return _identity_decorator


def inject_adapter_id(*args, **kwargs):
    return _identity_decorator


def bootstrap(app):
    return app


def register_load_adapter_handler(func=None, *args, **kwargs):
    return _identity_decorator(func, *args, **kwargs)


def register_unload_adapter_handler(func=None, *args, **kwargs):
    return _identity_decorator(func, *args, **kwargs)


def __getattr__(name):
    if name.startswith("register_") or name.endswith("_manager") or name.startswith("inject_"):
        return _identity_decorator
    raise AttributeError(name)
