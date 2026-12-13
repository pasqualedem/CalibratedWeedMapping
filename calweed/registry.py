# Ported unchanged from MechSeg (mechseg/registry.py).
"""Name -> class registry.

Keeps YAML configs short (``name: segformer``) while still letting any external
class be plugged in through an import path (``name: my_pkg.models.MyNet``), so a
config never has to be limited to what ships with this repo.
"""

import importlib
from collections import defaultdict
from typing import Mapping


_REGISTRY = defaultdict(dict)


def register(kind: str, name: str):
    """Decorator registering `cls` as `name` under the namespace `kind`."""

    def decorator(cls):
        if name in _REGISTRY[kind] and _REGISTRY[kind][name] is not cls:
            raise KeyError(f"{kind} '{name}' is already registered to {_REGISTRY[kind][name]}")
        _REGISTRY[kind][name] = cls
        return cls

    return decorator


def registered(kind: str):
    """Names available for `kind`."""
    return sorted(_REGISTRY[kind])


def import_class(path: str):
    """Import a class from a dotted (``pkg.mod.Cls``) or slashed (``pkg/mod/Cls``) path."""
    module_path, _, cls_name = path.replace("/", ".").rpartition(".")
    if not module_path:
        raise ValueError(f"'{path}' is not a valid import path (expected 'module.Class')")
    module = importlib.import_module(module_path)
    try:
        return getattr(module, cls_name)
    except AttributeError as e:
        raise ImportError(f"'{module_path}' has no attribute '{cls_name}'") from e


def resolve(kind: str, name: str):
    """Look `name` up in the registry, falling back to importing it as a path."""
    if name in _REGISTRY[kind]:
        return _REGISTRY[kind][name]
    if "." in name or "/" in name:
        return import_class(name)
    raise KeyError(
        f"Unknown {kind} '{name}'. Registered: {registered(kind)}. "
        f"Pass a full import path to use a class from outside this repo."
    )


def name_of(kind: str, cls_name: str):
    """Registry name for a class, by its ``__name__``.

    Checkpoints store ``config['class']`` as the class name (e.g. ``TopKSAE``); this
    maps it back to the registry key (``topk``) so a saved model can be rebuilt with
    `build` without the original YAML.
    """
    for name, cls in _REGISTRY[kind].items():
        if cls.__name__ == cls_name:
            return name
    raise KeyError(f"no registered {kind} has class name '{cls_name}'; registered: {registered(kind)}")


def build(kind: str, config, **overrides):
    """Instantiate a `kind` from a config.

    `config` is either a bare name (``segformer``) or a mapping
    ``{name: segformer, params: {...}}``.  `overrides` are injected on top of
    `params` — used for values only known at runtime (e.g. `d_in` of an SAE,
    which depends on the layer it is attached to).
    """
    if isinstance(config, str):
        config = {"name": config}
    if not isinstance(config, Mapping):
        raise TypeError(f"{kind} config must be a str or a mapping, got {type(config)}")

    config = dict(config)
    name = config.pop("name", None) or config.pop("class_path", None)
    if name is None:
        raise KeyError(f"{kind} config is missing the 'name' key: {config}")

    params = dict(config.pop("params", None) or {})
    # Anything left at the top level is treated as a param too, so both
    # `{name: topk, params: {k: 32}}` and `{name: topk, k: 32}` work.
    params.update(config)
    params.update(overrides)

    return resolve(kind, name)(**params)
