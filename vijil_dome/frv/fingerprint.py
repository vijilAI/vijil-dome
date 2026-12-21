"""Sensor fingerprints: the digest a policy pins a sensor to, computed the same way where it is written and where it runs."""

from __future__ import annotations

import ast
import builtins
import hashlib
import functools
import inspect
import json
import linecache
import re
import sys
import textwrap
import types
from collections.abc import Callable, Iterable
from typing import Any

MAX_DEPTH = 8
_NOT_A_BUILTIN = object()
_SKIPPED_FIELDS = frozenset({"type_comment", "type_params", "returns", "annotation", "kind"})


def _drop_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return body[1:]
    return body


def _tree(node: Any) -> Any:
    if isinstance(node, list):
        return [_tree(item) for item in node]
    if not isinstance(node, ast.AST):
        return repr(node)
    if isinstance(node, ast.Constant):
        return ["Constant", type(node.value).__name__, repr(node.value)]
    out: list[Any] = [type(node).__name__]
    for field in node._fields:
        value = getattr(node, field, None)
        if field in _SKIPPED_FIELDS or value is None or value == []:
            continue
        if field == "body" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            value = _drop_docstring(value)
        out.append([field, _tree(value)])
    return out


def _parsed(source: str) -> ast.AST:
    return ast.parse(textwrap.dedent(source)).body[0]


@functools.lru_cache(maxsize=32)
def _module_tree(filename: str, text: str) -> ast.Module:
    return ast.parse(text, filename)


def _lambda_node(code: types.CodeType) -> ast.Lambda:
    """The lambda ``code`` was compiled from: the one on its line whose columns hold all the code's positions."""
    text = "".join(linecache.getlines(code.co_filename))
    if not text:
        raise OSError("could not get source code")
    spots = [(line, col, end_line, end_col) for line, end_line, col, end_col in code.co_positions()
             if line is not None and col is not None and end_col is not None and end_col > col]
    candidates = [
        node for node in ast.walk(_module_tree(code.co_filename, text))
        if isinstance(node, ast.Lambda) and node.lineno == code.co_firstlineno
        and all((node.lineno, node.col_offset) <= (line, col) and (end_line, end_col) <= (node.end_lineno, node.end_col_offset)
                for line, col, end_line, end_col in spots if end_line is not None and end_col is not None)
    ]
    if len(candidates) != 1:
        raise ValueError("cannot tell which lambda on its line this is; declare a fingerprint")
    return candidates[0]


def _own_tree(code: types.CodeType) -> Any:
    """The tree of the function that owns ``code``, without its decorators, name or annotations."""
    if code.co_name == "<lambda>":
        return _tree(_lambda_node(code))
    node = _parsed(inspect.getsource(code))
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("fingerprinting needs a sensor defined with def")
    node.name, node.decorator_list = "", []
    return _tree(node)


def _names_used(code: types.CodeType) -> set[str]:
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _names_used(const)
    return names


_PRIMITIVES = (str, bytes, int, float, bool, complex, type(None))


def _top(name: str) -> str:
    return name.split(".")[0]


class _Walk:
    """One fingerprint: project code is what lives in the sensor's own top-level package or one named in ``packages``,
    so the digest does not depend on where anything is installed."""

    def __init__(self, root: types.FunctionType, packages: Iterable[str]) -> None:
        self.project = frozenset({_top(root.__module__), *packages}) - sys.stdlib_module_names

    def is_project(self, obj: Any) -> bool:
        """By the module a function's globals belong to, since a decorator can copy another function's ``__module__``."""
        if isinstance(obj, types.FunctionType):
            name = obj.__globals__.get("__name__") or obj.__module__
        else:
            name = getattr(obj, "__name__" if isinstance(obj, types.ModuleType) else "__module__", None)
        return _top(name or "") in self.project

    def dependency(self, value: Any, seen: set[Any], depth: int, used: frozenset[str] = frozenset()) -> Any:
        """What a name a sensor uses stands for: project code is traversed, a value is written out, a library object is named."""
        if depth > MAX_DEPTH:
            return ["cycle", type(value).__qualname__]
        inner = depth + 1
        if isinstance(value, _PRIMITIVES):
            return ["value", type(value).__name__, repr(value)]
        if isinstance(value, types.FunctionType) and self.is_project(value) and _has_source(value):
            return self.function(value, seen, inner)
        if isinstance(value, type) and self.is_project(value):
            return self.klass(value, seen, inner)
        if isinstance(value, types.ModuleType):
            if not self.is_project(value):
                return ["module", value.__name__]
            return ["module", value.__name__, {n: self.dependency(getattr(value, n), seen, inner, used) for n in sorted(used) if hasattr(value, n)}]
        if isinstance(value, types.MethodType):
            return ["method", self.dependency(value.__func__, seen, inner, used), self.dependency(value.__self__, seen, inner, used)]
        if isinstance(value, functools.partial):
            keywords = {k: self.dependency(v, seen, inner, used) for k, v in sorted(value.keywords.items())}
            return ["partial", self.dependency(value.func, seen, inner, used), [self.dependency(a, seen, inner, used) for a in value.args], keywords]
        if not isinstance(value, type) and not self.is_project(type(value)) and callable(getattr(value, "__wrapped__", None)):
            return ["wrapped", self.dependency(value.__wrapped__, seen, inner, used)]
        if isinstance(value, re.Pattern):
            return ["pattern", repr(value.pattern), value.flags]
        if isinstance(value, (list, tuple)):
            return [type(value).__name__, [self.dependency(item, seen, inner, used) for item in value]]
        if isinstance(value, (set, frozenset)):
            return [type(value).__name__, sorted((self.dependency(item, seen, inner, used) for item in value), key=repr)]
        if isinstance(value, dict):
            return ["dict", [[self.dependency(k, seen, inner, used), self.dependency(v, seen, inner, used)] for k, v in value.items()]]
        kind = type(value)
        if not isinstance(value, type) and self.is_project(kind):
            return ["instance", self.klass(kind, seen, inner), self.dependency(_state(value), seen, inner, used)]
        module, qualname = getattr(value, "__module__", None), getattr(value, "__qualname__", None)
        if module and qualname:
            return ["ref", module, qualname]
        return ["object", f"{kind.__module__}.{kind.__qualname__}"]

    def klass(self, cls: type, seen: set[Any], depth: int) -> Any:
        """A project class: its tree, what each method uses, and its project base classes."""
        if cls in seen or depth > MAX_DEPTH:
            return ["cycle", cls.__qualname__]
        seen = seen | {cls}
        bases = [self.klass(base, seen, depth + 1) for base in cls.__mro__[1:] if self.is_project(base)]
        return ["class", _tree(_parsed(inspect.getsource(cls))), [self.function(m, seen, depth + 1) for m in self.methods(cls)], bases]

    def methods(self, cls: type) -> list[types.FunctionType]:
        """The project functions the class body defines, through staticmethod, classmethod and property."""
        found: list[types.FunctionType] = []
        for member in vars(cls).values():
            for candidate in (member, getattr(member, "__func__", None), getattr(member, "fget", None), getattr(member, "fset", None), getattr(member, "fdel", None)):
                if isinstance(candidate, types.FunctionType) and self.is_project(candidate) and _has_source(candidate):
                    found.append(candidate)
        return found

    def function(self, fn: types.FunctionType, seen: set[Any], depth: int) -> Any:
        if fn.__code__ in seen or depth > MAX_DEPTH:
            return ["cycle", fn.__qualname__]
        seen = seen | {fn.__code__}
        closure = {name: cell.cell_contents for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True)}
        scope = {**vars(builtins), **fn.__globals__, **closure}
        used = frozenset(_names_used(fn.__code__))
        names = sorted(n for n in used | set(closure) if n in scope and scope[n] is not vars(builtins).get(n, _NOT_A_BUILTIN))
        deps = {name: self.dependency(scope[name], seen, depth, used) for name in names}
        defaults = [self.dependency(v, seen, depth) for v in fn.__defaults__ or ()]
        kw_defaults = {k: self.dependency(v, seen, depth) for k, v in sorted((fn.__kwdefaults__ or {}).items())}
        return ["function", _own_tree(fn.__code__), deps, defaults, kw_defaults]


def _slot_name(cls: type, name: str) -> str:
    """The attribute a slot is stored under: Python mangles ``__name`` into ``_Class__name``."""
    return f"_{cls.__name__.lstrip('_')}{name}" if name.startswith("__") and not name.endswith("__") else name


def _state(instance: Any) -> dict[str, Any]:
    """What an instance holds: its ``__dict__`` and every initialized slot up its class hierarchy, without the
    metadata ``update_wrapper`` copies in, which names the module the sensor happened to be loaded as."""
    state = {k: v for k, v in getattr(instance, "__dict__", {}).items() if k not in functools.WRAPPER_ASSIGNMENTS}
    for cls in type(instance).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for name in map(lambda n: _slot_name(cls, n), [slots] if isinstance(slots, str) else slots):
            if name not in ("__dict__", "__weakref__") and hasattr(instance, name):
                state[name] = getattr(instance, name)
    return state


def _has_source(fn: types.FunctionType) -> bool:
    """False for what a decorator generated (dataclass methods, ``<string>``) and for 3.14's ``__annotate__``."""
    return fn.__name__ != "__annotate__" and not fn.__code__.co_filename.startswith("<")


def fingerprint(fn: Callable[..., Any], *, packages: Iterable[str] = ()) -> str:
    """``sha256:`` and the hex digest of a sensor defined with ``def`` or ``lambda``; ValueError for anything else.
    ``packages`` names top-level packages besides the sensor's own whose code is part of the fingerprint."""
    if not isinstance(fn, types.FunctionType):
        raise ValueError("fingerprinting needs a sensor defined with def or lambda")
    canonical = json.dumps(_Walk(fn, packages).function(fn, set(), 0), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def fingerprint_or_none(fn: Callable[..., Any], *, packages: Iterable[str] = ()) -> str | None:
    """None for a sensor with no source to read (a builtin, a callable object, code from ``exec``)."""
    try:
        return fingerprint(fn, packages=packages)
    except (OSError, TypeError, ValueError, SyntaxError, IndexError):
        return None
