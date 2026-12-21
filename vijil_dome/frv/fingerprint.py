"""Sensor fingerprints: the digest a policy pins a sensor to, computed the same way on the policy side and the client.

The digest covers the sensor's syntax tree and the project code it uses: the helpers and classes it calls, the
constants it reads, and the function a wrapper closes over. Comments, docstrings, annotations, formatting and the
sensor's own name do not change it. It is built from node names and values written out here, not from ``ast.dump``,
so the same source gives the same digest on every Python version.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import inspect
import functools
import json
import linecache
import re
import sys
import sysconfig
import textwrap
import types
from collections.abc import Callable
from typing import Any

MAX_DEPTH = 8
_NOT_A_BUILTIN = object()
_SKIPPED_FIELDS = frozenset({"type_comment", "type_params", "returns", "annotation", "kind"})
_LIBRARY_PATHS = tuple(path for key in ("stdlib", "platstdlib", "purelib", "platlib") if (path := sysconfig.get_paths().get(key)))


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


def _source_file(obj: Any) -> str:
    try:
        return inspect.getsourcefile(obj) or ""
    except OSError:
        return ""
    except TypeError:
        if isinstance(obj, type) and obj.__module__ not in sys.modules:
            return next((m.__code__.co_filename for m in _methods(obj)), "")
        return ""


def _is_project_code(obj: Any) -> bool:
    path = _source_file(obj)
    return bool(path) and not path.startswith(_LIBRARY_PATHS)


def _methods(cls: type) -> list[types.FunctionType]:
    """The functions a class body defines, through staticmethod, classmethod and property; not ones a decorator generated or the interpreter supplied (dataclass methods, 3.14 annotation functions)."""
    found: list[types.FunctionType] = []
    for member in vars(cls).values():
        for candidate in (member, getattr(member, "__func__", None), getattr(member, "fget", None), getattr(member, "fset", None), getattr(member, "fdel", None)):
            if isinstance(candidate, types.FunctionType) and candidate.__name__ != "__annotate__" and not candidate.__code__.co_filename.startswith("<") and _is_project_code(candidate):
                found.append(candidate)
    return found


_PRIMITIVES = (str, bytes, int, float, bool, complex, type(None))


def _dependency(value: Any, seen: set[Any], depth: int, used: frozenset[str] = frozenset()) -> Any:
    """What a name a sensor uses stands for: project code is traversed, a value is written out, a library object is named."""
    if depth > MAX_DEPTH:
        return ["cycle", type(value).__qualname__]
    inner = depth + 1
    if isinstance(value, _PRIMITIVES):
        return ["value", type(value).__name__, repr(value)]
    if isinstance(value, types.FunctionType) and _is_project_code(value):
        return _function(value, seen, inner)
    if isinstance(value, type) and _is_project_code(value):
        return _class(value, seen, inner)
    if isinstance(value, types.ModuleType):
        if not _is_project_code(value):
            return ["module", value.__name__]
        return ["module", value.__name__, {n: _dependency(getattr(value, n), seen, inner, used) for n in sorted(used) if hasattr(value, n)}]
    if isinstance(value, re.Pattern):
        return ["pattern", repr(value.pattern), value.flags]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_dependency(item, seen, inner) for item in value]]
    if isinstance(value, (set, frozenset)):
        return [type(value).__name__, sorted((_dependency(item, seen, inner) for item in value), key=repr)]
    if isinstance(value, dict):
        return ["dict", [[_dependency(k, seen, inner), _dependency(v, seen, inner)] for k, v in value.items()]]
    kind = type(value)
    if not isinstance(value, type) and _is_project_code(kind):
        return ["instance", _class(kind, seen, inner), _dependency(dict(getattr(value, "__dict__", {})), seen, inner)]
    module, qualname = getattr(value, "__module__", None), getattr(value, "__qualname__", None)
    if module and qualname:
        return ["ref", module, qualname]
    return ["object", f"{kind.__module__}.{kind.__qualname__}"]


def _class(cls: type, seen: set[Any], depth: int) -> Any:
    """A project class: its tree, what each method uses, and its project base classes."""
    if cls in seen or depth > MAX_DEPTH:
        return ["cycle", cls.__qualname__]
    seen = seen | {cls}
    bases = [_class(base, seen, depth + 1) for base in cls.__mro__[1:] if _is_project_code(base)]
    return ["class", _tree(_parsed(inspect.getsource(cls))), [_function(m, seen, depth + 1) for m in _methods(cls)], bases]


def _function(fn: types.FunctionType, seen: set[Any], depth: int) -> Any:
    if fn.__code__ in seen or depth > MAX_DEPTH:
        return ["cycle", fn.__qualname__]
    seen = seen | {fn.__code__}
    closure = {name: cell.cell_contents for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True)}
    scope = {**vars(builtins), **fn.__globals__, **closure}
    used = frozenset(_names_used(fn.__code__))
    names = sorted(n for n in used | set(closure) if n in scope and scope[n] is not vars(builtins).get(n, _NOT_A_BUILTIN))
    deps = {name: _dependency(scope[name], seen, depth, used) for name in names}
    defaults = [_dependency(v, seen, depth) for v in fn.__defaults__ or ()]
    kw_defaults = {k: _dependency(v, seen, depth) for k, v in sorted((fn.__kwdefaults__ or {}).items())}
    return ["function", _own_tree(fn.__code__), deps, defaults, kw_defaults]


def fingerprint(fn: Callable[..., Any]) -> str:
    """``sha256:`` and the hex digest of a sensor defined with ``def`` or ``lambda``; ValueError for anything else."""
    if not isinstance(fn, types.FunctionType):
        raise ValueError("fingerprinting needs a sensor defined with def or lambda")
    canonical = json.dumps(_function(fn, set(), 0), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def fingerprint_or_none(fn: Callable[..., Any]) -> str | None:
    """None for a sensor with no source to read (a builtin, a callable object, code from ``exec``)."""
    try:
        return fingerprint(fn)
    except (OSError, TypeError, ValueError, SyntaxError, IndexError):
        return None
