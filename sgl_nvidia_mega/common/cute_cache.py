# SPDX-License-Identifier: Apache-2.0
"""Persistent, content-keyed disk cache for the megakernel's CuTe DSL compiles.

CuTe DSL's ``cute.compile`` keeps nothing on disk (it compiles with ``no_cache``),
and the compile factories are only wrapped in ``functools.cache``, so every server
process recompiles every kernel at start-up. This module exports each compiled
object once and loads it in later processes.

Use: decorate a compile factory with ``@compile_factory`` (under its ``@cache``) and
call ``cached_compile`` instead of ``cute.compile`` inside it. The disk key is

- the factory (module and qualified name) and the source of every module of this
  package its module imports, transitively (a change to any of them recompiles;
  changes elsewhere in the package do not);
- the factory's bound parameters except the device arguments, which select a CUDA
  context and not the kernel; only plain code values are admitted (numbers,
  strings, enums, types, dtypes, tuples, dicts, dataclasses, named tuples): a call
  with any other argument is compiled as before, without the disk cache;
- the order of the ``cached_compile`` call inside that factory call;
- the compiler and runtime identity (CuTe DSL and FlashInfer files and versions,
  torch and its CUDA version, the driver version, Python, compute capability,
  device name and SM count, the CuTe DSL environment variables);
- the megakernel's own environment variables in effect (``SGLANG_NVIDIA_MEGAKERNEL_*``
  and ``K31DRAFT_*``), so a value read inside a factory instead of passed to it
  still separates the entries.

Limit: only this package's own modules are in the source closure. A kernel that
also depends on code outside it (an ``sglang`` or ``flashinfer`` helper traced into
the kernel) is keyed on the FlashInfer files and versions above but not on SGLang's
source; a change to such an SGLang helper needs a cleared cache directory.

The cache lives under ``$CUTE_DSL_CACHE_DIR/sgl_nvidia_mega`` (default
``~/.cache/cute_dsl``), which must be node-local: entries are written under a
per-key ``flock`` so the ranks of a node compile each kernel once. Setting CuTe
DSL's own no-cache or keep-tokens controls bypasses this cache too. Any failure to
export or load an entry falls back to the compiled object and is logged; a cache
problem never fails a start.
"""

from __future__ import annotations

import ast
import atexit
import contextvars
import ctypes
import dataclasses
import enum
import fcntl
import functools
import hashlib
import importlib.metadata
import inspect
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_SCHEMA = 3
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]  # .../sgl_nvidia_mega
_CONTEXT: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "sgl_nvidia_mega_compile_factory", default=None
)
_DEVICE_ARGUMENTS = frozenset({"device", "device_index"})
_LIBRARIES: dict[str, Any] = {}
STATS: Counter = Counter()  # "hit", "miss", "ir_hit", "deferred", "bypass", ...
SECONDS: Counter = Counter()  # "compile", "load", "wait" (on another rank's lock)
_LAST: dict = {}
_BYPASS_LOGGED: set[str] = set()
_REPORT_AT = {10, 100, 1000}
_PENDING: list[Deferred] = []


class NotCodeValue(TypeError):
    """A factory argument that cannot enter a disk key (a tensor, an object)."""


def canonical(value: Any) -> Any:
    """A JSON-able, address-free form of a compile parameter, or NotCodeValue."""
    if value is None or type(value) in (bool, int, float, str):
        return [type(value).__name__, value]
    if isinstance(value, enum.Enum):
        return [type(value).__module__, type(value).__qualname__, value.name]
    if isinstance(value, type):
        return ["type", value.__module__, value.__qualname__]
    if isinstance(value, tuple) and hasattr(value, "_fields"):  # named tuple
        return [
            type(value).__module__,
            type(value).__qualname__,
            [[f, canonical(getattr(value, f))] for f in value._fields],
        ]
    if type(value) in (tuple, list, frozenset, set):
        items = [canonical(x) for x in value]
        if type(value) in (frozenset, set):
            items = sorted(items, key=json.dumps)
        return [type(value).__name__, items]
    if type(value) is dict:
        items = [(canonical(k), canonical(v)) for k, v in value.items()]
        return ["dict", sorted(items, key=lambda kv: json.dumps(kv[0]))]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            type(value).__module__,
            type(value).__qualname__,
            [
                [f.name, canonical(getattr(value, f.name))]
                for f in dataclasses.fields(value)
            ],
        ]
    fields = getattr(type(value), "__struct_fields__", None)  # msgspec.Struct
    if fields is not None:
        return [
            type(value).__module__,
            type(value).__qualname__,
            [[f, canonical(getattr(value, f))] for f in fields],
        ]
    if type(value).__module__ == "torch" and type(value).__name__ == "dtype":
        return ["torch.dtype", str(value)]
    raise NotCodeValue(type(value).__qualname__)


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _module_file(module: str) -> Path | None:
    """The file of a module of this package, or None."""
    if module != "sgl_nvidia_mega" and not module.startswith("sgl_nvidia_mega."):
        return None
    parts = module.split(".")[1:]
    if any(not p for p in parts):
        return None
    if not parts:
        return _PACKAGE_ROOT / "__init__.py"
    rel = Path(*parts)
    for candidate in (
        _PACKAGE_ROOT / rel.with_suffix(".py"),
        _PACKAGE_ROOT / rel / "__init__.py",
    ):
        if candidate.is_file():
            return candidate
    return None


def _module_name(path: Path) -> str | None:
    """The dotted name of a file of this package, or None for a file outside it."""
    try:
        rel = path.relative_to(_PACKAGE_ROOT).with_suffix("")
    except ValueError:
        return None
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["sgl_nvidia_mega", *parts])


def _imports(path: Path) -> set[Path]:
    """Files of this package that ``path`` imports anywhere (module level or inside
    functions), including the packages on the way."""
    name = _module_name(path)
    package = name.split(".") if name else []
    if name and path.name != "__init__.py":
        package = package[:-1]
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                if not package:  # a relative import outside this package
                    continue
                base = ".".join(
                    package[: len(package) - node.level + 1] + ([base] if base else [])
                )
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        for name in names:
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                file = _module_file(".".join(parts[:i]))
                if file is not None:
                    found.add(file)
    return found


@functools.cache
def source_closure_digest(module_file: str) -> str:
    """Hash of a module and every module of this package it imports, transitively."""
    todo, seen = [Path(module_file).resolve()], set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        todo.extend(_imports(path) - seen)
    h = hashlib.sha256()
    for path in sorted(seen):
        label = _module_name(path) or path.name
        h.update(label.encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def compile_factory(fn: Callable) -> Callable:
    """Give the ``cached_compile`` calls of this factory a disk key (see module doc)."""
    signature = inspect.signature(fn)
    name = f"{fn.__module__}.{fn.__qualname__}"

    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        try:
            parameters = canonical(
                {k: v for k, v in bound.arguments.items() if k not in _DEVICE_ARGUMENTS}
            )
            context = [
                [name, source_closure_digest(inspect.getfile(fn))],
                parameters,
                0,
            ]
        except NotCodeValue as e:
            if name not in _BYPASS_LOGGED:
                _BYPASS_LOGGED.add(name)
                logger.warning(
                    "mega CuTe cache bypass for %s: argument of type %s", name, e
                )
            context = None
        token = _CONTEXT.set(context)
        try:
            return fn(*args, **kwargs)
        finally:
            _CONTEXT.reset(token)

    return wrapped


@functools.cache
def _compiler_identity() -> dict:
    import cutlass

    h = hashlib.sha256()
    roots = [("cutlass", Path(cutlass.__file__).resolve().parent, (".py", ".so"))]
    try:
        import flashinfer  # split-K kernels import CuTe helpers from FlashInfer

        roots.append(
            ("flashinfer", Path(flashinfer.__file__).resolve().parent, (".py",))
        )
    except ImportError:
        pass
    for label, root, suffixes in roots:
        for path in sorted(root.rglob("*")):
            if path.suffix in suffixes and path.is_file():
                h.update(
                    f"{label}/{path.relative_to(root)}".encode()
                    + b"\0"
                    + path.read_bytes()
                )
    versions = {}
    for dist in (
        "nvidia-cutlass-dsl",
        "flashinfer-python",
        "apache-tvm-ffi",
        "cuda-python",
        "cuda-bindings",
    ):
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = None
    return {"files": h.hexdigest(), "versions": versions}


@functools.cache
def _dsl_instances() -> tuple:
    try:
        from cutlass.cutlass_dsl import CuTeDSL, CuteExperimentalDSL
    except ImportError:
        return ()
    return tuple(cls._get_dsl() for cls in (CuTeDSL, CuteExperimentalDSL))


@functools.cache
def _driver_version() -> int | None:
    try:
        from cuda.bindings import driver

        error, version = driver.cuDriverGetVersion()
        return int(version) if int(error) == 0 else None
    except Exception:
        return None


def _environment() -> dict:
    import cutlass
    import torch

    dsl = []
    for instance in _dsl_instances():
        try:
            dsl.append([type(instance).__name__, instance.envar.cache_key_str()])
        except AttributeError:
            dsl.append([type(instance).__name__, None])
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "schema": _SCHEMA,
        "compiler": _compiler_identity(),
        "cuda": torch.version.cuda,
        "driver": _driver_version(),
        # factories run under their device; any of them may read these
        "device": [properties.name, properties.multi_processor_count],
        "cutlass": getattr(cutlass, "__version__", None),
        "torch": torch.__version__,
        "python": list(sys.version_info[:2]),
        "host": [sys.platform, platform.machine()],
        "capability": list(torch.cuda.get_device_capability()),
        "dsl": dsl,
        "dsl_env": sorted(
            (k, v)
            for k, v in os.environ.items()
            if k.startswith(("CUTE_DSL_", "CUTE_EXPERIMENTAL_DSL_"))
            and not k.endswith("_CACHE_DIR")
        ),
    }


_SWITCH_PREFIXES = ("SGLANG_NVIDIA_MEGAKERNEL_", "K31DRAFT_")


def _switches() -> list:
    return sorted(
        (k, v) for k, v in os.environ.items() if k.startswith(_SWITCH_PREFIXES)
    )


def _bypass_requested() -> bool:
    for instance in _dsl_instances():
        envar = getattr(instance, "envar", None)
        if getattr(envar, "no_cache", False) or getattr(envar, "keep_tokens", False):
            return True
    return False


def cache_root() -> Path:
    base = os.environ.get("CUTE_DSL_CACHE_DIR") or os.path.expanduser(
        "~/.cache/cute_dsl"
    )
    return Path(base) / "sgl_nvidia_mega"


def _load(entry: Path) -> Any:
    import cutlass.cute as cute

    meta = json.loads((entry / "metadata.json").read_text())
    obj = entry / "kernel.o"
    if hashlib.sha256(obj.read_bytes()).hexdigest() != meta["object_sha256"]:
        raise ValueError("object checksum mismatch")
    for path in cute.runtime.find_runtime_libraries(enable_tvm_ffi=meta["tvm_ffi"]):
        if path not in _LIBRARIES and Path(path).exists():
            _LIBRARIES[path] = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    module = cute.runtime.load_module(str(obj), enable_tvm_ffi=meta["tvm_ffi"])
    function = module["mega_kernel"]
    if not meta["tvm_ffi"]:
        # The AOT object carries the launch ABI but not these attributes.
        function.kernel_extra_args = meta["kernel_extra_args"]
        function.total_added_arguments = meta["total_added_arguments"]
        function._mega_aot_module = module
        contract = meta["execution_contract"]
        execution = function.execution_args
        if execution._meta.arg_count != contract["arg_count"]:
            raise ValueError("argument contract mismatch")
        for name, value in contract["fields"].items():
            setattr(execution, name, value)
        execution.set_adapter_scope(contract["adapter_scope"])
    return function


def _export(function: Any, directory: Path) -> bool:
    if getattr(function, "_pyir_spec", None) is not None:
        # AOT does not serialize a sealed PyIR specialization's launch checks.
        return False
    tvm_ffi = "object_file_path" in inspect.signature(function.export_to_c).parameters
    obj = directory / "kernel.o"
    if tvm_ffi:
        function.export_to_c(object_file_path=str(obj), function_name="mega_kernel")
    else:
        obj.write_bytes(function.dump_to_object("mega_kernel"))
    metadata = {
        "tvm_ffi": tvm_ffi,
        "object_sha256": hashlib.sha256(obj.read_bytes()).hexdigest(),
        "kernel_extra_args": getattr(function, "kernel_extra_args", {}),
        "total_added_arguments": getattr(function, "total_added_arguments", 0),
    }
    if not tvm_ffi:
        execution = function.execution_args
        metadata["execution_contract"] = {
            "arg_count": execution._meta.arg_count,
            "adapter_scope": execution._jit_arg_adapter_scope,
            "fields": {
                name: getattr(execution, name)
                for name in (
                    "_pointer_address_arg_specs",
                    "_compiled_with_none",
                    "_has_pointer_address_arg_specs",
                    "_full_arg_check",
                )
            },
        }
    (directory / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))
    return True


def _count(event: str) -> None:
    STATS[event] += 1
    total = sum(STATS.values())
    if total in _REPORT_AT:
        logger.info("mega CuTe cache: %s", dict(STATS))


def finish_build(what: str) -> None:
    """End of a build, before any capture: resolve the deferred kernels, then log one
    line with the cache events and seconds since the last call (every start's log
    shows whether the megakernel compiled or loaded)."""
    while _PENDING:
        _PENDING.pop().resolved()
    now = {**STATS, **{f"{k}_s": round(v, 1) for k, v in SECONDS.items()}}
    delta = {
        k: round(v - _LAST.get(k, 0), 1) for k, v in now.items() if v != _LAST.get(k, 0)
    }
    _LAST.clear()
    _LAST.update(now)
    logger.info(
        "NVIDIA megakernel: CuTe compile cache after %s: %s (root %s)",
        what,
        delta,
        cache_root(),
    )


@atexit.register
def _report() -> None:
    if STATS:
        logger.info("mega CuTe cache at exit: %s", dict(STATS))


def _timed(compile_fn: Callable[[], Any]) -> Any:
    started = time.monotonic()
    try:
        return compile_fn()
    finally:
        SECONDS["compile"] += time.monotonic() - started


# Second level: the traced IR. Different keys often trace to the same kernel (a
# per-layer factory parameter that the kernel does not depend on), and a change to
# a widely imported module changes every key but few kernels. On a key miss the DSL's own trace runs;
# its module, printed without locations, keys an entry (``ir-<digest>``) that holds
# the export, and the key's entry becomes a link to it. A known IR skips the backend.
_IR_SCOPE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "sgl_nvidia_mega_compile_ir", default=None
)
_IR_HOOKED: list[bool] = []


class _IRHit(BaseException):
    """Unwinds ``cute.compile`` once its traced IR was loaded from disk (a
    BaseException, so the DSL's ``except Exception`` handlers let it pass)."""


def _hook_ir() -> None:
    """Route the DSL's backend call through ``_ir_cached`` during a key miss."""
    if _IR_HOOKED:
        return
    _IR_HOOKED.append(True)
    try:
        from cutlass.cutlass_dsl.cutlass import CutlassBaseDSL

        original = CutlassBaseDSL.compile_and_cache
    except (ImportError, AttributeError):
        logger.warning("mega CuTe cache: no IR level (DSL entry point not found)")
        return

    @functools.wraps(original)
    def compile_and_cache(self, module, *args, **kwargs):
        scope = _IR_SCOPE.get()
        if scope is None or scope.get("used"):
            return original(self, module, *args, **kwargs)
        scope["used"] = True
        return _ir_cached(scope, original, self, module, args, kwargs)

    CutlassBaseDSL.compile_and_cache = compile_and_cache


def _ir_key(dsl: Any, module: Any, args: tuple, kwargs: dict) -> str:
    function_name = args[1] if len(args) > 1 else kwargs["function_name"]
    pipeline = args[2] if len(args) > 2 else kwargs.get("pipeline")
    text = module.operation.get_asm(enable_debug_info=False)
    if isinstance(text, str):
        text = text.encode()
    return "ir-" + digest(
        [
            _environment(),
            type(dsl).__name__,
            function_name,
            pipeline,
            dsl.compile_options.to_str(),
            hashlib.sha256(text).hexdigest(),
        ]
    )


def _sealed_spec_pending() -> bool:
    """Whether the trace sealed a PyIR specialization. The DSL attaches it to the
    compiled function after the backend returns, and such a function's launch checks
    are not exported (``_export``), so its IR is neither loaded nor stored."""
    try:
        from cutlass.base_dsl import pyir_core

        return pyir_core._PYIR_SPEC_SEALED[0] is not None
    except Exception:
        return True  # unknown: no IR level


def _ir_cached(scope, original, dsl, module, args, kwargs):
    """Load the traced module's export (raising ``_IRHit``), or compile and export it."""
    if _sealed_spec_pending():
        return original(dsl, module, *args, **kwargs)
    root, load_fn, export_fn = scope["root"], scope["load"], scope["export"]
    started = time.monotonic()
    try:
        key = _ir_key(dsl, module, args, kwargs)
        lock = (root / f"{key}.lock").open("a")
    except Exception:
        logger.warning("mega CuTe cache: IR key failed", exc_info=True)
        return original(dsl, module, *args, **kwargs)
    entry = root / key
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            locked = time.monotonic()
            SECONDS["wait"] += locked - started
            present = entry.exists()
        except OSError:
            return original(dsl, module, *args, **kwargs)
        if present:
            try:
                scope["hit"] = load_fn(entry)
            except Exception:
                logger.warning(
                    "mega CuTe cache entry %s unusable; recompiling", key, exc_info=True
                )
                _count("load_failed")
                shutil.rmtree(entry, ignore_errors=True)
            else:
                scope["entry"] = key
                SECONDS["load"] += time.monotonic() - locked
                raise _IRHit()
        function = original(dsl, module, *args, **kwargs)
        temporary = None
        try:
            temporary = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=root))
            if export_fn(function, temporary):
                os.replace(temporary, entry)
                scope["entry"] = key
        except Exception:
            logger.warning("mega CuTe cache export of %s failed", key, exc_info=True)
        finally:
            if temporary is not None:
                shutil.rmtree(temporary, ignore_errors=True)
        return function


class Deferred:
    """A kernel another process is compiling right now. The ranks of a node build the
    same kernels in the same order, so waiting for each one would compile the node's
    kernels one at a time; instead the build goes on to the next kernel and this one
    is loaded (or compiled, if the other process did not export it) on first use or
    at ``finish_build``. Calls and attributes go to the resolved kernel."""

    def __init__(self, resolve: Callable[[], Any]) -> None:
        self._resolve = resolve
        self._function = None
        _PENDING.append(self)

    def resolved(self) -> Any:
        if self._resolve is not None:
            self._function = self._resolve()
            self._resolve = None
        return self._function

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.resolved()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_resolve", "_function"):
            raise AttributeError(name)
        return getattr(self.resolved(), name)


def cached(
    root: Path,
    key: str,
    compile_fn: Callable[[], Any],
    load_fn: Callable[[Path], Any] = _load,
    export_fn: Callable[[Any, Path], bool] = _export,
    defer: bool = True,
) -> Any:
    """Load the entry, or compile and export it, under one lock per key. An entry
    that is missing while another process holds its lock (it is compiling it) comes
    back as a ``Deferred`` when ``defer``. Any file system problem (an unwritable
    root, a failed lock, a full disk) falls back to compiling; only a compile error
    itself propagates."""
    started = time.monotonic()
    try:
        root.mkdir(parents=True, exist_ok=True)
        lock = (root / f"{key}.lock").open("a")
    except OSError:
        if "root" not in _BYPASS_LOGGED:
            _BYPASS_LOGGED.add("root")
            logger.warning(
                "mega CuTe cache root %s unusable; compiling", root, exc_info=True
            )
        _count("io_failed")
        return _timed(compile_fn)
    entry = root / key
    with lock:
        try:
            if defer and not entry.exists():
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    _count("deferred")
                    return Deferred(
                        functools.partial(
                            cached, root, key, compile_fn, load_fn, export_fn, False
                        )
                    )
            else:
                fcntl.flock(lock, fcntl.LOCK_EX)
            locked = time.monotonic()
            SECONDS["wait"] += locked - started
            present = entry.exists()
        except OSError:
            _count("io_failed")
            return _timed(compile_fn)
        if present:
            try:
                result = load_fn(entry)
            except Exception:
                logger.warning(
                    "mega CuTe cache entry %s unusable; recompiling", key, exc_info=True
                )
                _count("load_failed")
                shutil.rmtree(entry, ignore_errors=True)
            else:
                _count("hit")
                SECONDS["load"] += time.monotonic() - locked
                return result
        scope = {"root": root, "load": load_fn, "export": export_fn}
        token = _IR_SCOPE.set(scope)
        try:
            result = _timed(compile_fn)
        except _IRHit:
            result = scope["hit"]
        finally:
            _IR_SCOPE.reset(token)
        if scope.get("entry"):  # the IR's entry holds the export: link the key to it
            try:
                link = root / f".{key}.{os.getpid()}.link"
                link.unlink(missing_ok=True)
                os.symlink(scope["entry"], link)
                os.replace(link, entry)
                _count("ir_hit" if "hit" in scope else "miss")
            except OSError:
                _count("export_failed")
            return result
        try:
            temporary = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=root))
        except OSError:
            _count("export_failed")
            return result
        try:
            if export_fn(result, temporary):
                os.replace(temporary, entry)
                _count("miss")
            else:
                _count("bypass")
        except Exception:
            logger.warning("mega CuTe cache export of %s failed", key, exc_info=True)
            _count("export_failed")
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        return result


def cached_compile(kernel: Any, *args: Any, **kwargs: Any) -> Any:
    """``cute.compile`` through the disk cache, inside a ``compile_factory`` call;
    elsewhere (or for arguments that cannot be keyed) a plain ``cute.compile``."""
    import cutlass.cute as cute

    return _through_cache(cute.compile, "cute", kernel, args, kwargs)


def cached_experimental_compile(kernel: Any, *args: Any, **kwargs: Any) -> Any:
    """``cute.experimental.compile`` through the disk cache (as ``cached_compile``)."""
    from cutlass.cute import experimental

    return _through_cache(experimental.compile, "experimental", kernel, args, kwargs)


def _through_cache(compile_fn, flavor, kernel, args, kwargs):
    context = _CONTEXT.get()
    if context is None or _bypass_requested():
        if context is None:
            _count("bypass")
        return compile_fn(kernel, *args, **kwargs)
    ordinal = context[2]
    context[2] += 1
    try:
        key = digest(
            [
                _environment(),
                _switches(),
                context[0],
                context[1],
                ordinal,
                canonical(kwargs),
            ]
            + ([] if flavor == "cute" else [flavor])  # keeps the cute keys unchanged
        )
    except (NotCodeValue, ValueError, TypeError):  # e.g. NaN / inf, an object kwarg
        _count("bypass")
        return compile_fn(kernel, *args, **kwargs)
    _hook_ir()
    return cached(cache_root(), key, lambda: compile_fn(kernel, *args, **kwargs))
