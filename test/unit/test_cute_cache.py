# SPDX-License-Identifier: Apache-2.0
"""The megakernel CuTe compile cache on CPU: keys, the source closure, the
load / compile / export flow and its fallbacks (no compiler needed)."""

import dataclasses
import enum
from collections import namedtuple
from pathlib import Path

import pytest

from sgl_nvidia_mega.common import cute_cache


class Mode(enum.Enum):
    A = 1


@dataclasses.dataclass(frozen=True)
class Spec:
    rows: int
    name: str


Geometry = namedtuple("Geometry", "rt kq")


def test_canonical_admits_code_values_only():
    value = {
        "b": (1, 2.5, "x", None, True),
        "a": [Mode.A, Spec(8, "q"), Geometry(4, 2)],
        "t": int,
    }
    assert cute_cache.digest(cute_cache.canonical(value)) == cute_cache.digest(
        cute_cache.canonical(dict(reversed(list(value.items()))))
    )
    with pytest.raises(cute_cache.NotCodeValue):
        cute_cache.canonical({"tensor": object()})
    # a named tuple keeps its type: it is not the plain tuple of its values
    assert cute_cache.canonical(Geometry(4, 2)) != cute_cache.canonical((4, 2))


def test_source_closure_follows_package_imports():
    root = cute_cache._PACKAGE_ROOT
    front = root / "kimi_k31/sm103/k3/moe/front.py"
    files = cute_cache._imports(front)
    names = {str(p.relative_to(root)) for p in files}
    assert "kimi_k31/sm103/k3/moe/shared.py" in names  # from .shared import ...
    assert "common/cute_cache.py" in names  # absolute import
    d = cute_cache.source_closure_digest(str(front))
    assert d == cute_cache.source_closure_digest(str(front)) and len(d) == 64


def test_compile_factory_sets_context_and_bypasses_objects(monkeypatch):
    seen = []

    @cute_cache.compile_factory
    def factory(rows, device, spec=Spec(8, "q")):
        seen.append(cute_cache._CONTEXT.get())

    factory(8, device=3)
    context = seen[-1]
    assert context[0][0].endswith("factory") and context[2] == 0
    assert "device" not in str(context[1])  # device selects a context, not the kernel
    factory(object(), device=3)
    assert seen[-1] is None  # a non-code argument: compiled without the disk cache


def test_cached_flow_hit_miss_and_fallbacks(tmp_path):
    compiled, exported, loaded = [], [], []

    def compile_fn():
        compiled.append(1)
        return "kernel"

    def export_fn(result, directory):
        exported.append(result)
        (directory / "kernel.o").write_text(result)
        return True

    def load_fn(entry):
        loaded.append(entry)
        return (entry / "kernel.o").read_text()

    cute_cache.STATS.clear()
    assert cute_cache.cached(tmp_path, "k", compile_fn, load_fn, export_fn) == "kernel"
    assert cute_cache.cached(tmp_path, "k", compile_fn, load_fn, export_fn) == "kernel"
    assert len(compiled) == 1 and len(loaded) == 1
    assert cute_cache.STATS["miss"] == 1 and cute_cache.STATS["hit"] == 1

    def broken_load(entry):
        raise ValueError("bad entry")

    assert (
        cute_cache.cached(tmp_path, "k", compile_fn, broken_load, export_fn) == "kernel"
    )
    assert len(compiled) == 2 and cute_cache.STATS["load_failed"] == 1

    def broken_export(result, directory):
        raise RuntimeError("cannot export")

    assert (
        cute_cache.cached(tmp_path, "j", compile_fn, load_fn, broken_export) == "kernel"
    )
    assert not (tmp_path / "j").exists() and cute_cache.STATS["export_failed"] == 1
    assert not [
        p for p in tmp_path.iterdir() if p.name.startswith(".")
    ]  # no temp leftovers


def test_cache_root_follows_cute_dsl_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTE_DSL_CACHE_DIR", str(tmp_path))
    assert cute_cache.cache_root() == Path(tmp_path) / "sgl_nvidia_mega"


def test_unusable_root_and_nan_fall_back_to_compiling(tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")
    cute_cache.STATS.clear()
    assert cute_cache.cached(blocked / "root", "k", lambda: "kernel") == "kernel"
    assert cute_cache.STATS["io_failed"] == 1
    with pytest.raises(ValueError):
        cute_cache.digest(cute_cache.canonical({"x": float("nan")}))


def test_entry_another_process_is_compiling_is_deferred(tmp_path):
    """While another process holds a missing entry's lock, the build gets a Deferred
    and goes on; it resolves on first use or at finish_build, loading what the other
    process exported or compiling itself if it exported nothing."""
    import fcntl

    compiled = []

    def compile_fn():
        compiled.append(1)
        return lambda x: x + 1

    def export_fn(result, directory):
        (directory / "kernel.o").write_text("1")
        return True

    def load_fn(entry):
        step = int((entry / "kernel.o").read_text())
        return lambda x: x + step

    def compile_elsewhere(key):  # the other process: export an entry under its lock
        directory = tmp_path / key
        directory.mkdir()
        export_fn(None, directory)

    cute_cache.STATS.clear()
    cute_cache._PENDING.clear()
    other = {k: (tmp_path / f"{k}.lock").open("a") for k in ("a", "b")}
    for f in other.values():
        fcntl.flock(f, fcntl.LOCK_EX)
    a = cute_cache.cached(tmp_path, "a", compile_fn, load_fn, export_fn)
    b = cute_cache.cached(tmp_path, "b", compile_fn, load_fn, export_fn)
    assert isinstance(a, cute_cache.Deferred) and isinstance(b, cute_cache.Deferred)
    assert not compiled and cute_cache.STATS["deferred"] == 2
    compile_elsewhere("a")  # "a" exported, "b" not (e.g. its export failed)
    for f in other.values():
        f.close()
    assert a(1) == 2 and not compiled  # first use: loaded
    cute_cache.finish_build("the test build")
    assert not cute_cache._PENDING and len(compiled) == 1  # "b" compiled here
    assert b(1) == 2 and cute_cache.STATS["hit"] == 1 and cute_cache.STATS["miss"] == 1
    # an existing entry is never deferred: wait for the lock and load
    assert cute_cache.cached(tmp_path, "a", compile_fn, load_fn, export_fn)(1) == 2


def test_keys_with_the_same_traced_ir_share_one_compile(monkeypatch, tmp_path):
    """On a key miss the traced module keys a second entry: a known IR is loaded
    instead of compiled, and the key's entry links to the IR's."""
    import types

    monkeypatch.setattr(cute_cache, "_environment", lambda: {"env": 1})
    monkeypatch.setattr(cute_cache, "_sealed_spec_pending", lambda: False)
    backend_runs = []

    def backend(dsl, module, *args):
        backend_runs.append(module.text)
        return lambda x: x + len(module.text)

    def export_fn(result, directory):
        (directory / "kernel.o").write_text(str(result(0)))
        return True

    def load_fn(entry):
        step = int((entry / "kernel.o").read_text())
        return lambda x: x + step

    dsl = types.SimpleNamespace(
        compile_options=types.SimpleNamespace(to_str=lambda: "o")
    )

    def compile_with(text):  # what cute.compile does: trace, then the (hooked) backend
        def compile_fn():
            module = types.SimpleNamespace(
                text=text,
                operation=types.SimpleNamespace(get_asm=lambda enable_debug_info: text),
            )
            scope = cute_cache._IR_SCOPE.get()
            scope["used"] = True
            args = (None, "fn", None)
            return cute_cache._ir_cached(scope, backend, dsl, module, args, {})

        return compile_fn

    cute_cache.STATS.clear()
    run = lambda key, text: cute_cache.cached(
        tmp_path, key, compile_with(text), load_fn, export_fn
    )
    assert run("layer0", "abc")(1) == 4
    assert run("layer1", "abc")(1) == 4  # same kernel: loaded, not compiled
    assert run("other", "abcd")(1) == 5
    assert backend_runs == ["abc", "abcd"]
    assert cute_cache.STATS["miss"] == 2 and cute_cache.STATS["ir_hit"] == 1
    assert (tmp_path / "layer0").is_symlink()
    assert (tmp_path / "layer0").resolve() == (tmp_path / "layer1").resolve()
    assert (
        run("layer1", "abc")(1) == 4 and cute_cache.STATS["hit"] == 1
    )  # through the link


def test_experimental_compile_has_its_own_key(monkeypatch, tmp_path):
    """cached_experimental_compile and cached_compile in the same factory position get
    different entries."""
    keys = []
    monkeypatch.setattr(cute_cache, "_environment", lambda: {"env": 1})
    monkeypatch.setattr(cute_cache, "_switches", lambda: [])
    monkeypatch.setattr(cute_cache, "_bypass_requested", lambda: False)
    monkeypatch.setattr(
        cute_cache, "cached", lambda root, key, fn: keys.append(key) or fn()
    )

    @cute_cache.compile_factory
    def factory(flavor, device):
        return cute_cache._through_cache(
            lambda k, *a, **kw: (flavor, k), flavor, "kernel", (), {}
        )

    assert factory("cute", 0) == ("cute", "kernel")
    assert factory("experimental", 0) == ("experimental", "kernel")
    assert len(set(keys)) == 2


def test_key_reads_only_the_package_environment(monkeypatch, tmp_path):
    """The key path a factory takes on GPU (``_through_cache``) with the real
    ``_switches``: it reads the package's own variables and imports nothing else."""
    monkeypatch.setenv("SGLANG_NVIDIA_MEGAKERNEL_X", "1")
    monkeypatch.setenv("K31DRAFT_Y", "2")
    monkeypatch.setenv("UNRELATED_Z", "3")
    assert cute_cache._switches() == [
        ("K31DRAFT_Y", "2"),
        ("SGLANG_NVIDIA_MEGAKERNEL_X", "1"),
    ]

    keys = []
    monkeypatch.setattr(cute_cache, "_environment", lambda: {"env": 1})
    monkeypatch.setattr(cute_cache, "_bypass_requested", lambda: False)
    monkeypatch.setattr(cute_cache, "_hook_ir", lambda: None)
    monkeypatch.setattr(
        cute_cache, "cached", lambda root, key, fn: keys.append(key) or fn()
    )

    @cute_cache.compile_factory
    def factory(rows, device):
        return cute_cache._through_cache(
            lambda k, *a, **kw: k, "cute", "kernel", (), {}
        )

    assert factory(8, 0) == "kernel"
    monkeypatch.setenv("SGLANG_NVIDIA_MEGAKERNEL_X", "2")
    assert factory.__wrapped__ is not None and factory(8, 0) == "kernel"
    assert (
        len(keys) == 2 and keys[0] != keys[1]
    )  # a package variable separates the entries
