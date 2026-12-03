# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Block batching: cached launches, guarded execution and isolated compilation.

Cached automatic F1 launches use the ordinary JIT continuation without
rebuilding selection inputs. Merged candidates retain their runtime guards.
"""
from collections import namedtuple
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import math
import operator
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

# Launch preparation and dispatch


@lru_cache(maxsize=1)
def _implementation_identity():
    """Invalidate private worker artifacts whenever their owning source changes."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# Requests and the execution state owned by each compiled candidate.
def supports_target(arch):
    return isinstance(arch, str) and arch.startswith(('Ascend950', 'Ascend910_95', 'Ascend910_93', 'Ascend910B'))


def _is_cv_report(report):
    return report.get("cv_mode") in ("independent_batch_v1", "spatial_concat_v1")


@dataclass(frozen=True)
class BatchRequest:
    factor: int = 1
    axis: int = -1

    def __post_init__(self):
        if type(self.factor) is not int or self.factor <= 0:
            raise ValueError("block_batching_factor must be a positive integer (not bool)")
        if type(self.axis) is not int or self.axis not in (-1, 0, 1, 2):
            raise ValueError("block_batching_axis must be -1, 0, 1 or 2 (not bool)")


@dataclass(frozen=True, slots=True)
class ExecutionContract:
    _factor: int
    _axis: int
    preserve_grid: bool
    positions: object
    candidate_hash: str
    candidate: object = field(repr=False, compare=False)
    guard: object = field(repr=False, compare=False)
    _legacy_report: object = field(default=None, repr=False, compare=False)
    _legacy_request: object = field(default=None, repr=False, compare=False)

    @property
    def factor(self):
        return self._legacy_request.factor if self._legacy_report is not None else self._factor

    @property
    def axis(self):
        return self._legacy_report.get('selected_axis') if self._legacy_report is not None else self._axis

    @classmethod
    def from_validated_candidate(cls, candidate, request, report, positions, preserve_grid):
        owned = report.get('cv_mode') == 'disabled'
        axis = report.get('selected_axis')
        if owned:
            positions = tuple(positions)
            if (report.get('owner') != 'block_batching' or type(axis) is not int or axis not in (0, 1, 2)
                    or report.get('lane_width') != request.factor or type(preserve_grid) is not bool
                    or any(type(p) is not int or p < 0 for p in positions)):
                raise BatchCompileError('VV_EXECUTION_CONTRACT_MISMATCH', kind='InvalidArtifact', stage='bind')
        # RuntimeGuard owns a deep copy and mutable evaluation caches. The
        # existing CV dispatch policy intentionally reads its live public report;
        # moving state into this class must not change that compatibility rule.
        return cls(request.factor, axis, preserve_grid, positions, candidate.hash, candidate,
                   RuntimeGuard(report['guard'], request.factor), None if owned else report, None if owned else request)


# Prepare launch options before the ordinary JIT cache lookup.
def _capture_state():
    torch = sys.modules.get("torch")
    query = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return query() if query is not None else None


def _argument(value):
    if value is None or type(value) in (bool, int) or type(value) is float and math.isfinite(value):
        return dict(kind="scalar", value=value)
    if (hasattr(value, "dtype") and hasattr(value, "shape") and callable(getattr(value, "stride", None))
            and callable(getattr(value, "storage_offset", None))):
        shape, stride, offset = list(value.shape), list(value.stride()), value.storage_offset()
        if all(type(n) is int for n in (*shape, *stride, offset)):
            return dict(kind="tensor", dtype=str(value.dtype), shape=shape, stride=stride, storage_offset=offset)
    return dict(kind="unsupported")


def prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=None):
    return _prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=binding)[:2]


def _generalize_data_arguments(arguments, names):
    for name in names:
        argument = arguments.get(name, {})
        value = argument.get("value")
        # Preserve common constant-folding cases; other data-only integers
        # are scored as runtime operands, independent of first launch order.
        if type(value) is int and value not in (-1, 0, 1):
            del argument["value"]


def _baseline_options(values):
    if "block_batching_factor" not in values and "block_auto_contract" not in values:
        return values
    return {key: value for key, value in values.items() if key not in ("block_batching_factor", "block_auto_contract")}


def _available_vector_cores(fn, device):
    # Keep the snapshot with the device's JIT cache, and refresh changed limits.
    cache = fn.device_caches[device][1]
    limit = os.getenv("NPU_DEVICE_LIMIT")
    saved = cache.get("block_auto_vector_cores")
    if saved is None or saved[0] != limit:
        from triton.runtime import driver
        properties = driver.active.utils.get_device_properties(device)
        saved = (limit, properties["num_vectorcore"])
        cache["block_auto_vector_cores"] = saved
    return saved[1]


def _prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=None):
    """Resolve the automatic launch contract before the ordinary JIT lookup.

    ``binding`` optionally collects the argument binding performed here. It is
    taken before any option is injected, so it carries the ordinary cache
    identity, and it stays empty on paths that must not bind, such as capture.
    """
    if "block_batching_factor" in fn.arg_names or kwargs.get("block_batching_factor", "auto") != "auto":
        return kwargs, grid, None
    from .reuse.config import enabled as reuse_enabled

    def baseline():
        # Only an omitted or automatic factor reaches this point, and both mean
        # the ordinary compilation. Dropping the key keeps that launch on the
        # ordinary JIT cache identity instead of splitting it, while an omitted
        # and an explicit "auto" factor still resolve to the same options.
        return _baseline_options(kwargs), grid, None

    from triton.runtime.autotuner import _autotuning_kernel
    if "block_batching_factor" not in kwargs and _autotuning_kernel.get() is fn.fn:
        return baseline()

    # Dynamic reuse owns constexpr/tile adaptation and must receive the original
    # callable grid. A concrete auto contract would split its variant families.
    # Compile-only runs have no device to resolve the selection inputs from, so
    # an automatic launch there is an ordinary one rather than a hard error.
    from triton import knobs

    if (reuse_enabled() or getattr(getattr(fn, "ASTSource", None), "frontend_kind", "triton") != "triton"
            or not supports_target(backend.target.arch) or _capture_state() is not False or knobs.ascend.compile_only):
        return baseline()
    if binding and "bound" in binding:
        bound, specialization, raw_options = binding["bound"], binding["specialization"], binding["options"]
    else:
        bound, specialization, raw_options = fn.device_caches[device][4](*args, **kwargs)
    if binding is not None:
        binding.update(bound=bound, specialization=specialization, options=raw_options)
    if callable(grid):
        grid = grid(bound)
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3 or any(
            type(n) is not int or not 0 < n <= 2147483647 for n in grid):
        return baseline()
    extents = tuple(grid) + (1, ) * (3 - len(grid))
    axis = kwargs.get("block_batching_axis", -1)
    if max(extents) == 1 or type(axis) is int and 0 <= axis < 3 and extents[axis] == 1:
        # No two programs can share a group. Keep the ordinary JIT cache key,
        # including its runtime scalar/pointer specialization policy.
        return baseline()
    # Treat grids within one vector-core wave as already tuned, for VV and CV.
    # Decide before inspecting layouts or compiling anything to discover mode.
    if math.prod(extents) <= _available_vector_cores(fn, device):
        return baseline()
    arguments = {
        name: _argument(value)
        for (name, value), spec in zip(bound.items(), specialization)
        if spec[0] != "constexpr"
    }
    # dtype-only warmup uses MockTensor, which has no real storage/layout.
    if warmup and any(value["kind"] == "unsupported" for value in arguments.values()):
        return baseline()
    family = None
    if any(type(arg.get("value")) is int for arg in arguments.values()):
        # The input TTIR depends on the ordinary JIT specialization and
        # compiler options. The decision below still includes grid and layout.
        key = ("block_auto_data_arguments", fn.cache_key, tuple(specialization), str(raw_options))
        known = fn.device_caches[device][1].get(key)
        if known is None:
            family = key
        else:
            _generalize_data_arguments(arguments, known)
    contract = dict(grid=extents, arguments=arguments, argument_order=list(arguments),
                    core_floor=os.getenv("TA_BLOCK_BATCHING_CORE_FLOOR"), device_limit=os.getenv("NPU_DEVICE_LIMIT"))
    # Inject the public default before JIT cache selection and the bundle hook.
    # Concrete compilation stages still receive numeric factors only.
    # Raw option order participates in the in-memory JIT key. Canonicalize our
    # keys so an omitted factor and an explicit "auto" share the same bundle.
    result = {
        key: value
        for key, value in kwargs.items()
        if key not in ("block_batching_factor", "block_batching_grid", "block_auto_contract")
    }
    result.update(block_batching_factor="auto", block_batching_grid=extents,
                  block_auto_contract=json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return result, grid, family


def _annotate_launch_grid(kwargs, grid, *, bind=None):
    """Attach launch extents before cache selection; return the launch grid.

    Automatic axis selection needs callable extents as well as static ones.
    The batching continuation binds arguments only for actual launches, keeping
    warmup callbacks unevaluated. Returning the resolved value also keeps
    reuse and launch from invoking the callback a second time.
    """
    factor = kwargs.get("block_batching_factor", 1)
    # An explicit axis is already selected; launch extents must not split
    # the candidate or its baseline cache, for static or callable grids.
    if (factor == 1 or "block_batching_grid" in kwargs or kwargs.get("block_batching_axis", -1) != -1):
        return grid
    if callable(grid):
        if bind is None or type(factor) is not int or factor <= 1:
            return grid
        grid = grid(bind())
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3:
        return grid
    extents = [*grid, *((1, ) * (3 - len(grid)))]
    if all(type(extent) is int and extent > 0 for extent in extents):
        kwargs["block_batching_grid"] = tuple(extents)
    return grid


class _BaselineFuture:
    """Expose an asynchronously compiled bundle's F1 through the ordinary cache."""

    def __init__(self, future, cache, key):
        self.future, self.cache, self.key = future, cache, key

    def result(self):
        kernel = self.future.result()
        baseline = getattr(kernel, "baseline", kernel)
        self.cache[self.key] = baseline
        return baseline


def _auto_configuration():
    from triton import knobs
    # Use the same live native environment reader as Triton's knobs. Avoid
    # repeatedly encoding keys and handling missing entries in os.environ.
    return (os.getpid(), knobs.getenv("NPU_DEVICE_LIMIT"), knobs.getenv("TA_BLOCK_BATCHING_CORE_FLOOR"),
            knobs.getenv("ASCEND_HOME_PATH"), knobs.ascend.npu_compiler_path, knobs.cache.dir,
            knobs.ascend.compile_only, knobs.compilation.always_compile, knobs.compilation.override)


def _resolved_f1(kernel):
    if isinstance(kernel, BatchKernel):
        return kernel.candidate is None and kernel._ready and hasattr(kernel, "block_auto_selection")
    # Frontend/toolchain refusals can return an ordinary CompiledKernel directly.
    return (getattr(kernel, "_initialization_complete", False)
            and getattr(getattr(kernel, "metadata", None), "block_batching_factor", None) == 1)


class _CachedBaseline:
    """A resolved automatic F1, owned and invalidated by the ordinary JIT cache."""

    __slots__ = ("kernel", "baseline", "launch_state", "key", "cached", "grid", "configuration")

    def __init__(self, kernel, key, cached, grid, configuration):
        self.kernel, self.key, self.cached = kernel, key, cached
        self.baseline = getattr(kernel, "baseline", kernel)
        self.launch_state = kernel._local if isinstance(kernel, BatchKernel) else None
        self.grid = tuple(grid) + (1, ) * (3 - len(grid))
        self.configuration = configuration

    def matches(self, kernels, grid):
        return (type(grid) in (tuple, list) and 1 <= len(grid) <= 3 and all(type(n) is int for n in grid)
                and tuple(grid) + (1, ) * (3 - len(grid)) == self.grid and kernels.get(self.key) is self.cached
                and (self.launch_state is None or self.kernel.candidate is None)
                and self.configuration == _auto_configuration())


class _BatchLaunchHandler:
    """Block-batching policy behind the existing backend JIT continuation."""

    def run(self, fn, args, kwargs, grid, warmup, device, stream, backend, jit_tail):
        binding = {}
        kernels, cache = fn.device_caches[device][:2]
        automatic = kwargs.get("block_batching_factor",
                               "auto") == "auto" and "block_batching_factor" not in fn.arg_names
        f1_decisions = cache.get("block_auto_f1")
        if automatic and f1_decisions:
            from .reuse.config import enabled
            from triton import knobs
            from triton.runtime.autotuner import _autotuning_kernel
            from triton.runtime.jit import compute_cache_key

            if (not enabled() and not knobs.ascend.compile_only
                    and not ("block_batching_factor" not in kwargs and _autotuning_kernel.get() is fn.fn)):
                bound, specialization, raw = fn.device_caches[device][4](*args, **kwargs)
                if callable(grid):
                    grid = grid(bound)
                baseline_key = compute_cache_key(cache, specialization, _baseline_options(raw))
                entry = f1_decisions.get(baseline_key)
                if entry is not None and entry.matches(kernels, grid):
                    # Keep ordinary JIT global checks, hooks, stream and argument
                    # forwarding. No launch contract, JSON, compiler preparation
                    # or candidate guard belongs on a cached baseline launch.
                    capture = _capture_state() is not False
                    jit_tail(args, _baseline_options(kwargs), grid if capture else entry.grid, warmup, device, stream,
                             bound=bound, specialization=specialization, raw_options=_baseline_options(raw),
                             prepared=entry.baseline, memory_key=baseline_key)
                    if capture:
                        return entry.baseline
                    if not warmup and entry.launch_state is not None:
                        entry.launch_state.launch = entry.grid
                    return entry.kernel
                binding.update(bound=bound, specialization=specialization, options=raw)
        if (automatic and type(grid) in (tuple, list) and 1 <= len(grid) <= 3
                and all(type(n) is int and 0 < n <= 2147483647 for n in grid)):
            blocks = math.prod(grid)
            saved = cache.get("block_auto_vector_cores")
            # A matching F1 above already checked its exact grid and limits.
            # Other launches keep the small-grid bypass without new queries.
            if blocks == 1 or (saved is not None and blocks <= saved[1] and saved[0] == os.getenv("NPU_DEVICE_LIMIT")):
                from .reuse.config import enabled

                if not enabled():
                    prepared = dict(bound=binding["bound"], specialization=binding["specialization"],
                                    raw_options=_baseline_options(binding["options"])) if binding else {}
                    return jit_tail(args, _baseline_options(kwargs), grid, warmup, device, stream, **prepared)
        kwargs, grid, family = _prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=binding)
        if binding and kwargs.get("block_batching_factor", 1) == 1:
            return jit_tail(args, kwargs, grid, warmup, device, stream, bound=binding["bound"],
                            specialization=binding["specialization"], raw_options=_baseline_options(binding["options"]))
        # Preserve pre-run hooks, cache identity and single callback evaluation
        # without adding a hook to the common JIT frontend.
        bind = None if warmup else lambda: fn.device_caches[device][4](*args, **kwargs)[0]
        grid = _annotate_launch_grid(kwargs, grid, bind=bind)
        # Compilation and selection bookkeeping shares the per-device key-cache
        # lifetime; executable handles remain in the native kernel cache.
        if "block_batching_factor" not in fn.arg_names and kwargs.get("block_batching_factor", 1) != 1:
            kwargs = backend.prepare_block_compile_options(kwargs, cache=fn.device_caches[device][1])
        from .reuse.config import enabled

        if enabled():
            from .reuse.bridge import get_handler

            return get_handler().run(fn, args, kwargs, grid, warmup, device, stream, backend, jit_tail)
        if kwargs.get("block_batching_factor") == "auto":
            cache = fn.device_caches[device][1]
            # Keep launch contracts out of ordinary specialization reuse. Once
            # a family is known to contain CV work, retain its grid-dependent
            # decisions without splitting every VV shape into a new compilation.
            memory_key = None
            baseline_key = None
            grid_key = None
            if binding:
                from triton.runtime.jit import compute_cache_key

                baseline_key = compute_cache_key(fn.device_caches[device][1], binding["specialization"],
                                                 _baseline_options(binding["options"]))
                # Ordinary kernels and automatic bundles must never shadow each
                # other when the same specialization crosses the core boundary.
                configuration = _auto_configuration()
                memory_key = baseline_key + ":block_auto:" + repr(configuration)
                grid_key = ("block_auto_cache_grid", memory_key)
                selected_grid = cache.get(grid_key)
                if selected_grid is not None and selected_grid != kwargs["block_batching_grid"]:
                    # CV factor selection depends on occupancy. Keep a decision
                    # per grid, while VV retains ordinary specialization reuse.
                    memory_key = f"{memory_key}:block_auto_cache_grid={kwargs['block_batching_grid']}"
            prepared_binding = {}
            if binding:
                raw = dict(binding["options"])
                raw.update({k: v for k, v in kwargs.items() if k not in binding["bound"]})
                prepared_binding = dict(bound=binding["bound"], specialization=binding["specialization"],
                                        raw_options=raw)
            kernel = jit_tail(args, kwargs, grid, warmup, device, stream, memory_key=memory_key, **prepared_binding,
                              initialize=lambda kernel: initialize_auto_kernel(cache, kernel))
            if baseline_key is not None and kernel is not None:
                # A warmed automatic launch must also make its complete F1
                # executable available to plain launches, including capture.
                kernels = fn.device_caches[device][0]
                baseline = (_BaselineFuture(kernel, kernels, baseline_key) if hasattr(kernel, "result") else getattr(
                    kernel, "baseline", kernel))
                kernels.setdefault(baseline_key, baseline)
            if grid_key is not None and getattr(kernel, "block_auto_cache_grid", None) is not None:
                cache.setdefault(grid_key, kernel.block_auto_cache_grid)
            if family is not None and isinstance(kernel, BatchKernel) and hasattr(kernel, "block_auto_data_arguments"):
                fn.device_caches[device][1][family] = kernel.block_auto_data_arguments
            if baseline_key is not None and kernels.get(memory_key) is not None and _resolved_f1(kernel):
                # A failed candidate already resolves to F1 in this JIT entry.
                # Share that entry's lifetime without persisting failures or
                # bypassing guards of a still-available candidate.
                cache.setdefault("block_auto_f1",
                                 {})[baseline_key] = _CachedBaseline(kernel, memory_key, kernels.get(memory_key), grid,
                                                                     configuration)
            return kernel
        return jit_tail(args, kwargs, grid, warmup, device, stream)


_launch_handler = _BatchLaunchHandler()


def get_launch_handler():
    return _launch_handler


def initialize_auto_kernel(cache, kernel):
    """Initialize each cached decision once, preserving its grid and diagnostics."""
    if isinstance(kernel, BatchKernel) and hasattr(kernel, "block_auto_selection"):
        initialized_key = ("block_auto_initialized", kernel)
        initialized = cache.get(initialized_key)
        if initialized is not None:
            return initialized
        kernel._init_handles()
        # Initialization may fail or replace a candidate with its baseline.
        # Remember the resolved object only after initialization succeeds.
        cache[initialized_key] = kernel
    else:
        kernel._init_handles()
    return kernel


# Select a complete executable after grid, capture and guard checks.
def _core_floor():
    """Minimum merged task count for the supported AIV-only candidates.

    Batching validates final execution mode as AIV, so its scheduling floor
    must use available vector cores rather than cube cores. Device limits
    remain owned and validated by the device interface. An explicit override
    is honored only after that validation; zero disables the floor.
    """
    from triton.runtime import driver
    available_aiv = driver.active.utils.get_aivector_core_num()
    override = os.getenv("TA_BLOCK_BATCHING_CORE_FLOOR")
    return int(override) if override is not None else available_aiv


def _batched_blocks(grid, axis, factor):
    batched = list(grid)
    batched[axis] = (grid[axis] + factor - 1) // factor
    return batched[0] * batched[1] * batched[2]


def _reduces_blocks(grid, axis, factor):
    """Whether batching this axis reduces the flattened block count."""
    return _batched_blocks(grid, axis, factor) < _batched_blocks(grid, axis, 1)


def candidate_launch_refusal(request, report, grid, preserve_grid, capture, *, cv):
    """Return a refusal or None, preserving lazy queries and refusal precedence.

    The caller queries capture only after finding a candidate. The core query
    remains lazy: earlier refusals must not read device/environment state.
    Report reads intentionally retain their existing timing; isolating public
    reports from execution is a separate behavior change.
    """
    if cv and grid[report["selected_axis"]] % request.factor:
        # VV uses lane masks for tails; CV still requires complete groups.
        return "CV_GRID_NOT_DIVISIBLE"
    if not preserve_grid and not _reduces_blocks(grid, report["selected_axis"], request.factor):
        return "GRID_NOT_REDUCED"
    # Manual and automatic CV use the same gates; only VV keeps the core floor.
    if (not cv
            and _batched_blocks(grid, report["selected_axis"], 1 if preserve_grid else request.factor) < _core_floor()):
        return "GRID_BELOW_CORE_FLOOR"
    if capture is not False:
        return "CAPTURE_BASELINE" if capture else "CAPTURE_QUERY_UNAVAILABLE"
    return None


class BatchKernel:
    """CompiledKernel-compatible facade selecting a complete variant per call."""

    def __init__(self, baseline, candidate, request, report, positions, *, publish_manifest=True):
        self.baseline, self.candidate = baseline, candidate
        self._vv_mode = report.get("cv_mode") == "disabled"
        if self._vv_mode:
            report = deepcopy(report)
        self.request, self.block_batching = request, report
        self.positions = positions
        self._preserve_grid = (validate_vv_loop_contract(candidate.metadata._asdict())
                               if candidate is not None else False)
        self._contract = (ExecutionContract.from_validated_candidate(
            candidate, request, report, positions, self._preserve_grid) if candidate is not None else None)
        # Legacy performance diagnostics inspect this evaluator. Dispatch and
        # ownership stay in the common contract; this is an alias, not a copy.
        self._guard = self._contract.guard if self._contract is not None and not self._vv_mode else None
        self._lock = threading.RLock()
        self._ready = False
        self._local = threading.local()
        self._set_primary(candidate if candidate is not None else baseline)
        if publish_manifest:
            self.publish_manifest()

    def _set_primary(self, kernel):
        self._primary = kernel
        self.hash = kernel.hash
        fields = dict(kernel.metadata._asdict(), block_batching=self.block_batching)
        self.metadata = namedtuple("BatchKernelMetadata", sorted(fields))(**fields)

    def publish_manifest(self):
        from triton.runtime.cache import get_cache_manager
        manifest = {
            "version": 1, "baseline_hash": self.baseline.hash, "candidate_hash":
            self.candidate.hash if self.candidate is not None else None, "request":
            {"factor": self.request.factor, "axis": self.request.axis}, "report": self.block_batching
        }
        payload = json.dumps(manifest, sort_keys=True)
        identity = hashlib.sha256(payload.encode()).hexdigest()
        manager = get_cache_manager(identity)
        # The identity is the digest of this payload, so an entry already stored
        # under that key is byte-identical. Writing it again would still swap the
        # inode and bump mtime, which strict AOT cache inventories compare and
        # report as a modified artifact. get_file() is the CacheManager contract;
        # has_file() exists on FileCacheManager alone, and refusal bundles still
        # publish under a custom manager.
        if manager.get_file("block_batching.bundle.json") is None:
            manager.put(payload, "block_batching.bundle.json")

    def __getattr__(self, name):
        return getattr(self._primary, name)

    @property
    def last_launch(self):
        result = getattr(self._local, "launch", {"runtime_status": "NOT_LAUNCHED"})
        if type(result) is tuple:
            # A cached F1 records only its current grid. Build the diagnostic
            # mapping on demand, rather than allocating it on every launch.
            result = dict(runtime_status="BASELINE_SELECTED", owner="baseline", requested_factor=self.request.factor,
                          applied_factor=1, selected_axis=self.block_batching.get("selected_axis"),
                          original_grid=result, batch_grid=result, reason=self.block_batching.get("reason"),
                          plan_id=self.hash, grouping="programs")
            self._local.launch = result
        if self._vv_mode:
            return deepcopy(result)
        return result

    def _init_handles(self):
        with self._lock:
            if self._ready:
                return
            # Capture cannot trigger loading a new guarded variant. A normal
            # eager warmup initializes both complete handles beforehand.
            if _capture_state() and getattr(self.baseline, "_run", None) is None:
                raise RuntimeError("warm up the block batching baseline before graph capture")
            self.baseline._init_handles()
            if self.candidate is not None:
                from triton.runtime.errors import OutOfResources
                try:
                    self.candidate._init_handles()
                except (OutOfResources, NotImplementedError) as error:
                    if isinstance(error,
                                  NotImplementedError) and not getattr(error, 'ascend_launcher_abi_mismatch', False):
                        raise
                    self.block_batching.update(compile_status="REJECTED", reason=str(error), owner="none")
                    self.candidate = None
                    self._contract = None
                    self._set_primary(self.baseline)
            self._ready = True

    @property
    def run(self):
        self._init_handles()
        return self._dispatch

    def launch_metadata(self, grid, stream, *arguments):
        # Hooks are constructed in _dispatch, after actual variant selection.
        return None

    def _dispatch(self, *launch):
        from triton import knobs
        grid = tuple(integer(x) for x in launch[:3])
        if any(x < 0 or x > I32_MAX for x in grid):
            raise ValueError("original grid must contain nonnegative i32 extents")
        if any(x == 0 for x in grid):
            self._local.launch = {"runtime_status": "EMPTY_GRID", "applied_factor": 1, "original_grid": grid}
            return
        selected = self.baseline
        reason = self.block_batching.get("reason", "CANDIDATE_UNAVAILABLE")
        accepted = False
        arguments = launch[9:]
        contract = self._contract
        if self.candidate is not None:
            capture = _capture_state()
            live = contract._legacy_report
            request = contract._legacy_request if live is not None else contract
            report = live if live is not None else {'selected_axis': contract.axis}
            reason = candidate_launch_refusal(request, report, grid, contract.preserve_grid, capture,
                                              cv=_is_cv_report(live) if live is not None else False)
            if reason is None:
                accepted, reason = contract.guard([arguments[index] for index in contract.positions], grid)
                if accepted:
                    selected = contract.candidate
        # Never mix baseline function/metadata/workspace/layout with candidate.
        forwarded = list(launch)
        forwarded[4], forwarded[5] = selected.function, selected.packed_metadata
        forwarded[6] = selected.launch_metadata(grid, launch[3], *arguments)
        result = selected.run(*forwarded)
        requested_factor = contract.factor if contract is not None else self.request.factor
        preserve_grid = contract.preserve_grid if contract is not None else self._preserve_grid
        axis = contract.axis if contract is not None else self.block_batching.get("selected_axis")
        factor = requested_factor if accepted else 1
        batch_grid = list(grid)
        if accepted and not preserve_grid:
            batch_grid[axis] = (grid[axis] + factor - 1) // factor
        self._local.launch = {
            "runtime_status": "APPLIED" if accepted else "BASELINE_SELECTED", "owner":
            "block_batching" if accepted else "baseline", "requested_factor": requested_factor, "applied_factor":
            factor, "selected_axis": axis, "original_grid": grid, "batch_grid": tuple(batch_grid), "reason": reason,
            "plan_id": self.hash
        }
        self._local.launch['grouping'] = 'loop_iterations' if accepted and preserve_grid else 'programs'
        if knobs.ascend.compile_only:
            self._local.launch.update(runtime_status="NOT_LAUNCHED", reason="COMPILE_ONLY")
        return result

    def __getitem__(self, grid):

        def runner(*args, stream=None):
            from triton import knobs
            from triton.runtime import driver
            self._init_handles()
            if stream is None:
                stream = driver.active.get_current_stream(driver.active.get_current_device())
            return self.run(*grid, stream, self.function, self.packed_metadata, None, knobs.runtime.launch_enter_hook,
                            knobs.runtime.launch_exit_hook, *args)

        return runner


# Runtime memory and arithmetic guards

I32_MAX = (1 << 31) - 1


class GuardFailure(ValueError):
    """An unestablished proof, converted to a refusal by guard entry points."""


@dataclass(frozen=True)
class Affine:
    offset: int
    # The v1 element domain is fixed at [grid0, grid1, grid2, extent]. Byte
    # domains are N-dimensional and must always pass their own width.
    coefficients: tuple = (0, 0, 0, 0)

    @property
    def uniform(self):
        return not any(self.coefficients)

    def add(self, other, sign=1):
        # zip would truncate to the shorter operand and silently drop the
        # remaining coefficients. Under-counting a dimension under-estimates
        # the proved address range, so refuse the proof instead.
        if len(self.coefficients) != len(other.coefficients):
            raise GuardFailure("AFFINE_DIMENSION_MISMATCH")
        return Affine(self.offset + sign * other.offset,
                      tuple(a + sign * b for a, b in zip(self.coefficients, other.coefficients)))

    def scale(self, scale):
        return Affine(self.offset * scale, tuple(c * scale for c in self.coefficients))

    def bounds(self, counts):
        if len(counts) != len(self.coefficients):
            raise GuardFailure("AFFINE_DIMENSION_MISMATCH")
        lo = hi = self.offset
        for coefficient, count in zip(self.coefficients, counts):
            delta = coefficient * (count - 1)
            lo += min(0, delta)
            hi += max(0, delta)
        return lo, hi


def integer(value):
    if isinstance(value, bool):
        raise GuardFailure("BOOLEAN_INDEX")
    try:
        return operator.index(value)
    except TypeError as error:
        raise GuardFailure("NON_INTEGER_INDEX") from error


def checked(lo, hi, bits=64, unsigned=False):
    minimum = 0 if unsigned else -(1 << (bits - 1))
    maximum = (1 << bits) - 1 if unsigned else (1 << (bits - 1)) - 1
    if lo < minimum or hi > maximum or lo > hi:
        raise GuardFailure("INDEX_OVERFLOW")
    return lo, hi


def positive_span(dimensions, span, is_exclusive, overlap_reason):
    for stride, count in dimensions:
        if stride < 0:
            raise GuardFailure("NEGATIVE_STRIDE")
        if count > 1 and stride == 0 and is_exclusive():
            raise GuardFailure(overlap_reason)
    for stride, count in sorted((s, n) for s, n in dimensions if n > 1 and s):
        if is_exclusive() and stride <= span:
            raise GuardFailure(overlap_reason)
        span += stride * (count - 1)
    return span


def check_write_alias(ranges):
    for i, (lo, hi, write) in enumerate(ranges):
        for a, b, other_write in ranges[:i]:
            if (write or other_write) and lo < b and a < hi:
                raise GuardFailure("WRITE_ALIAS")


def _pointer(value):
    return integer(value.data_ptr()) if hasattr(value, "data_ptr") else integer(value)


def _grid(grid):
    grid = tuple(integer(n) for n in grid)
    if len(grid) != 3 or any(n < 0 or n > I32_MAX for n in grid):
        raise GuardFailure("GRID_OUT_OF_RANGE")
    return grid


def _check_request(guard, arguments, grid, factor):
    axis = guard["axis"]
    unified = guard["version"] == 3
    if (type(axis) is not int or axis not in (0, 1, 2) or type(factor) is not int or factor < 2
            or (unified and factor > 64)):
        raise GuardFailure("INVALID_BATCH_REQUEST")
    loop = iteration_schedule(guard, factor) if unified else None
    if loop is not None:
        check_iteration_arithmetic(loop, arguments, grid, factor)
    tasks = 1
    for d, n in enumerate(grid):
        tasks *= (n + factor - 1) // factor if d == axis and loop is None else n
    if tasks > I32_MAX:
        raise GuardFailure("G0_TASK_COUNT_OVERFLOW")


def _check_element_accesses(guard, arguments, grid):
    ranges = []
    for access in guard["accesses"]:
        lo, hi = Domain(arguments, grid).access(access)
        pointer = _pointer(arguments[access["root"]])
        width = access["bytes"]
        if width not in (2, 4) or pointer <= 0:
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
        start, end = pointer + lo * width, pointer + (hi + 1) * width
        checked(start, end, 64, unsigned=True)
        if end <= start:
            raise GuardFailure("INVALID_MEMORY_INTERVAL")
        ranges.append((start, end, access["write"]))
    return ranges


class Domain:

    def __init__(self, arguments, grid):
        self.arguments = arguments
        self.grid = grid
        self.extent = None
        self.checks = []

    def expression(self, node):
        if not isinstance(node, list) or not node:
            raise GuardFailure("INVALID_GUARD_EXPRESSION")
        op = node[0]
        if op == "arg":
            value = integer(self.arguments[node[1]])
            checked(value, value, node[2])
            result = Affine(value)
        elif op == "const":
            checked(node[1], node[1], node[2])
            result = Affine(node[1])
        elif op == "grid":
            result = Affine(self.grid[node[1]])
        elif op == "pid":
            coeff = [0, 0, 0, 0]
            coeff[node[1]] = 1
            result = Affine(0, tuple(coeff))
        elif op == "range":
            extent = node[2] - node[1]
            if extent <= 0 or (self.extent is not None and self.extent != extent):
                raise GuardFailure("INCOMPATIBLE_INDEX_RANGES")
            self.extent = extent
            result = Affine(node[1], (0, 0, 0, 1))
        elif op in ("addi", "subi", "muli"):
            lhs, rhs = self.expression(node[2]), self.expression(node[3])
            if op == "muli":
                if not lhs.uniform and not rhs.uniform:
                    raise GuardFailure("NON_AFFINE_ADDRESS")
                result = rhs.scale(lhs.offset) if lhs.uniform else lhs.scale(rhs.offset)
            else:
                result = lhs.add(rhs, -1 if op == "subi" else 1)
            self.checks.append((result, node[1]))
        elif op in ("extsi", "extui", "trunci"):
            result = self.expression(node[2])
            # The v0 proof permits unsigned extension only for nonnegative
            # values, and truncation only when it does not change the value.
            self.checks.append((result, node[1]))
            if op == "extui":
                self.checks.append((result, -node[1]))
        else:
            raise GuardFailure("UNSUPPORTED_GUARD_EXPRESSION")
        return result

    def access(self, access):
        address = self.expression(access["offset"])
        counts = [*self.grid, self.extent or 1]
        dimensions = None
        mask = access["mask"]
        if mask is not None:
            if mask[0] != "lt":
                raise GuardFailure("UNSUPPORTED_ACCESS_MASK")
            index, limit = self.expression(mask[1]), self.expression(mask[2])
            counts[3] = self.extent or 1
        # A mask can trim the proof domain only after its source arithmetic
        # is proved nonwrapping on the full original domain. Otherwise a
        # wrapped large PID could satisfy a predicate assumed to be false.
        for expression, bits in self.checks:
            lo, hi = expression.bounds(counts)
            checked(lo, hi, abs(bits), unsigned=bits < 0)
        if mask is not None:
            if (not limit.uniform or limit.offset <= 0 or index.offset < 0 or any(c < 0 for c in index.coefficients)
                    or index.coefficients[3] != 1):
                raise GuardFailure("UNSUPPORTED_MASK_DOMAIN")
            bound = limit.offset - index.offset
            if bound <= 0:
                raise GuardFailure("EMPTY_ACCESS_DOMAIN")
            columns = [axis for axis in range(3) if index.coefficients[axis]]
            if len(columns) > 1:
                raise GuardFailure("MULTI_AXIS_MASK")
            if columns:
                column_axis = columns[0]
                block = counts[3]
                if index.coefficients[column_axis] != block:
                    raise GuardFailure("NON_CONTIGUOUS_COLUMN_DOMAIN")
                if address.coefficients[column_axis] != address.coefficients[3] * block:
                    raise GuardFailure("MASK_ADDRESS_DOMAIN_MISMATCH")
                total_columns = min(bound, self.grid[column_axis] * block)
                counts[column_axis] = min(self.grid[column_axis], (bound + block - 1) // block)
                counts[3] = min(block, bound)
                dimensions = [(address.coefficients[a], self.grid[a]) for a in range(3) if a != column_axis]
                dimensions.append((address.coefficients[3], total_columns))
            else:
                counts[3] = min(counts[3], bound)
        if self.extent is not None and address.coefficients[3] != 1:
            raise GuardFailure("NON_UNIT_COLUMN_STRIDE")
        if dimensions is None:
            dimensions = list(zip(address.coefficients, counts))
        span = positive_span(dimensions, 0, lambda: access["write"], "OVERLAPPING_BLOCK_WRITES")
        # Read-only zero-stride dimensions are shared accesses, not extra work.
        end = address.offset + span
        checked(address.offset, end)
        return address.offset, end


class ByteDomain:

    def __init__(self, arguments, grid, access):
        self.arguments, self.grid, self.access = arguments, grid, access
        self.shape = tuple(integer(n) for n in access.get("shape", ()))
        if len(self.shape) > 8 or any(n <= 0 for n in self.shape):
            raise GuardFailure("UNSUPPORTED_ACCESS_RANK")
        self.checks = []
        self.budget = 1024
        self.loop_axes = {}
        # Program axes that a loop reparameterized away; see the lower-bound
        # handling below.
        self.absorbed = {}
        loops = access.get("loops", ())
        if not isinstance(loops, (tuple, list)) or len(loops) > 8:
            raise GuardFailure("INVALID_LOOP_DOMAIN")
        counts = []
        for loop in loops:
            identity = integer(loop["id"])
            if identity < 0 or identity in self.loop_axes:
                raise GuardFailure("INVALID_LOOP_DOMAIN")
            # Bounds may mention a quotient/remainder of an unmerged program
            # axis. Register its split BEFORE evaluating those expressions.
            # No nested IV is invented: unsupported outer captures still fail.
            domain = ByteDomain(arguments, grid, {
                "shape": [],
                "pointer_checks": [loop[name] for name in ("lower", "upper", "step")],
            })
            # A program-axis loop starts at pid*R by definition, so its lower
            # bound is not a scalar. The VV absorbed-axis rule below still
            # requires a uniform upper bound; ordinary CV loops may instead
            # use an affine upper envelope over all original programs.
            lower = domain.expression(loop["lower"])
            upper_expr = domain.expression(loop["upper"])
            step_expr = domain.expression(loop["step"])
            if not step_expr.uniform:
                raise GuardFailure("NON_UNIFORM_LOOP_DOMAIN")
            for value, bits in domain.checks:
                checked(*value.bounds(domain.full), bits)
            upper_lo, upper = upper_expr.bounds(domain.full)
            step = step_expr.offset
            bits = self.bits(loop["bits"])
            if step <= 0:
                raise GuardFailure("UNPROVEN_POSITIVE_LOOP_STEP")
            stride, absorbed = step, None
            if not lower.uniform:
                # lower = p*R with step = G*R. Then p runs over every residue
                # class, so the induction variable takes exactly the values
                # off + R*m below the upper bound -- one axis of stride R, not
                # a program axis crossed with a trip axis. Modelling it as the
                # cross product would admit (p, k) pairs that never happen and
                # push the proved address range a whole step past the buffer.
                axes = [a for a, c in enumerate(lower.coefficients) if c]
                rows = lower.coefficients[axes[0]] if len(axes) == 1 else 0
                if (not upper_expr.uniform or rows <= 0 or axes[0] >= 3 or step != grid[axes[0]] * rows):
                    raise GuardFailure("NON_UNIFORM_LOOP_DOMAIN")
                stride, absorbed = rows, axes[0]
            checked(min(lower.offset, upper_lo), max(lower.offset, upper), bits)
            # With an affine upper bound this box is a SUPERSET of every
            # actual (program, iv) pair. Do not use it to erase masks or infer
            # independence. The byte interval, write injection and alias
            # checks below must all succeed on the larger box.
            count = max(0, (upper - lower.offset + stride - 1) // stride)
            # Keep the original induction increment representable as well.
            checked(lower.offset, lower.offset + count * stride, bits)
            position = 3 + len(self.shape) + len(counts)
            self.loop_axes[identity] = (position, lower.offset, stride, bits)
            if absorbed is not None:
                self.absorbed[absorbed] = identity
            counts.append(count)
        self.loop_counts = tuple(counts)
        self.program_splits = {}
        splits = {}
        budget = 1024

        def collect(node):
            nonlocal budget
            budget -= 1
            if budget < 0:
                raise GuardFailure("ANALYSIS_BUDGET_EXCEEDED")
            if not isinstance(node, list) or not node:
                return
            if node[0] in ("pid_div", "pid_rem"):
                if len(node) != 4 or self.bits(node[3]) != 32:
                    raise GuardFailure("INVALID_PROGRAM_SPLIT")
                axis, divisor = integer(node[1]), integer(node[2])
                if not 0 <= axis < 3 or not 0 < divisor <= I32_MAX:
                    raise GuardFailure("INVALID_PROGRAM_SPLIT")
                if axis in splits and splits[axis] != divisor:
                    raise GuardFailure("INCOMPATIBLE_PROGRAM_SPLITS")
                splits[axis] = divisor
                return
            for operand in node:
                if isinstance(operand, list):
                    collect(operand)

        loop_bounds = [loop[name] for loop in loops for name in ("lower", "upper", "step")]
        for node in (access.get("offset"), access.get("mask"), *access.get("pointer_checks", ()), *loop_bounds):
            collect(node)
        full = [*grid, *self.shape, *counts]
        for axis, divisor in sorted(splits.items()):
            if grid[axis] % divisor:
                raise GuardFailure("NON_RECTANGULAR_PROGRAM_SPLIT")
            self.program_splits[axis] = (divisor, len(full))
            full[axis] //= divisor
            full.append(divisor)
        self.full = tuple(full)

    def constant(self, value):
        return Affine(value, (0, ) * len(self.full))

    @staticmethod
    def bits(value):
        if type(value) is not int or value not in (1, 32, 64):
            raise GuardFailure("INVALID_INDEX_WIDTH")
        return value

    def expression(self, node):
        self.budget -= 1
        if self.budget < 0:
            raise GuardFailure("ANALYSIS_BUDGET_EXCEEDED")
        if not isinstance(node, list) or not node:
            raise GuardFailure("INVALID_GUARD_EXPRESSION")
        name = node[0]
        if name in ("arg", "const"):
            value = integer(self.arguments[node[1]]) if name == "arg" else integer(node[1])
            checked(value, value, self.bits(node[2]))
            return self.constant(value)
        if name == "grid":
            axis = integer(node[1])
            if not 0 <= axis < 3:
                raise GuardFailure("INVALID_PROGRAM_AXIS")
            return self.constant(self.grid[axis])
        if name == "iv":
            identity = integer(node[1])
            if identity not in self.loop_axes:
                raise GuardFailure("UNSUPPORTED_LOOP_CAPTURE")
            axis, lower, step, bits = self.loop_axes[identity]
            if self.bits(node[2]) != bits:
                raise GuardFailure("INVALID_LOOP_DOMAIN")
            coefficients = [0] * len(self.full)
            coefficients[axis] = step
            return Affine(lower, tuple(coefficients))
        if name in ("pid", "coord"):
            axis = integer(node[1]) + (3 if name == "coord" else 0)
            if name == "pid" and not 0 <= axis < 3:
                raise GuardFailure("INVALID_PROGRAM_AXIS")
            if name == "coord" and (not 3 <= axis < 3 + len(self.shape) or self.full[axis] != integer(node[2])):
                raise GuardFailure("INVALID_LOCAL_AXIS")
            coefficients = [0] * len(self.full)
            if name == "pid" and axis in self.program_splits:
                divisor, remainder_axis = self.program_splits[axis]
                coefficients[axis] = divisor
                coefficients[remainder_axis] = 1
            else:
                coefficients[axis] = 1
            return Affine(0, tuple(coefficients))
        if name in ("pid_div", "pid_rem"):
            axis, divisor = integer(node[1]), integer(node[2])
            if axis not in self.program_splits or self.program_splits[axis][0] != divisor:
                raise GuardFailure("INVALID_PROGRAM_SPLIT")
            coefficients = [0] * len(self.full)
            coefficients[axis if name == "pid_div" else self.program_splits[axis][1]] = 1
            return Affine(0, tuple(coefficients))
        if name in ("minsi", "maxsi"):
            lhs, rhs = self.expression(node[2]), self.expression(node[3])
            if not lhs.uniform or not rhs.uniform:
                raise GuardFailure("NON_UNIFORM_SCALAR_BOUND")
            result = self.constant((min if name == "minsi" else max)(lhs.offset, rhs.offset))
            self.checks.append((result, self.bits(node[1])))
            return result
        if name in ("addi", "subi", "muli"):
            lhs, rhs = self.expression(node[2]), self.expression(node[3])
            if name == "muli":
                if not lhs.uniform and not rhs.uniform:
                    raise GuardFailure("NON_AFFINE_ADDRESS")
                result = rhs.scale(lhs.offset) if lhs.uniform else lhs.scale(rhs.offset)
            else:
                result = lhs.add(rhs, -1 if name == "subi" else 1)
            self.checks.append((result, self.bits(node[1])))
            return result
        if name in ("extsi", "extui", "trunci"):
            result = self.expression(node[2])
            if name == "extui":
                source_bits = self.bits(node[3])
                lo, hi = result.bounds(self.full)
                if lo < 0 <= hi:
                    raise GuardFailure("NON_AFFINE_UNSIGNED_EXTENSION")
                if hi < 0:
                    result = result.add(self.constant(1 << source_bits))
            self.checks.append((result, self.bits(node[1])))
            return result
        raise GuardFailure("UNSUPPORTED_GUARD_EXPRESSION")

    def predicates(self, mask):
        if mask is None or mask == ["unknown"]:
            return []
        if mask == ["true"]:
            return []
        if mask == ["false"]:
            return [("false", None, None, 0)]
        if mask[0] == "and":
            return self.predicates(mask[1]) + self.predicates(mask[2])
        if mask[0] in ("slt", "ult", "eq"):
            return [(mask[0], self.expression(mask[1]), self.expression(mask[2]), self.bits(mask[3]))]
        # No use of an unmodeled predicate to shrink the original domain.
        return []

    def require_full_mask(self, mask):
        """Prove every original predicate true before any rank-three load.

        Unlike predicates(), this proof cannot ignore an unknown expression.
        Evaluate bounds over the original full grid and local tensor box;
        never use a mask-trimmed domain to justify deleting that same mask.
        """
        if mask is None or mask == ["true"]:
            return
        if not isinstance(mask, list) or not mask:
            raise GuardFailure("CV_FULL_TILE_MASK_NOT_PROVEN")
        if mask[0] == "and" and len(mask) == 3:
            self.require_full_mask(mask[1])
            self.require_full_mask(mask[2])
            return
        if mask[0] not in ("slt", "ult", "eq") or len(mask) != 4:
            raise GuardFailure("CV_FULL_TILE_MASK_NOT_PROVEN")
        lhs, rhs = self.expression(mask[1]), self.expression(mask[2])
        bits = self.bits(mask[3])
        for value, width in self.checks:
            checked(*value.bounds(self.full), width)
        if mask[0] == "ult":
            for value in (lhs, rhs):
                checked(*value.bounds(self.full), bits, unsigned=True)
        lo, hi = lhs.add(rhs, -1).bounds(self.full)
        if (mask[0] == "eq" and (lo != 0 or hi != 0)) or (mask[0] != "eq" and hi >= 0):
            raise GuardFailure("CV_FULL_TILE_MASK_NOT_PROVEN")

    def require_same_fractal_bounds(self):
        """Allow tails only inside the final 32-byte padding quantum per axis.

        Evaluate prefixes over the original program grid. Retained masks still
        control GM access. A matching NZ allocation footprint is insufficient:
        f32 rows 23/32 can occupy two NZ row blocks while batch DMA still leaves
        rows 24:32 undefined. Require the stricter 32-byte extent in BOTH axes,
        including before/after a normalized transpose. Never reduce original K.
        """
        mask = self.access.get("mask")
        if self.access["write"] or mask is None or mask == ["true"]:
            return
        reason = "CV_BATCH_PADDING_NOT_PROVEN"
        width = self.access["bytes"]
        if len(self.shape) != 2 or type(width) is not int or width not in (2, 4):
            try:
                self.require_full_mask(mask)
            except GuardFailure:
                raise GuardFailure(reason)
            return
        address = self.expression(self.access["offset"])
        strides = address.coefficients[3:5]
        if any(s <= 0 for s in strides) or sum(s == width for s in strides) != 1:
            raise GuardFailure(reason)
        # This also implies the 16-row NZ allocation extent is unchanged.
        # Keep both axes constrained; the physical layout alone is not enough
        # to prove the zero-filled reduction lanes of a transposed operand.
        quantum = (min(16, 32 // width), ) * 2
        active = list(self.shape)

        def prefix(node):
            if node is None or node == ["true"]:
                return
            if not isinstance(node, list) or not node:
                raise GuardFailure(reason)
            if node[0] == "and" and len(node) == 3:
                prefix(node[1])
                prefix(node[2])
                return
            if node[0] not in ("slt", "ult") or len(node) != 4:
                raise GuardFailure(reason)
            lhs, rhs = self.expression(node[1]), self.expression(node[2])
            if node[0] == "slt" and lhs.uniform and lhs.offset == -1:
                # x >= 0 canonicalized to -1 < x. Prove it over the untrimmed
                # box; an active lower tail would violate the padding proof.
                try:
                    self.require_full_mask(node)
                except GuardFailure:
                    raise GuardFailure(reason)
                return
            if node[0] == "ult":
                for value in (lhs, rhs):
                    checked(*value.bounds(self.full), self.bits(node[3]), unsigned=True)
            delta = lhs.add(rhs, -1)
            local = delta.coefficients[3:5]
            axes = [axis for axis, stride in enumerate(local) if stride]
            if len(axes) != 1 or local[axes[0]] != 1:
                raise GuardFailure(reason)
            counts = list(self.full)
            counts[3:5] = [1, 1]
            _, highest_offset = delta.bounds(counts)
            axis = axes[0]
            active[axis] = max(0, min(active[axis], -highest_offset))

        prefix(mask)
        for value, bits in self.checks:
            checked(*value.bounds(self.full), bits)
        if any(n == 0 or (n + q - 1) // q != (full + q - 1) // q for n, full, q in zip(active, self.shape, quantum)):
            raise GuardFailure(reason)

    def require_full_axes(self, axes):
        if axes == []:
            return  # Auxiliary rank-one accesses are not dot reduction inputs.
        if len(self.shape) != 2 or not all(type(axis) is int and axis in (0, 1) for axis in axes):
            raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
        mask = self.access.get("mask")
        if mask is None or mask == ["true"]:
            return
        reason = "CV_BATCH_REDUCTION_MASK_NOT_PROVEN"

        def prove(node):
            if node is None or node == ["true"]:
                return
            if not isinstance(node, list) or not node:
                raise GuardFailure(reason)
            if node[0] == "and" and len(node) == 3:
                prove(node[1])
                prove(node[2])
                return
            if node[0] not in ("slt", "ult") or len(node) != 4:
                raise GuardFailure(reason)
            lhs, rhs = self.expression(node[1]), self.expression(node[2])
            if node[0] == "slt" and lhs.uniform and lhs.offset == -1:
                try:
                    self.require_full_mask(node)
                except GuardFailure:
                    raise GuardFailure(reason)
                return
            delta = lhs.add(rhs, -1)
            local = delta.coefficients[3:5]
            touched = [axis for axis, stride in enumerate(local) if stride]
            if len(touched) != 1 or local[touched[0]] != 1:
                raise GuardFailure(reason)
            if node[0] == "ult":
                for value in (lhs, rhs):
                    checked(*value.bounds(self.full), self.bits(node[3]), unsigned=True)
            if touched[0] in axes and delta.bounds(self.full)[1] >= 0:
                raise GuardFailure(reason)

        prove(mask)
        for value, bits in self.checks:
            checked(*value.bounds(self.full), bits)

    def interval(self, pointer):
        if any(count == 0 for count in self.loop_counts):
            return None
        width = self.access["bytes"]
        volatile = self.access.get("volatile", False)
        if type(volatile) is not bool:
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
        exclusive = self.access["write"] or volatile
        overlap_reason = "OVERLAPPING_VOLATILE_READS" if volatile else "OVERLAPPING_BLOCK_WRITES"
        if type(width) is not int or width not in (1, 2, 4, 8):
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
        address = self.expression(self.access["offset"])
        predicates = self.predicates(self.access.get("mask"))
        steps = [self.expression(node) for node in self.access.get("pointer_checks", ())]
        # Validate all source arithmetic before a mask is allowed to trim it.
        for expression, bits in self.checks:
            lo, hi = expression.bounds(self.full)
            checked(lo, hi, bits)
        for step in steps:
            lo, hi = step.bounds(self.full)
            checked(pointer + lo, pointer + hi, 64, unsigned=True)
        # Unit column stride is a layout preference, not a requirement of a
        # byte-domain proof. Positive strided/gapped accesses are enclosed by
        # the same interval below. For writes/volatile reads the sorted-stride
        # test proves disjoint element-byte sets (stride > prior span); gaps
        # stay in the conservative alias interval. Retain all integer/pointer
        # overflow, negative-stride and cross-access alias checks.
        counts = list(self.full)
        # An absorbed program axis has been folded into its loop's single
        # stride. Using it again in the same address would mean the address
        # depends on p and m independently, and the reparameterization no
        # longer describes what is touched.
        for program in self.absorbed:
            if address.coefficients[program]:
                raise GuardFailure("LOOP_AXIS_REUSES_PROGRAM")
            counts[program] = 1
        merged = {}
        for predicate, index, bound, bits in predicates:
            if predicate == "false":
                return None
            if not bound.uniform:
                continue
            if predicate == "ult":
                lo, hi = index.bounds(self.full)
                if lo < 0:
                    continue
                limit = bound.offset % (1 << bits)
            else:
                limit = bound.offset
            if index.uniform:
                truth = index.offset == limit if predicate == "eq" else index.offset < limit
                if not truth:
                    return None
                continue
            nonzero = [axis for axis, c in enumerate(index.coefficients) if c]
            if index.offset < 0 or any(c < 0 for c in index.coefficients):
                continue
            remaining = limit - index.offset
            if predicate == "eq":
                # A nonnegative affine sum equals zero only at zero on each
                # participating axis. Other equalities retain the full box.
                if remaining == 0:
                    for axis in nonzero:
                        counts[axis] = min(counts[axis], 1)
                continue
            if remaining <= 0:
                return None
            if len(nonzero) == 1 and index.coefficients[nonzero[0]] == 1:
                axis = nonzero[0]
                counts[axis] = min(counts[axis], remaining)
            elif len(nonzero) == 2:
                # A uniform loop tile has the same exact flattening as a
                # program tile: j = iteration * tile + local. When the
                # predicate/address coefficients agree, j covers precisely
                # [0, min(limit, trip_count * tile)); padded K lanes are not
                # part of the memory footprint. Keep all arithmetic checks
                # above, and do not approximate non-unit/gapped recurrences.
                loop_positions = {value[0] for value in self.loop_axes.values()}
                grids = [axis for axis in nonzero if axis < 3 or axis in loop_positions]
                locals_ = [axis for axis in nonzero if 3 <= axis < 3 + len(self.shape)]
                if len(grids) != 1 or len(locals_) != 1:
                    continue
                g, local = grids[0], locals_[0]
                block = self.full[local]
                if (index.coefficients[g] != block or index.coefficients[local] != 1
                        or address.coefficients[g] != address.coefficients[local] * block):
                    continue
                total = min(remaining, counts[g] * block)
                key = (g, local)
                merged[key] = min(merged.get(key, total), total)
                counts[g] = min(counts[g], (total + block - 1) // block)
                counts[local] = min(counts[local], total)
        covered = set()
        dimensions = []
        for (g, local), count in merged.items():
            if g in covered or local in covered:
                continue
            covered.update((g, local))
            dimensions.append((address.coefficients[local], count))
        dimensions += [(stride, counts[axis])
                       for axis, stride in enumerate(address.coefficients)
                       if axis not in covered]
        if any(count <= 0 for _, count in dimensions):
            return None
        span = positive_span(dimensions, width - 1, lambda: exclusive, overlap_reason)
        start, end = pointer + address.offset, pointer + address.offset + span + 1
        checked(start, end, 64, unsigned=True)
        if start >= end:
            raise GuardFailure("INVALID_MEMORY_INTERVAL")
        return start, end, self.access["write"]


def check_layout_guards(guard, arguments, grid, factor):
    """Check emitted wide arithmetic before masks trim any padded batch lane.

    Program coordinates use the physical grid; `grid` leaves still denote the
    original hidden extents. The original access guard remains responsible for
    effects/aliases and source-width arithmetic.
    """
    layouts = guard.get("layout_checks", [])
    if not isinstance(layouts, list) or len(layouts) > min(1024, len(guard["accesses"])):
        raise GuardFailure("INVALID_LAYOUT_GUARD")
    fields = {
        "version", "access_id", "axis", "factor", "root", "bytes", "shape", "loops", "positive", "checks",
        "pointer_checks"
    }
    seen = set()
    physical = list(grid)
    physical[guard["axis"]] = (grid[guard["axis"]] + factor - 1) // factor
    for layout in layouts:
        if (not isinstance(layout, dict) or set(layout) != fields or type(layout["version"]) is not int
                or layout["version"] != 1 or type(layout["axis"]) is not int or layout["axis"] != guard["axis"]
                or type(layout["factor"]) is not int or layout["factor"] != factor):
            raise GuardFailure("INVALID_LAYOUT_GUARD")
        identity = layout["access_id"]
        root = layout["root"]
        if (type(identity) is not int or not 0 <= identity < len(guard["accesses"]) or identity in seen
                or type(root) is not int or root < 0 or root != guard["accesses"][identity]["root"]
                or type(layout["bytes"]) is not int or layout["bytes"] != guard["accesses"][identity]["bytes"]):
            raise GuardFailure("INVALID_LAYOUT_GUARD")
        seen.add(identity)
        for key, minimum, maximum in (("positive", 1, 1), ("checks", 1, 16), ("pointer_checks", 2, 2)):
            if not isinstance(layout[key], list) or not minimum <= len(layout[key]) <= maximum:
                raise GuardFailure("INVALID_LAYOUT_GUARD")
        if not isinstance(layout["shape"], list) or not layout["shape"]:
            raise GuardFailure("INVALID_LAYOUT_GUARD")
        # The bridged address carries the in-loop offset, so the loop domain
        # belongs here too; it is read by the same constructor as the original
        # access guard. Program coordinates then range over the physical grid.
        domain = ByteDomain(
            arguments, grid, {
                "shape": layout["shape"],
                "loops": layout["loops"],
                "pointer_checks": layout["positive"] + layout["checks"] + layout["pointer_checks"],
            })
        # Register shared program quotient/remainder expressions before
        # evaluating them. Preserve their extra axes and the original grid
        # used by scalar bounds; only the batched program count changes.
        if guard["axis"] in domain.program_splits:
            raise GuardFailure("INVALID_LAYOUT_PROGRAM_SPLIT")
        counts = list(domain.full)
        counts[guard["axis"]] = physical[guard["axis"]]
        domain.full = tuple(counts)
        for expr in layout["positive"]:
            value = domain.expression(expr)
            if not value.uniform or value.offset <= 0:
                raise GuardFailure("NON_POSITIVE_LAYOUT_STRIDE")
        for expr in layout["checks"]:
            domain.expression(expr)
        pointers = [domain.expression(expr) for expr in layout["pointer_checks"]]
        for value, bits in domain.checks:
            checked(*value.bounds(domain.full), bits)
        pointer = _pointer(arguments[root])
        for expr in pointers:
            lo, hi = expr.bounds(domain.full)
            checked(pointer + lo, pointer + hi + layout["bytes"] - 1, 64, unsigned=True)


def static_cv_mask_refusal(guard):
    """Reject a provably ineligible constant prefix before backend compilation.

    This only rejects; it never authorizes a launch or substitutes fabricated
    values for runtime arguments/grid. Unknown expressions remain the existing
    runtime guard's responsibility. In particular JIT specialization of scalar
    one can otherwise reach an unsupported ND2NZ shape before that guard runs.
    """
    if guard.get("require_same_fractal_bounds") is not True:
        return None
    inputs = guard.get("cv_mask_contract", {}).get("inputs", [])
    reduction_axes = {item["access"]: item["axes"][1 if item["operand"] == 0 else 0] for item in inputs}
    for aid, access in enumerate(guard.get("accesses", [])):
        shape, width = access.get("shape", []), access.get("bytes")
        if access.get("write") or len(shape) != 2 or width not in (2, 4):
            continue
        active = list(shape)
        pending = [access.get("mask")]
        budget = 256

        def static_expression(node):
            nonlocal budget
            budget -= 1
            if budget < 0 or not isinstance(node, list) or not node:
                return False
            if node[0] not in ("const", "coord", "addi", "subi", "muli", "extsi", "extui", "trunci"):
                return False
            return all(static_expression(x) for x in node[1:] if isinstance(x, list))

        while pending and budget > 0:
            mask = pending.pop()
            budget -= 1
            if not isinstance(mask, list) or not mask:
                continue
            if mask[0] == "and" and len(mask) == 3:
                pending.extend(mask[1:])
                continue
            if (len(mask) != 4 or mask[0] not in ("slt", "ult") or not static_expression(mask[1])
                    or not static_expression(mask[2])):
                continue
            try:
                domain = ByteDomain([], (1, 1, 1), {"shape": shape})
                lhs, rhs = domain.expression(mask[1]), domain.expression(mask[2])
                delta = lhs.add(rhs, -1)
                for value, bits in domain.checks:
                    checked(*value.bounds(domain.full), bits)
                if mask[0] == "ult":
                    for value in (lhs, rhs):
                        checked(*value.bounds(domain.full), domain.bits(mask[3]), unsigned=True)
                local = delta.coefficients[3:5]
                axes = [axis for axis, coefficient in enumerate(local) if coefficient]
                if len(axes) == 1 and local[axes[0]] == 1 and not any(delta.coefficients[:3]):
                    axis = axes[0]
                    active[axis] = max(0, min(active[axis], -delta.offset))
            except (GuardFailure, KeyError, IndexError, TypeError, OverflowError):
                continue
        quantum = min(16, 32 // width)
        if any(n == 0 or (n + quantum - 1) // quantum != (full + quantum - 1) // quantum
               for n, full in zip(active, shape)):
            return "CV_BATCH_PADDING_NOT_PROVEN"
        reduction = reduction_axes.get(aid)
        if reduction is not None and active[reduction] < shape[reduction]:
            return "CV_BATCH_REDUCTION_MASK_NOT_PROVEN"
    return None


def iteration_schedule(guard, factor):
    """Validate the schedule against the existing original loop facts."""
    schedule = guard.get('loop_schedule')
    if schedule is None:
        return None
    if (type(schedule) is not dict or set(schedule) != {'version', 'kind', 'grid_policy', 'factor', 'loop'}
            or type(schedule['version']) is not int or schedule['version'] != 1
            or schedule['kind'] != 'sequential_iterations_v1' or schedule['grid_policy'] != 'preserve'
            or type(schedule['factor']) is not int or schedule['factor'] != factor):
        raise GuardFailure('INVALID_LOOP_SCHEDULE')
    loop = schedule['loop']
    if (type(loop) is not dict or set(loop) != {'id', 'bits', 'lower', 'upper', 'step'}
            or not any(loop == fact for access in guard.get('accesses', []) for fact in access.get('loops', []))
            or guard.get('layout_checks')):
        raise GuardFailure('INVALID_LOOP_SCHEDULE')
    return loop


def check_iteration_arithmetic(loop, arguments, grid, factor):
    # Reuse the original expression evaluator, including intermediate-width
    # checks and the same scalar dependencies used by RuntimeGuard's cache.
    domain = ByteDomain(arguments, grid, {'shape': []})
    lower = domain.expression(loop['lower'])
    upper = domain.expression(loop['upper'])
    step = domain.expression(loop['step'])
    if not upper.uniform or not step.uniform or step.offset <= 0:
        raise GuardFailure('INVALID_LOOP_SCHEDULE')
    for value, bits in domain.checks:
        checked(*value.bounds(domain.full), bits)
    lo, hi = lower.bounds(domain.full)
    ub, stride, bits = upper.offset, step.offset, domain.bits(loop['bits'])
    # SCF's dynamic unroller uses positive ceil-div for (ub-lb)/step.
    # Require a complete group for every original program. Short/empty loops
    # retain baseline, just as a singleton program grid does for program lanes.
    if lo < 0 or ub <= hi or (ub - hi + stride - 1) // stride < factor:
        raise GuardFailure('LOOP_GROUP_NOT_FORMED')
    # Bound every new ceil-div, scaled step, group endpoint and IV increment.
    checked(0, max(ub - lo + stride - 1, factor * stride, ub + factor * stride), bits)


def _cv_requirements(guard):
    require_full_masks = guard.get("require_full_masks", False)
    require_same_fractal_bounds = guard.get("require_same_fractal_bounds", False)
    if type(require_full_masks) is not bool or type(require_same_fractal_bounds) is not bool:
        raise GuardFailure("INVALID_GUARD_SCHEMA")
    cv_contract = guard.get("cv_mask_contract") if require_same_fractal_bounds else None
    if require_same_fractal_bounds:
        if (type(cv_contract) is not dict or cv_contract.get("version") != 1
                or type(cv_contract.get("inputs")) is not list or len(cv_contract["inputs"]) != 2
                or type(cv_contract.get("outputs")) is not list or not cv_contract["outputs"]):
            raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
        if any(type(x) is not dict for x in cv_contract["inputs"]):
            raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
        if {x.get("operand") for x in cv_contract["inputs"]} != {0, 1}:
            raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
        input_axes = {}
        for item in cv_contract["inputs"]:
            aid, operand, axes = item.get("access"), item["operand"], item.get("axes")
            if (type(aid) is not int or not 0 <= aid < len(guard["accesses"]) or type(axes) is not list
                    or sorted(axes) != [0, 1] or guard["accesses"][aid]["write"]):
                raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
            # One load can legally supply both dot operands (A @ A.T).
            # Keep every reduction-axis obligation in original load
            # coordinates; overwriting the first operand's axis could
            # incorrectly admit a masked K dimension on that operand.
            reduction_axis = axes[1] if operand == 0 else axes[0]
            input_axes.setdefault(aid, [])
            if reduction_axis not in input_axes[aid]:
                input_axes[aid].append(reduction_axis)
        if (any(
                type(aid) is not int or not 0 <= aid < len(guard["accesses"]) or not guard["accesses"][aid]["write"]
                for aid in cv_contract["outputs"])):
            raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
    else:
        input_axes = {}
    return require_full_masks, require_same_fractal_bounds, input_axes


def _effect_needs_interval(access, proof, identity, has_writes):
    if (not isinstance(proof, dict) or set(proof) != {"access_id", "rule", "proof"}
            or type(proof["access_id"]) is not int or proof["access_id"] != identity
            or type(access.get("device_address")) is not bool):
        raise GuardFailure("INVALID_PROOF_SCHEMA")
    fields = {
        "root", "shape", "offset", "mask", "bytes", "write", "pointer_checks", "loops", "volatile", "device_address"
    }
    if (not isinstance(access, dict) or set(access) != fields or type(access["root"]) is not int or access["root"] < 0
            or type(access["write"]) is not bool or type(access["volatile"]) is not bool
            or type(access["bytes"]) is not int or access["bytes"] not in (1, 2, 4, 8)
            or not isinstance(access["shape"], list) or len(access["shape"]) > 8
            or any(type(n) is not int or n <= 0 for n in access["shape"])
            or not isinstance(access["pointer_checks"], list) or not isinstance(access["loops"], list)):
        raise GuardFailure("INVALID_EFFECT_SCHEMA")
    if access["device_address"]:
        if (proof["rule"] != "ReplicateEffect" or proof["proof"] != "lane_correspondence"
                or access["write"] is not False or access["volatile"] is not False or access["offset"] is not None
                or access["pointer_checks"]):
            raise GuardFailure("INVALID_EFFECT_PROOF")
        return False
    if proof["rule"] == "ReplicateEffect":
        if access["write"] or access["volatile"] or proof["proof"] not in ("byte_domain", "lane_correspondence"):
            raise GuardFailure("INVALID_EFFECT_PROOF")
        if proof["proof"] == "lane_correspondence" and not has_writes:
            return False
    elif (proof["proof"] != "byte_domain"
          or proof["rule"] not in ("SupportedEffect", "ShareInvariantLoad", "PreserveVolatile")
          or (proof["rule"] == "ShareInvariantLoad" and (access["write"] or access["volatile"]))
          or (proof["rule"] == "PreserveVolatile" and not access["volatile"])):
        raise GuardFailure("INVALID_EFFECT_PROOF")
    if access["offset"] is None:
        raise GuardFailure("INVALID_EFFECT_PROOF")
    return True


def _check_byte_accesses(guard, arguments, grid):
    accesses = guard["accesses"]
    unified = guard["version"] == 3
    cv_required = any(key in guard for key in ("require_full_masks", "require_same_fractal_bounds", "cv_mask_contract"))
    if unified:
        obligations = guard["obligations"]
        if (not isinstance(accesses, list) or not accesses or not isinstance(obligations, list)
                or len(accesses) != len(obligations)):
            raise GuardFailure("INVALID_PROOF_SCHEMA")
        write_ids = [i for i, access in enumerate(accesses) if access["write"]]
        device_ids = [i for i, access in enumerate(accesses) if access["device_address"]]
        terminal = guard["terminal_read_ids"]
        if not isinstance(terminal, list) or any(type(i) is not int for i in terminal):
            raise GuardFailure("INVALID_EFFECT_DEPENDENCY")
    full_masks, same_bounds, input_axes = _cv_requirements(guard)
    ranges = []
    for identity, access in enumerate(accesses):
        needs_interval = not unified or _effect_needs_interval(access, obligations[identity], identity, bool(write_ids))
        pointer = _pointer(arguments[access["root"]])
        if not 0 < pointer < (1 << 64):
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
        if unified and cv_required and access["device_address"]:
            raise GuardFailure("CV_DEVICE_ADDRESS_NOT_PROVEN")
        if not needs_interval and not cv_required:
            continue
        # CV constraints and the interval proof share one fresh domain and its
        # expression budget. Effect correspondence alone cannot prove padding
        # or reduction safety, even for a read-only replicated access.
        domain = ByteDomain(arguments, grid, access)
        if full_masks:
            domain.require_full_mask(access.get("mask"))
        if same_bounds:
            domain.require_same_fractal_bounds()
            domain.require_full_axes(input_axes.get(identity, []))
        interval = domain.interval(pointer)
        if interval is not None:
            ranges.append(interval)
    if unified:
        if terminal:
            if (len(write_ids) != 1 or terminal != device_ids or any(i >= write_ids[0] for i in terminal)
                    or any(access["volatile"] for access in accesses)):
                raise GuardFailure("INVALID_EFFECT_DEPENDENCY")
        elif write_ids and device_ids:
            raise GuardFailure("UNPROVEN_MEMORY_NONINTERFERENCE")
        for layout in guard.get("layout_checks", []):
            if accesses[layout["access_id"]]["device_address"]:
                raise GuardFailure("INVALID_LAYOUT_PROOF")
    return ranges


def check_guard(guard, arguments, grid, factor):
    """Prove a schema 1/2/3 plan without changing arguments or device state."""
    try:
        version = guard.get("version")
        if type(version) is not int or version not in (1, 2, 3):
            raise GuardFailure("INVALID_GUARD_SCHEMA")
        if version == 3:
            if (guard.get("plan_kind") != "unified" or guard.get("semantic_contract_version") != 4
                    or guard.get("memory_policy") != "disjoint_or_terminal_store" or "ordered_effects" in guard
                    or "noninterference_pairs" in guard or type(guard.get("factor")) is not int
                    or guard["factor"] != factor):
                raise GuardFailure("INVALID_GUARD_SCHEMA")
        elif not guard.get("accesses"):
            raise GuardFailure("INVALID_GUARD_SCHEMA")
        grid = _grid(grid)
        if any(n == 0 for n in grid):
            return False, "EMPTY_GRID"
        _check_request(guard, arguments, grid, factor)
        if version == 1:
            ranges = _check_element_accesses(guard, arguments, grid)
        else:
            ranges = _check_byte_accesses(guard, arguments, grid)
            check_layout_guards(guard, arguments, grid, factor)
        check_write_alias(ranges)
        return True, "PROVEN_AT_RUNTIME"
    except (GuardFailure, KeyError, IndexError, TypeError, OverflowError) as error:
        return False, str(error)


def plan_digest(guard):
    payload = {key: value for key, value in guard.items() if key != 'plan_fingerprint'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def bind_plan(guard, source):
    guard['source_fingerprint'] = hashlib.sha256(source.encode()).hexdigest()
    guard['implementation'] = _implementation_identity()
    guard['plan_fingerprint'] = plan_digest(guard)


def validate_plan_binding(guard):
    if not isinstance(guard, dict):
        return False
    try:
        return (type(guard.get('version')) is int and guard['version'] == 3
                and guard.get('implementation') == _implementation_identity()
                and guard.get('semantic_contract_version') == 4
                and guard.get('memory_policy') == 'disjoint_or_terminal_store'
                and isinstance(guard.get('terminal_read_ids'), list) and 'ordered_effects' not in guard
                and 'noninterference_pairs' not in guard and isinstance(guard.get('source_fingerprint'), str)
                and len(guard['source_fingerprint']) == 64 and guard.get('plan_fingerprint') == plan_digest(guard))
    except (TypeError, ValueError):
        return False


class RuntimeGuard:
    """Cache a proof only under all its current scalar and pointer dependencies.

    Every invocation reads the current addresses, scalar indices and grid. Keys
    retain integers, never tensor owners; changing an alias, stride or extent
    therefore cannot reuse a proof made for different memory geometry.
    """

    def __init__(self, guard, factor):
        from functools import lru_cache
        specification = deepcopy(guard)
        self._roots = frozenset(access["root"] for access in specification["accesses"])
        dependencies = set(self._roots)

        def visit(node):
            if not isinstance(node, list):
                return
            if node and node[0] == "arg":
                dependencies.add(node[1])
            else:
                for operand in node:
                    visit(operand)

        for access in specification["accesses"]:
            visit(access["offset"])
            visit(access["mask"])
            for expression in access.get("pointer_checks", ()):
                visit(expression)
            for loop in access.get("loops", ()):
                for field in ("lower", "upper", "step"):
                    visit(loop[field])
        for layout in specification.get("layout_checks", ()):
            for field in ("positive", "checks", "pointer_checks"):
                for expression in layout[field]:
                    visit(expression)
        self._indices = indices = tuple(sorted(dependencies))

        @lru_cache(maxsize=64)
        def prove(values, grid):
            return check_guard(specification, dict(zip(indices, values)), grid, factor)

        self._prove = prove

    def __call__(self, arguments, grid):
        try:
            grid = _grid(grid)
            if any(x == 0 for x in grid):
                return False, "EMPTY_GRID"
            values = []
            for index in self._indices:
                value = arguments[index]
                if index in self._roots and hasattr(value, "data_ptr"):
                    value = value.data_ptr()
                values.append(integer(value))
            return self._prove(tuple(values), grid)
        except (GuardFailure, IndexError, KeyError, TypeError, OverflowError) as error:
            return False, str(error)


# Isolated compilation and artifact publication

_TIMEOUT = 600
_TERMINATION_GRACE = 0.5
_MAX_REPLY = 32 * 1024 * 1024
_LOG_TAIL = 16384
_MANIFEST = 'block_batching.artifacts'
_DECLINE = 'block_batching.decline'
# Extend only for audited, deterministic TTIR failures. Resource limits,
# analysis budgets and abnormal worker exits must remain retryable.
_CACHEABLE_DECLINES = frozenset({'UNSUPPORTED_ADDRESS_EXPRESSION', 'UNSUPPORTED_BYTE_OPERATION'})
# Cost model limits reported by scoring itself. These are raised while reading
# the TTIR, so the same module always reaches the same limit, and the request
# identity carries the backend revision the model ships with.
_DETERMINISTIC_MODEL_LIMITS = frozenset({'dynamic loop trip count in TTIR cost model'})
_BOOTSTRAP = ('import resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); '
              'import site; site.main(); from triton.backends.ascend.block_batching import _worker; _worker()')


class BatchCompileError(RuntimeError):

    def __init__(self, message, *, kind='InternalError', stage='compile'):
        self.kind, self.stage = kind, stage
        super().__init__(f'block batching [{stage}/{kind}]: {message}')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _stage(directory):
    try:
        return (directory / 'stage').read_text()[:128] or 'startup'
    except FileNotFoundError:
        return 'startup'


def _stop_group(process):
    # The vendor compiler may outlive the Python worker. Check the group even
    # when its leader exited first. Reap the directly owned child on every path.
    try:
        os.killpg(process.pid, signal.SIGTERM)
        # Keep the grace period even if the group leader exits immediately;
        # surviving compiler subprocesses still need a chance to stop.
        time.sleep(_TERMINATION_GRACE)
        process.poll()
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        process.wait()


def _run_isolated(command, directory, timeout):
    """Drain diagnostics even after the tail fills, and always wait for the exit status."""
    deadline = time.monotonic() + timeout
    log = bytearray()
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    except OSError as exc:
        raise BatchCompileError(f'cannot start worker: {exc}', stage='startup') from exc
    with process as child:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired(command, timeout)
                    chunk = os.read(child.stdout.fileno(), 65536)
                    if chunk:
                        log.extend(chunk)
                        del log[:-_LOG_TAIL]
                    else:
                        selector.unregister(child.stdout)
            code = child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            _stop_group(child)
            raise BatchCompileError(
                log.decode(errors='replace') or 'candidate deadline expired', kind='Timeout',
                stage=_stage(directory)) from exc
        except BaseException:
            _stop_group(child)
            raise
        if code:
            _stop_group(child)
            kind = 'Signal' if code < 0 else 'InternalError'
            raise BatchCompileError(f'worker exit {code}: {log.decode(errors="replace")}', kind=kind,
                                    stage=_stage(directory))
        return log.decode(errors='replace').strip()


class CompileOutcome:
    """Validate the entire operation-specific reply before interpreting its status."""

    def __init__(self, request, reply, diagnostic=''):
        if not isinstance(reply, dict) or any(
                reply.get(k) != request[k] for k in ('protocol', 'id', 'operation', 'identity')):
            raise BatchCompileError('invalid response identity', kind='ProtocolError')
        self.status, self.payload = reply.get('status'), reply.get('payload')
        if not isinstance(self.payload, dict):
            raise BatchCompileError('invalid response payload', kind='ProtocolError')
        operation = request['operation']
        if self.status == 'InternalError':
            kind = self.payload.get('kind')
            if (kind not in ('InternalError', 'InvalidArtifact', 'ProtocolError')
                    or not isinstance(self.payload.get('message'), str)
                    or not isinstance(self.payload.get('stage'), str)):
                raise BatchCompileError('invalid error response', kind='ProtocolError')
            message = self.payload['message']
            if diagnostic:
                message = f'{message}\n{diagnostic}'
            raise BatchCompileError(message, kind=kind, stage=self.payload['stage'])
        if self.status == 'NotApplicable':
            reason = self.payload.get('reason')
            if not isinstance(reason, str) or (reason not in _CAPABILITIES and reason not in _RESOURCE_REASONS):
                raise BatchCompileError(f'unrecognized refusal {reason!r}', kind='ProtocolError')
            if 'manifest' in self.payload or (operation != 'compile' and reason in _RESOURCE_REASONS):
                raise BatchCompileError('refusal does not match operation', kind='ProtocolError')
        elif self.status == 'Success':
            required = 'manifest' if operation == 'compile' else 'report'
            allowed = {'manifest', 'timings'} if operation == 'compile' else {'report'}
            if not isinstance(self.payload.get(required), dict) or self.payload.keys() - allowed:
                raise BatchCompileError(f'invalid {operation} success payload', kind='ProtocolError')
        else:
            raise BatchCompileError('unknown response status', kind='ProtocolError')


def _attempt(operation, body, *, timeout=None):
    with tempfile.TemporaryDirectory(prefix='triton-batch-worker-') as root:
        directory = Path(root)
        request = dict(protocol=_implementation_identity(), operation=operation, id=uuid4().hex,
                       identity=_digest([operation, body]), body=body)
        (directory / 'request').write_text(json.dumps(request, allow_nan=False))
        diagnostic = _run_isolated(
            [sys.executable, '-S', '-c', _BOOTSTRAP, str(directory)], directory,
            _TIMEOUT if timeout is None else timeout)
        result = directory / 'result'
        try:
            if result.stat().st_size > _MAX_REPLY:
                raise ValueError('worker reply exceeds size limit')
            response = json.loads(result.read_bytes())
        except (OSError, UnicodeError, ValueError) as exc:
            raise BatchCompileError(f'invalid worker reply: {exc}', kind='ProtocolError',
                                    stage=_stage(directory)) from exc
        return CompileOutcome(request, response, diagnostic)


def _report_status(operation, report):
    status = report.get('compile_status')
    if status == ('ANALYZED' if operation == 'analyze' else 'REWRITTEN'):
        return 'Success', dict(report=report)
    if status == 'REJECTED' and report.get('reason') in _CAPABILITIES:
        return 'NotApplicable', dict(reason=report['reason'], report=report)
    raise BatchCompileError(f'unrecognized native {operation} result: {status!r}, {report.get("reason")!r}',
                            stage=operation)


def isolated_report(operation, ttir, factor, axis, policy='semantic_only', cv_batch=False):
    """Analyze immutable source or probe an actual rewrite on a disposable module."""
    if operation not in ('analyze', 'probe') or policy not in ('auto', 'semantic_only') or type(cv_batch) is not bool:
        raise ValueError('invalid block batching report request')
    result = _attempt(operation, dict(ttir=ttir, factor=factor, axis=axis, policy=policy, cv_batch=cv_batch))
    report = result.payload.get('report')
    expected = 'REJECTED' if result.status == 'NotApplicable' else (
        'ANALYZED' if operation == 'analyze' else 'REWRITTEN')
    if (not isinstance(report, dict) or report.get('compile_status') != expected
            or (result.status == 'NotApplicable' and report.get('reason') != result.payload['reason'])
            or report.get('requested_factor') != factor or report.get('requested_axis') != axis
            or report.get('report_version') != 1):
        raise BatchCompileError('invalid native report', kind='ProtocolError', stage=operation)
    return report


def _native_report(operation, body, directory):
    from triton._C.libtriton import ascend, buffer_ir, ir
    from .compiler import distributed
    context = ir.context()
    ir.load_dialects(context)
    if distributed is not None:
        distributed.ir.load_dialects(context)
    buffer_ir.load_dialects(context)
    ascend.ir.load_dialects(context)
    ascend.load_dialects(context)
    path = directory / 'source.ttir'
    path.write_text(body['ttir'])
    module = ir.parse_mlir_module(str(path), context)
    cv = _has_dot(module)
    if operation == 'analyze':
        report = ascend.passes.ttir.analyze_block_batching(module, body['factor'], body['axis'], cv)
    else:
        report = ascend.passes.ttir.rewrite_block_batching(module, body['factor'], body['axis'], body['policy'], cv, cv
                                                           and body['cv_batch'])
    return _report_status(operation, dict(report))


# These are refusals of a source operation, proof or supported target mode. A new
# compiler diagnostic must be classified deliberately; generated IR/ABI failures
# (e.g. INVALID_BATCH_PLAN and VALUE_MAPPING_MISSING) must propagate as errors.
_CAPABILITIES = frozenset('''
ALREADY_MAPPED ANALYSIS_BUDGET_EXCEEDED BASIC_CONTROL_FLOW_NOT_IMPLEMENTED BASIC_OP_NOT_IMPLEMENTED CROSS_LANE_REORDER
CV_BATCH_LOAD_LAYOUT_NOT_PROVEN CV_BATCH_MASK_LAYOUT_NOT_PROVEN CV_BATCH_MASK_RECTANGLE_NOT_PROVEN
CV_BATCH_QUOTIENT_GROUP_CROSSES_PERIOD CV_BATCH_VOLATILE_TRANSPOSE_NOT_VALIDATED CV_DEVICE_ADDRESS_NOT_PROVEN
CV_DOT_REQUIRED CV_FACTOR_REQUIRES_POWER_OF_TWO CV_INTEGER_BATCH_MATMUL_UNAVAILABLE CV_LOOP_BATCH_MATMUL_DISABLED
CV_MASKED_DOT_COORDINATES_NOT_PROVEN CV_MASKED_LOAD_REQUIRES_ZERO_OTHER CV_OPT_IN_REQUIRED CV_REQUIRES_RANK_TWO_DOT
CV_SHARED_ACCUMULATOR_NOT_VALIDATED CV_SPATIAL_ACCUMULATOR_AXIS_NOT_PROVEN CV_SPATIAL_BROADCAST_AXIS_NOT_PROVEN
CV_SPATIAL_COORDINATE_NOT_PROVEN CV_SPATIAL_DOT_AXIS_NOT_PROVEN CV_SPATIAL_LOAD_AXIS_NOT_PROVEN CV_SPATIAL_MIXED_AXES
CV_SPATIAL_MULTIPLE_COORDINATES CV_SPATIAL_MULTIPLE_PROGRAM_IDS CV_SPATIAL_OPERATION_NOT_SUPPORTED
CV_SPATIAL_PROGRAM_USE_NOT_PROVEN CV_SPATIAL_RECURRENCE_BUDGET_EXCEEDED CV_SPATIAL_REQUIRES_SINGLE_DOT
CV_SPATIAL_REQUIRES_ZERO_ACCUMULATOR CV_SPATIAL_SCALAR_RESULT_NOT_SUPPORTED CV_SPATIAL_STORE_NOT_CONCATENATED
CV_SPATIAL_UNIFORM_INIT_NOT_PROVEN CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN CV_SPATIAL_UNIFORM_YIELD_NOT_PROVEN
CV_SPATIAL_VARYING_CONTROL CV_STATIC_LANE_CODE_SIZE_EXCEEDED CV_UNSTRUCTURED_MEMORY_MASK CV_UNSUPPORTED_DOT_TYPE
CV_VARYING_LOOP_BOUND CV_BATCH_PADDING_NOT_PROVEN CV_BATCH_REDUCTION_MASK_NOT_PROVEN CV_MASKED_BATCH_MEMORY_LOWERING_UNSUPPORTED
CV_AUTO_BLOCKIFY_NOT_PROVEN CV_GLOBAL_SYNC_NOT_SUPPORTED EXPECTED_SINGLE_PUBLIC_ENTRY FACTOR_EXCEEDS_LANE_CAPACITY
FACTOR_OUT_OF_RANGE G0_MAPPING_CONFLICT HIDDEN_ARGUMENT_CONFLICT INACTIVE_COMBINER_UNSAFE INDEX_LAYOUT_NOT_PROVEN
NESTED_SIGNATURE_NOT_SUPPORTED CUSTOM_CACHE_NOT_SUPPORTED INVALID_AXIS_HINT INVALID_PROGRAM_AXIS INNER_TRIP_COUNT_NOT_INVARIANT LOOP_ACCESS_NOT_PROVEN LOOP_GROUP_CODE_SIZE_EXCEEDED LOOP_MASK_UNIT_MISMATCH
LOOP_NESTING_MISMATCH LOOP_ORIGIN_UNPROVEN LOOP_POINTWISE_MEMORY_VIEW_REQUIRED LOOP_VARIATION_DID_NOT_CONVERGE
LOOP_WITHOUT_MEMORY_ACCESS MASKED_LOAD_REQUIRES_OTHER MASK_NOT_INTERVAL_OR_RECTANGLE MERGED_POINTER_ROOTS
MULTI_AXIS_PROVENANCE_UNPROVEN MULTI_BLOCK_ENTRY_BODY NEW_BYTE_ENDPOINT_UNPROVEN NON_ELEMENT_ALIGNED_LAYOUT
NON_INTEGER_ADDRESS NO_MEMORY_ACCESSES NO_PROGRAM_AXIS POINTER_ROUNDTRIP_NOT_LOWERABLE REGION_DEPTH_EXCEEDED
TENSOR_SHAPE_BUDGET_EXCEEDED UNIFORM_STORE UNKNOWN_POINTER_ROOT UNNORMALIZED_BOUNDARY_CHECK UNPROVEN_LANE_SEGMENT_BOUND
UNPROVEN_LOOP_COALESCING UNPROVEN_MEMORY_NONINTERFERENCE UNPROVEN_POSITIVE_LOOP_STEP UNSUPPORTED_ADDRESS_EXPRESSION
UNSUPPORTED_BATCH_OP UNSUPPORTED_BLOCK_POINTER_FLOW UNSUPPORTED_BLOCK_POINTER_TYPE UNSUPPORTED_BYTE_OPERATION
UNSUPPORTED_CALL UNSUPPORTED_COMBINER_TYPE UNSUPPORTED_EFFECT UNSUPPORTED_ENTRY_SIGNATURE UNSUPPORTED_EXTERNAL_FUNCTION
UNSUPPORTED_INDEX_CAPTURE UNSUPPORTED_INDEX_RESHAPE UNSUPPORTED_LAYOUT_HINT UNSUPPORTED_MODULE_OPERATION
UNSUPPORTED_NAN_REDUCTION_COMBINER UNSUPPORTED_OPERATION_ATTRIBUTE UNSUPPORTED_POINTER_BITCAST UNSUPPORTED_POINTER_TYPE
UNSUPPORTED_REDUCTION UNSUPPORTED_REDUCTION_COMBINER UNSUPPORTED_REDUCTION_RETURN_CAPTURE UNSUPPORTED_REDUCTION_TYPE
UNSUPPORTED_REGION_CAPTURE UNSUPPORTED_REGION_SHAPE UNSUPPORTED_RESULT_SCHEMA UNSUPPORTED_TYPE_OR_RANK UNUSED_BATCH_AXIS
VALUE_VARIATION_UNKNOWN VARYING_CONTROL_CONDITION VARYING_INDEX_NOT_IMPLEMENTED VARYING_LOOP_BOUND
VV_AGGREGATION_ANALYSIS_BUDGET_EXCEEDED VV_AGGREGATION_DOMAIN_NOT_PROVEN VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED
VV_SCAN_DOMAIN_NOT_SUPPORTED VV_POINTWISE_MEMORY_VIEW_REQUIRED VV_SYMBOLIC_LAYOUT_NOT_PROVEN VV_INDIRECT_MEMORY_NOT_SUPPORTED UNSUPPORTED_FINAL_EXECUTION_MODE
'''.split())
_RESOURCE_REASONS = ('LAYOUT_TARGET_RESOURCE_REJECTED', 'CV_TARGET_RESOURCE_REJECTED', 'VV_TARGET_RESOURCE_REJECTED')


@dataclass(frozen=True)
class BatchDecline:
    """A modeled stage result. Construction rejects unknown and contradictory reasons."""
    reason: str
    stage: str
    analysis: dict = None
    diagnostic: str = None
    factor: int = None
    axis: int = None

    def __post_init__(self):
        if self.reason not in _CAPABILITIES and self.reason not in _RESOURCE_REASONS:
            raise BatchCompileError(self.reason, stage=self.stage)
        if self.reason in _RESOURCE_REASONS and (self.stage != 'npubin' or not self.diagnostic):
            raise BatchCompileError('resource decline without matching evidence', stage=self.stage)

    def payload(self):
        return {key: value for key, value in vars(self).items() if value is not None}


def _classify(error, stage):
    from triton.compiler.errors import MLIRCompilationError
    cause = error
    while isinstance(cause, MLIRCompilationError) and cause.__cause__ is not None:
        cause = cause.__cause__
    evidence = []
    for stream in ('stdout', 'stderr'):
        value = getattr(cause, stream, None)
        if value:
            value = value.decode(errors='replace') if isinstance(value, bytes) else str(value)
            evidence.append(f'{stream}: {value[-_LOG_TAIL:]}')
    return 'InternalError', dict(kind=getattr(cause, 'kind', 'InternalError'), stage=getattr(cause, 'stage', stage),
                                 message='\n'.join([str(cause)[:_LOG_TAIL], *evidence]))


def _variant_key(source, backend, options, env_vars):
    from triton.runtime.cache import get_cache_key
    return hashlib.sha256(get_cache_key(source, backend, options, env_vars).encode()).hexdigest()


def _baseline_environment(source, backend, baseline_options, baseline):
    """Recover the submitted compiler environment from a cold or cached F1 result."""
    if baseline.metadata.hash != baseline.hash:
        raise BatchCompileError('baseline metadata disagrees with its cache key', kind='InvalidArtifact', stage='bind')
    # Triton flattens its uppercase cache environment into the kernel metadata.
    # Prove that projection against F1's actual key before using it in a child.
    env_vars = {key: value for key, value in baseline.metadata._asdict().items() if key.isupper()}
    normalized = backend.parse_options(dict(baseline_options, **source.parse_options()))
    if _variant_key(source, backend, normalized, env_vars) == baseline.hash:
        return env_vars
    return None


def _artifact_manifest(group, directory, variant):
    files = {}
    for name, location in group.items():
        path = Path(location)
        if not path.is_file() or path.is_symlink() or path.resolve() != directory / name or Path(name).name != name:
            raise ValueError(f'invalid candidate artifact: {name}')
        files[name] = dict(size=path.stat().st_size, digest=_file_digest(path))
    return dict(implementation=_implementation_identity(), variant=variant, files=files)


def _checked_group(manifest, directory, variant, name):
    """Read a complete immutable generation; the cache's get_group can omit missing files."""
    try:
        entries = manifest['files']
        if manifest['implementation'] != _implementation_identity() or manifest['variant'] != variant or not isinstance(
                entries, dict):
            raise ValueError('manifest identity')
        if not {f'{name}.json', f'{name}.npubin'}.issubset(entries):
            raise ValueError('missing metadata or binary')
        allowed = {f'{name}.{ext}' for ext in ('json', 'npubin', 'source', 'ttir', 'ttadapter')}
        if not entries.keys() <= allowed:
            raise ValueError('unexpected artifact names')
        group = {key: str(directory / key) for key in entries}
        if _artifact_manifest(group, directory, variant) != manifest:
            raise ValueError('artifact checksum or size changed')
        with (directory / f'{name}.npubin').open('rb') as stream:
            if stream.read(4) != b'\x7fELF':
                raise ValueError('missing ELF binary header')
        return group
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise BatchCompileError(str(error), kind='InvalidArtifact', stage='validate') from error


def _knob_overrides(group):
    # A fresh interpreter already inherits the parent's environment. An unset
    # variable and an explicitly set default can mean different things to CANN.
    return {name: value for name, value in vars(group).items() if name in group.knob_descriptors}


def _restore_knobs(knobs, body):
    # Restore the Python view without invoking setters that write to os.environ.
    vars(knobs.compilation).update(body['knobs'])
    knobs.compilation.instrumentation_mode = body['instrumentation_mode']
    vars(knobs.ascend).update(body['ascend_knobs'])
    vars(knobs.cache).update(dir=body['cache_dir'], dump_dir=body['dump_dir'])
    vars(knobs.autotuning).update(body['autotuning_knobs'])
    knobs.propagate_env = body['propagate_env']


_active_attempt = ContextVar('ascend_batch_compiler_attempt', default=None)


class _CandidateStages:
    """Child-only cache and stage binding for a single call to Triton's compiler."""

    def __init__(self, source, directory, writer, prepared=None):
        self.source, self.directory, self.writer = source, directory, writer
        self.prepared = prepared
        self.index_root = directory / 'core-cache'
        self.decline = None
        self.stop = Exception('candidate stage declined')

    def bind_writer(self, source, index, options):
        from triton import knobs
        if (source is not self.source or options.block_batching_factor <= 1
                or Path(index.cache_dir).parent != self.index_root):
            raise BatchCompileError('worker stage writer identity mismatch', stage='cache')
        # The core retains its private group manager. Backend tools and dumps use
        # the original configuration for the actual compiler stages.
        vars(knobs.cache)['dir'] = self.original_cache_dir
        return self.writer

    def wrap(self, ext, stage):

        def run(module, metadata):
            (self.directory / 'stage').write_text(ext)
            if ext == 'ttir' and self.prepared is not None:
                result = _restore_ttir(self.prepared, metadata, module.context, self.directory)
            else:
                result = stage(module, metadata)
            if isinstance(result, BatchDecline):
                if result.stage != ext:
                    raise BatchCompileError('decline does not match the running stage', stage=ext)
                self.decline = result
                raise self.stop
            return result

        return run

    def compile(self, compile_single, target, options, env_vars):
        from triton import knobs
        from triton.compiler.errors import MLIRCompilationError
        # The request directory is private and new, so no existing ordinary
        # group can be hit. The parent separately owns the generation directory.
        self.index_root.mkdir()
        if any(Path(self.writer.cache_dir).iterdir()):
            raise BatchCompileError('candidate generation is not empty', stage='cache')
        self.original_cache_dir = knobs.cache.dir
        token = _active_attempt.set(self)
        try:
            vars(knobs.cache)['dir'] = str(self.index_root)
            return compile_single(self.source, target, options, _env_vars=env_vars)
        except MLIRCompilationError as error:
            if error.__cause__ is self.stop and self.decline is not None:
                return self.decline
            raise
        finally:
            vars(knobs.cache)['dir'] = self.original_cache_dir
            _active_attempt.reset(token)


def _worker_input(body, directory):
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from .reuse.snapshot import decode
    target = GPUTarget(**body['target'])
    source = _frozen_source_type().from_wire(body['source'], directory)
    _restore_knobs(knobs, body)
    options = decode(body['options'])
    backend = make_backend(target)
    normalized = backend.parse_options(dict(options))
    if normalized.block_compile_context is None:
        raise ValueError('candidate worker requires explicit block_compile_context')
    if _variant_key(source, backend, normalized, body['env_vars']) != body['variant']:
        raise ValueError('worker source, backend, options or environment differ')
    return source, backend, options, normalized


def _compile(body, directory):
    from dataclasses import asdict
    from triton import knobs
    from triton.compiler.compiler import _compile as compile_single
    from triton.runtime.cache import FileCacheManager
    source, backend, options, normalized = _worker_input(body, directory)
    prepared = body.get('prepared')
    if prepared is not None:
        _check_ttir(prepared, body['variant'], normalized)
    target = backend.target
    cache = FileCacheManager(body['stage_key'])
    stage_dir = Path(cache.cache_dir).resolve()
    timings = {}
    if body['timing']:

        def collect(**kwargs):
            timings.update(asdict(kwargs['times']))

        knobs.compilation.listener = collect
    candidate = _CandidateStages(source, directory, cache, prepared).compile(compile_single, target, options,
                                                                             body['env_vars'])
    if isinstance(candidate, BatchDecline):
        return 'NotApplicable', candidate.payload()
    if candidate.hash != body['variant']:
        raise ValueError('compiled candidate identity differs')
    manifest = _artifact_manifest(candidate.metadata_group, stage_dir, candidate.hash)
    return 'Success', dict(manifest=manifest, timings=timings)


def _worker():
    # The bootstrap sets the core limit before Python processes site imports.
    directory = Path(sys.argv[1])
    request = json.loads((directory / 'request').read_bytes())
    operation, body = request['operation'], request['body']
    (directory / 'stage').write_text(operation)
    try:
        if request['protocol'] != _implementation_identity() or request['identity'] != _digest([operation, body]):
            raise ValueError('invalid request identity')
        if operation == 'compile':
            status, payload = _compile(body, directory)
        elif operation in ('analyze', 'probe'):
            status, payload = _native_report(operation, body, directory)
        elif operation == 'select':
            source, backend, options, _ = _worker_input(body, directory)
            report = _select_ttir(backend, source, options, body['env_vars'], body['contract'],
                                  body['scalar_arguments'], Path(body['output']))
            status, payload = 'Success', dict(report=report)
        else:
            raise ValueError('unknown worker operation')
    except Exception as error:
        status, payload = _classify(error, _stage(directory))
    reply = {key: request[key] for key in ('protocol', 'id', 'identity', 'operation')}
    reply.update(status=status, payload=payload)
    (directory / 'result').write_text(json.dumps(reply, allow_nan=False))


def _remove_stage(directory):
    if directory.exists():
        shutil.rmtree(directory)


@contextmanager
def _cache_lock(directory):
    """Serialize group reads and publication, never compilation, for one key."""
    import fcntl
    locks = directory.parent / '.block-locks'
    locks.mkdir(parents=True, exist_ok=True)
    previous = directory.parent / '.block-staging' / (directory.name + '.previous')
    with (locks / directory.name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Recover a writer interrupted between the two directory renames.
        if previous.exists():
            if directory.exists() and any(directory.glob('__grp__*.json')):
                _remove_stage(previous)
            else:
                if directory.exists():
                    directory.rmdir()  # Only an empty cache-manager placeholder is removable.
                previous.replace(directory)
        yield previous


@contextmanager
def flat_cache(variant):
    from triton import knobs
    from triton.runtime.cache import FileCacheManager, get_cache_manager, _base32
    directory = Path(knobs.cache.dir).resolve() / _base32(variant)
    with _cache_lock(directory):
        cache = get_cache_manager(variant)
        if type(cache) is not FileCacheManager or Path(cache.cache_dir).resolve() != directory:
            raise BatchCompileError('nonlocal block cache', kind='InvalidArtifact', stage='cache')
        yield cache


def _new_stage(cache):
    from triton.runtime.cache import FileCacheManager
    directory = Path(cache.cache_dir).resolve().parent / '.block-staging' / uuid4().hex
    return FileCacheManager(str(directory))


def _publish_artifacts(cache, stage, group, manifest=None):
    """Move validated files into the ordinary key directory without copying bytes."""
    from triton.runtime.cache import FileCacheManager
    directory = Path(cache.cache_dir).resolve()
    flat = {name: str(directory / name) for name in group}
    metadata_name, = (name for name in group if name.endswith('.json'))
    writer = FileCacheManager(str(stage))
    writer.put_group(metadata_name, flat)
    if manifest is not None:
        writer.put(json.dumps(manifest), _MANIFEST, binary=False)
    with _cache_lock(directory) as previous:
        if directory.exists():
            directory.replace(previous)
        try:
            stage.replace(directory)
        except BaseException:
            # A signal can arrive after rename committed. Never remove the new
            # visible group; a later reader can discard its previous backup.
            if not directory.exists() and previous.exists():
                previous.replace(directory)
            raise
        _remove_stage(previous)
    return flat


class _BaselineWriter:
    """Stage F1 through the existing compiler and publish before its listener runs."""

    def __init__(self, cache):
        self.cache = cache
        self.writer = _new_stage(cache)

    def __getattr__(self, name):
        return getattr(self.writer, name)

    def commit(self, source, group, variant):
        from triton.compiler.compiler import CompiledKernel
        stage = Path(self.writer.cache_dir)
        # Forced compilation can inherit old IR entries from get_group(). Only
        # files produced in this attempt belong to the replacement directory.
        group = {name: path for name, path in group.items() if Path(path).parent == stage}
        result = CompiledKernel(source, group, variant)
        if result.metadata.hash != variant:
            raise BatchCompileError('baseline artifact identity mismatch', kind='InvalidArtifact', stage='cache')
        result.metadata_group = _publish_artifacts(self.cache, stage, group)
        return result


@contextmanager
def baseline_writer(cache):
    writer = _BaselineWriter(cache)
    try:
        yield writer
    finally:
        _remove_stage(Path(writer.cache_dir))


def _worker_request(backend, source, options, env_vars, variant):
    from dataclasses import asdict
    from triton import knobs
    from .reuse.snapshot import encode
    return dict(source=source.to_wire(), target=asdict(backend.target), env_vars=env_vars,
                options=encode(dict(options)), variant=variant, cache_dir=str(Path(knobs.cache.dir).resolve()),
                dump_dir=str(Path(knobs.cache.dump_dir).resolve()), knobs=_knob_overrides(knobs.compilation),
                instrumentation_mode=knobs.compilation.instrumentation_mode, ascend_knobs=_knob_overrides(knobs.ascend),
                autotuning_knobs=_knob_overrides(knobs.autotuning), propagate_env=knobs.propagate_env)


def _cacheable_decline(payload):
    return (isinstance(payload, dict) and payload.keys() <= {'reason', 'stage', 'analysis'}
            and payload.get('stage') == 'ttir' and payload.get('reason') in _CACHEABLE_DECLINES
            and ('analysis' not in payload or isinstance(payload['analysis'], dict)))


def _candidate_cache(variant):
    from triton.runtime.cache import get_cache_manager
    return get_cache_manager(_digest(['batch_artifacts', _implementation_identity(), variant]))


def _remember_decline(cache, variant, payload):
    # Replaying a cached selection re-reports its declines, so only write when
    # the stored record is absent or says something else. Rewriting an identical
    # record would swap the inode and bump mtime, which strict AOT cache
    # inventories compare and report as a modified artifact.
    if _cacheable_decline(payload) and _cached_decline(cache, variant) != payload:
        cache.put(
            json.dumps(
                dict(implementation=_implementation_identity(), variant=variant, decline=payload,
                     digest=_digest(payload))), _DECLINE, binary=False)


def _pack_ttir(module, metadata, output):
    from triton._C.libtriton import ascend
    data = ascend.serialize_block_input(module)
    with output.open('xb') as stream:
        stream.write(data)
    return dict(variant=metadata['hash'], digest=hashlib.sha256(data).hexdigest(), report=metadata['block_batching'])


def _check_ttir(prepared, variant, options):
    """Bind the selected frontend to exactly the candidate being compiled."""
    report = prepared['report']
    if (prepared.keys() != {'variant', 'digest', 'path', 'report'} or prepared['variant'] != variant
            or report.get('plan_id') != variant or report.get('compile_status') != 'REWRITTEN'
            or report.get('owner') != 'block_batching'
            or report.get('candidate_factor') != options.block_batching_factor
            or report.get('requested_axis') != options.block_batching_axis
            or report.get('selected_axis') not in (0, 1, 2)):
        raise BatchCompileError('selected TTIR identity differs', kind='InvalidArtifact', stage='ttir')


def _restore_ttir(prepared, metadata, context, directory):
    from triton._C.libtriton import ir
    if metadata['hash'] != prepared['variant']:
        raise BatchCompileError('prepared TTIR cache identity differs', kind='InvalidArtifact', stage='ttir')
    path = directory / 'selected.ttir'
    data = Path(prepared['path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != prepared['digest']:
        raise BatchCompileError('selected TTIR bytes changed', kind='InvalidArtifact', stage='ttir')
    path.write_bytes(data)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    metadata['block_batching'] = prepared['report']
    return module


def _cached_decline(cache, variant):
    path = cache.get_file(_DECLINE)
    if path:
        try:
            record = json.loads(Path(path).read_bytes())
            payload = record['decline']
            if (_cacheable_decline(payload)
                    and record == dict(implementation=_implementation_identity(), variant=variant, decline=payload,
                                       digest=_digest(payload))):
                return payload
        except (OSError, ValueError, KeyError, TypeError):
            pass  # Incomplete or stale negative entries require fresh analysis.
    return None


class CandidateCompiler:
    """Own one bundle request and at most one resource-directed retry."""

    def __init__(self, backend, source, env_vars, *, prepared=None):
        self.backend, self.source, self.env_vars = backend, source, dict(env_vars)
        self.prepared = prepared

    def _variant(self, options, pending, *, cached_only=False):
        from triton import knobs
        from triton.compiler.compiler import CompileTimer

        listener = knobs.compilation.listener
        timer = CompileTimer() if listener else None
        normalized = self.backend.parse_options(dict(options))
        variant = _variant_key(self.source, self.backend, normalized, self.env_vars)
        if self.prepared is not None:
            _check_ttir(self.prepared, variant, normalized)
        name = self.source.name[:150]
        if Path(name).name != name or not name:
            raise BatchCompileError('invalid candidate artifact basename', kind='InvalidArtifact')
        with ExitStack() as reading:
            cache = reading.enter_context(flat_cache(variant))
            index = cache.get_file(_MANIFEST)
            if index and not knobs.compilation.always_compile:
                try:
                    manifest = json.loads(Path(index).read_bytes())
                    group = _checked_group(manifest, Path(cache.cache_dir).resolve(), variant, name)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    raise BatchCompileError(f'invalid published index: {error}', kind='InvalidArtifact',
                                            stage='cache') from error
                # Keep the read lock until CompiledKernel has read the complete
                # group and the parent has bound its execution contract.
                pending.enter_context(reading.pop_all())
                return None, (cache, None, group, variant, timer.end() if timer else None)
        if cached_only:
            return None, None
        decline_cache = _candidate_cache(variant)
        if not knobs.compilation.always_compile:
            refusal = _cached_decline(decline_cache, variant)
            if refusal is not None:
                return refusal, None
        body = _worker_request(self.backend, self.source, options, self.env_vars, variant)
        if self.prepared is not None:
            body['prepared'] = self.prepared
        stage_dir = Path(_new_stage(cache).cache_dir).resolve()
        body.update(stage_key=str(stage_dir), timing=bool(listener))
        pending.callback(_remove_stage, stage_dir)
        outcome = _attempt('compile', body)
        if outcome.status == 'NotApplicable':
            refusal = outcome.payload
            if (refusal['reason'] == 'LAYOUT_TARGET_RESOURCE_REJECTED'
                    and (refusal.get('stage') != 'npubin' or refusal.get('factor') != normalized.block_batching_factor
                         or refusal.get('axis') != normalized.block_batching_axis
                         or normalized.block_batching_layout != 'auto')):
                raise BatchCompileError('layout refusal does not match the attempt', kind='ProtocolError')
            if refusal['reason'] in _RESOURCE_REASONS and (refusal.get('stage') != 'npubin'
                                                           or not isinstance(refusal.get('diagnostic'), str)):
                raise BatchCompileError('invalid resource refusal evidence', kind='ProtocolError')
            _remember_decline(decline_cache, variant, refusal)
            return refusal, None
        manifest = outcome.payload['manifest']
        group = _checked_group(manifest, stage_dir, variant, name)
        try:
            timings = knobs.CompileTimes(**outcome.payload['timings']) if timer else None
        except (KeyError, TypeError) as error:
            raise BatchCompileError('invalid compilation timing record', kind='ProtocolError') from error
        return None, (cache, dict(stage=stage_dir, manifest=manifest), group, variant, timings)

    def compile(self, baseline, options, request, positions, *, allow_layout_retry=True, cached_only=False):
        with ExitStack() as pending:
            return self._compile_and_bind(baseline, options, request, positions, pending, allow_layout_retry,
                                          cached_only)

    def _compile_and_bind(self, baseline, options, request, positions, pending, allow_layout_retry=True,
                          cached_only=False):
        from triton import knobs
        from triton.compiler.compiler import CompiledKernel, _notify_compilation_listener
        options = dict(options)
        try:
            if cached_only:
                decline, compiled = self._variant(options, pending, cached_only=True)
                if compiled is None:
                    return None
            else:
                decline, compiled = self._variant(options, pending)
            retry = None
            if (allow_layout_retry and decline and decline['reason'] == 'LAYOUT_TARGET_RESOURCE_REJECTED'
                    and decline.get('stage') == 'npubin' and decline.get('factor') == request.factor
                    and decline.get('axis') == request.axis and options.get('block_batching_layout', 'auto') == 'auto'):
                retry = {key: decline[key] for key in ('reason', 'stage', 'diagnostic')}
                pending.close()
                decline, compiled = self._variant(dict(options, block_batching_layout='semantic_only'), pending)
            if decline:
                return rejected_bundle(baseline, request, decline, positions, retry)
            cache, record, group, variant, timings = compiled
            try:
                candidate = CompiledKernel(self.source, group, variant)
                normalized = self.backend.parse_options(dict(options))
                if (candidate.metadata.hash != variant or self.backend.target != candidate.metadata.target or
                        candidate.metadata.block_batching_backend_revision != normalized.block_batching_backend_revision
                        or json.dumps(candidate.metadata.block_compile_context) != json.dumps(
                            normalized.block_compile_context)):
                    raise ValueError('artifact metadata disagrees with candidate identity')
                report = validated_candidate_report(candidate, request)
                if retry:
                    report['layout'] = dict(report['layout'], requested_policy='auto', selected_policy='semantic_only',
                                            compile_fallback=retry)
                bundle = BatchKernel(baseline, candidate, request, report, positions, publish_manifest=False)
            except Exception as exc:
                raise BatchCompileError(str(exc), kind='InvalidArtifact', stage='bind') from exc
        except BatchCompileError as error:
            # F1 is already compiled. Release private artifacts and cache locks
            # before falling back; publication and listener errors still propagate.
            pending.close()
            decline = dict(reason='CANDIDATE_COMPILATION_FAILED', failure_kind=error.kind, stage=error.stage,
                           diagnostic=str(error))
            return rejected_bundle(baseline, request, decline, positions)
        if record is not None:
            group = _publish_artifacts(cache, record['stage'], group, record['manifest'])
            candidate.metadata_group = group
        pending.close()
        bundle.publish_manifest()
        if knobs.compilation.listener:
            _notify_compilation_listener(knobs.compilation.listener, src=self.source,
                                         metadata=candidate.metadata._asdict(), metadata_group=group, times=timings,
                                         cache_hit=record is None)
        return bundle


# Prepare and compile a baseline/candidate bundle.
def analyze_request(mod, request, binding=None, *, report_listener=None):
    """Run native preflight in a worker. Observe its completed report in the caller."""
    if request.factor == 1:
        return {
            "report_version": 1, "compile_status": "DISABLED", "requested_factor": 1, "requested_axis": request.axis,
            "applied_factor": 1, "owner": "none", "reason": "DISABLED"
        }
    # MLIR shapes and the native launch contract use signed i32 extents.
    # A positive Python integer outside that capability is not a config error.
    if request.factor > I32_MAX:
        return {
            "report_version": 1, "compile_status": "REJECTED", "requested_factor": request.factor, "requested_axis":
            request.axis, "applied_factor": 1, "owner": "none", "reason": "FACTOR_OUT_OF_RANGE"
        }
    if binding is not None:
        from types import BuiltinFunctionType
        analyze = getattr(binding, 'analyze_block_batching', None)
        if analyze is None:
            raise RuntimeError("block_batching requires a matching rebuilt Ascend C++ extension")
        # An arbitrary Python wrapper may itself call native MLIR. Only the
        # canonical pybind function can be reconstructed in the new interpreter.
        native_analyze = None
        if isinstance(analyze, BuiltinFunctionType):
            from triton._C.libtriton import ascend
            native_analyze = getattr(ascend.passes.ttir, 'analyze_block_batching', None)
        if analyze is not native_analyze:
            raise BatchCompileError(
                'custom analysis bindings cannot be reconstructed in the worker. '
                'use report_listener to observe native reports', kind='UnsupportedBinding', stage='analyze')
    report = isolated_report('analyze', str(mod), request.factor, request.axis)
    if report_listener is not None:
        report_listener(deepcopy(report))
    return report


def probe_request(mod, request, layout_policy='semantic_only', cv_batch_matmul=False):
    if request.factor == 1 or request.factor > I32_MAX:
        return analyze_request(mod, request)
    return isolated_report('probe', str(mod), request.factor, request.axis, layout_policy, cv_batch_matmul)


def _runtime_positions(src):
    constants = getattr(src, "constants", {})
    result = []
    for index, name in enumerate(src.fn.arg_names):
        signature = src.signature.get(name, src.signature.get(index))
        if not isinstance(signature, str):
            return BatchDecline("NESTED_SIGNATURE_NOT_SUPPORTED", "signature")
        if signature != "constexpr" and (index, ) not in constants and index not in constants and name not in constants:
            result.append(index)
    return result


def _freeze_source(backend, src, baseline_options, backend_revision, *, scalar_positions=()):
    """Generate frontend IR once, then parse the same immutable snapshot per variant."""
    from triton._C.libtriton import ascend, ir
    from triton.compiler.compiler import ASTSource
    from triton.runtime.cache import get_cache_manager
    if not isinstance(src, ASTSource) or hasattr(src, "block_batching_source_hash"):
        return src
    options = backend.parse_options(baseline_options)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = src.make_ir(backend.target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                         context)
    # Vendor-compatible text deliberately omits newer LLVM properties. Use
    # lossless bytecode for compiler-internal snapshots (including tl.assume).
    data = ascend.serialize_block_input(module)
    fingerprint = hashlib.sha256((src.hash() + "\n" + backend_revision + "\n").encode() + data).hexdigest()
    from triton.runtime.cache import FileCacheManager
    cache = get_cache_manager(fingerprint)
    if type(cache) is not FileCacheManager:
        return BatchDecline("CUSTOM_CACHE_NOT_SUPPORTED", "freeze")
    # The fingerprint digests this snapshot, so an entry already stored under it
    # is byte-identical. Rewriting it would swap the inode and bump mtime, which
    # strict AOT cache inventories compare and report as a modified artifact.
    path = cache.get_file("block_batching.original.ttir")
    if path is None:
        path = cache.put(data, "block_batching.original.ttir", binary=True)

    frozen = _frozen_source_type()(src, path, fingerprint, hashlib.sha256(data).hexdigest())
    if scalar_positions:
        frozen.block_auto_data_arguments = tuple(
            src.fn.arg_names[scalar_positions[i]]
            for i in ascend.block_data_only_arguments(module, len(scalar_positions)))
    return frozen


def rejected_bundle(baseline, request, decline, positions=(), retry=None):
    reason = decline['reason']
    report = dict(report_version=1, compile_status='REJECTED', owner='none', requested_factor=request.factor,
                  requested_axis=request.axis, applied_factor=1, reason=reason)
    if decline.get('analysis') is not None:
        report['candidate_analysis'] = decline['analysis']
    if 'diagnostic' in decline:
        report.update(backend_diagnostic=decline['diagnostic'], stage=decline['stage'])
    if 'failure_kind' in decline:
        report['failure_kind'] = decline['failure_kind']
    if retry:
        report['layout'] = dict(requested_policy='auto', selected_policy='baseline', compile_fallback=retry)
    return BatchKernel(baseline, None, request, report, positions)


def _freeze_refusal(normalized):
    from triton import knobs
    if knobs.compilation.override or getattr(normalized, 'ir_override', None):
        return 'IR_OVERRIDE_NOT_SUPPORTED'
    if knobs.cache.manager_class is not None or knobs.cache.remote_manager_class is not None:
        return 'CUSTOM_CACHE_NOT_SUPPORTED'
    return None


def _candidate_refusal(backend, src, normalized):
    from .utils import backend_policy
    if not supports_target(backend.target.arch):
        return 'TARGET_NOT_VALIDATED'
    if normalized.is_pure_simt or normalized.compile_mode == 'simt_only':
        return 'SIMT_NOT_SUPPORTED'
    if backend_policy not in (None, 'torch_npu'):
        return 'FRAMEWORK_NOT_VALIDATED'
    if not hasattr(src, 'fn'):
        return 'AST_SOURCE_REQUIRED'
    return None


def compile_bundle(backend, src, options, compile_variant):
    request = BatchRequest(options.get('block_batching_factor', 1), options.get('block_batching_axis', -1))
    if request.factor == 1:
        return compile_variant(dict(options), src)
    normalized = backend.parse_options(dict(options))
    baseline_options = dict(options, block_batching_factor=1, block_batching_axis=-1)
    baseline_options.pop('block_batching_grid', None)
    refusal = _freeze_refusal(normalized)
    frozen = src if refusal else _freeze_source(backend, src, baseline_options,
                                                normalized.block_batching_backend_revision)
    if isinstance(frozen, BatchDecline):
        refusal, frozen = frozen.reason, src
    baseline = compile_variant(baseline_options, frozen)
    refusal = refusal or _candidate_refusal(backend, src, normalized)
    if refusal:
        return rejected_bundle(baseline, request, dict(reason=refusal))
    positions = _runtime_positions(src)
    if isinstance(positions, BatchDecline):
        return rejected_bundle(baseline, request, positions.payload())
    env_vars = _baseline_environment(frozen, backend, baseline_options, baseline)
    if env_vars is None:
        return rejected_bundle(baseline, request, dict(reason='BASELINE_ENVIRONMENT_NOT_PROVEN'), positions)
    return CandidateCompiler(backend, frozen, env_vars).compile(baseline, options, request, positions)


# Candidate validation

VALIDATION_POLICY = "ta_only"
CV_VALIDATION_POLICY = "cv_integer_rank_two"

CV_MASKED_BATCH_LOWERINGS = ("rank3_masked_batch_v1", "rank3_uniform_control_batch_v1")
CV_SPATIAL_LOWERINGS = (
    "m_concat_matmul",
    "n_concat_matmul",
    "m_concat_matmul_uniform_control",
    "n_concat_matmul_uniform_control",
)

# Both launch-policy selection and final validation must use the same set.
# These lowerings retain the hidden ORIGINAL grid while AutoBlockify iterates
# over the transformed grid. Eligibility still requires MIX, no blacklist,
# no persistent cap, and the owned v3 grid/effect contract below.
CV_AUTO_BLOCKIFY_LOWERINGS = (
    "batched_matmul",
    *CV_MASKED_BATCH_LOWERINGS,
    *CV_SPATIAL_LOWERINGS,
    "static_uniform_control_lanes_v1",
    "static_integer_lanes_v1",
)


def _has_dot(mod):
    """Classify actual IR operations, including dots inside nested regions."""
    found = False

    def visit(op):
        nonlocal found
        if op.get_name() == "tt.dot":
            found = True

    mod.walk(visit)
    return found


def _has_independent_row_layout(report):
    """Recognize top-level row accesses already covered by the source proof.

    This does not certify the backend memory form. The subsequent lowering
    check and per-launch byte-domain proof remain mandatory.
    """
    if any(report.get("operations", {}).get(op) for op in ("scf.for", "scf.if")):
        return False
    accesses = report.get("layout", {}).get("accesses", [])
    return bool(accesses) and all(
        access.get("control_flow_independent") is True and access.get("proof_scope") == "existing_guard_no_wrap"
        and access.get("action") == "Keep" and access.get("rewritten") is False
        and access.get("reason") == "ALREADY_STRUCTURED" and access.get("mask_class") == "independent_axes" and
        (shape := access.get("original_shape", [])) and all(type(extent) is int and extent > 0
                                                            for extent in shape) and sum(extent != 1
                                                                                         for extent in shape) <= 1
        for access in accesses)


def vv_layout_refusal(report):
    """Conservative structural matching for independent row pointwise bodies.

    Proven top-level rows may use the structured backend path. Incomplete
    layout evidence, shared accesses and control-flow bodies retain the
    existing refusal. No kernel names or measured timings enter this policy.
    """
    if (report.get("owner") != "block_batching" or report.get("cv_mode") != "disabled"
            or report.get("lane_width", 1) <= 1):
        return None
    # An unsupported symbolic bridge leaves coupled lane/local tail masks.
    # Structured lowering can implement their store as a full-tile read/select/
    # write, touching bytes owned by another program even when the source mask
    # proves disjoint writes. Require the layout proof before backend lowering.
    if any(
            access.get("reason") == "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED"
            for access in report.get("layout", {}).get("accesses", [])):
        return "VV_SYMBOLIC_LAYOUT_NOT_PROVEN"
    if _has_independent_row_layout(report):
        return None
    operations = report.get("operations", {})
    if (not operations.get("tt.load") or not operations.get("tt.store")
            or any(operations.get(name) for name in ("tt.reduce", "tt.scan", "tt.dot"))):
        return None
    accesses = report.get("layout", {}).get("accesses", [])
    if (any(operations.get(name) for name in ("scf.for", "scf.if"))
            and not all(access.get("control_flow_independent") is True for access in accesses)):
        return None

    def row_rank(access):
        shape = access.get("original_shape", [])
        if any(type(extent) is not int or extent <= 0 for extent in shape):
            return None
        # Retain the existing distinction between scalar accesses and a
        # one-element row while ignoring singleton coordinate dimensions.
        return max(1, sum(extent != 1 for extent in shape)) if shape else 0

    independent = [access for access in accesses if access.get("mask_class") == "independent_axes"]
    if independent and all(
            access.get("action") == "Keep" and access.get("rewritten") is False and (
                (access.get("mask_class") == "independent_axes" and row_rank(access) == 1) or
                (access.get("mask_class") == "shared" and row_rank(access) in (0, 1))) for access in accesses):
        return "VV_POINTWISE_MEMORY_VIEW_REQUIRED"
    return None


def vv_computation_refusal(report):
    """Require the native original-domain contract, independently of memory.

    The native verifier checks combiners, effects and loop-carried values.
    This boundary checks that their domain contract reached the compiler;
    neither operation counts nor a successful memory conversion replace it.
    """
    if (report.get("owner") != "block_batching" or report.get("cv_mode") != "disabled"
            or report.get("lane_width", 1) <= 1):
        return None
    computation = report.get("computation", {})
    schedule = "sequential_iterations" if report.get("vv_lowering") == "sequential_iterations_v1" else "program_lanes"
    if (computation.get("version") != 2 or computation.get("scope") != "normalized_original_program"
            or computation.get("stage") != "semantic_ttir_before_memory_views"
            or computation.get("schedule") != schedule or computation.get("lane_policy") != "separate_original_domains"
            or not isinstance(computation.get("aggregations"), list)):
        return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
    expected = {"reduce": "original_program_reduction", "scan": "independent_row_scan"}
    counts = {kind: 0 for kind in expected}
    target_ids = set()
    for source_id, aggregation in enumerate(computation["aggregations"]):
        if (not isinstance(aggregation, dict) or type(aggregation.get("id")) is not int
                or aggregation["id"] != source_id):
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        kind = aggregation.get("kind")
        if kind not in expected or aggregation.get("domain") != expected[kind]:
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        axis = aggregation.get("original_axis")
        shape = aggregation.get("original_shape")
        targets = aggregation.get("mapped_operations")
        if (type(axis) is not int or not isinstance(shape, list) or not 0 <= axis < len(shape)
                or any(type(d) is not int or d <= 0 for d in shape) or not isinstance(targets, list) or not targets
                or (schedule == "program_lanes" and len(targets) != 1)):
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        for target in targets:
            if not isinstance(target, dict):
                return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
            prefix = target.get("batch_prefix")
            target_id = target.get("id")
            if (type(prefix) is not bool or (schedule == "sequential_iterations" and prefix)
                    or type(target_id) is not int or target_id < 0 or target_id in target_ids
                    or type(target.get("axis")) is not int or type(aggregation.get("lifted_axis")) is not int
                    or target.get("axis") != axis + int(prefix) or aggregation.get("lifted_axis") != target.get("axis")
                    or target.get("shape") != ([report["lane_width"]] + shape if prefix else shape)):
                return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
            target_ids.add(target_id)
        counts[kind] += 1
    if target_ids != set(range(len(target_ids))):
        return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
    if any(count != report.get("operations", {}).get("tt." + kind, 0) for kind, count in counts.items()):
        return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
    return None


def vv_memory_lowering_refusal(report):
    """Keep VV candidates on supported memory paths after layout lowering.

    Independent row reductions and scans remain supported. Their presence
    does not prove that a batched access became a structured memory view:
    reject residual indirect GM helpers regardless of the compute body.
    Internal tensor gathers and SIMT arithmetic are not memory refusals.
    """
    if (report.get("owner") != "block_batching" or report.get("cv_mode") != "disabled"
            or report.get("lane_width", 1) <= 1):
        return None
    observation = report.get("layout", {}).get("lowering_observation")
    if (not isinstance(observation, dict) or observation.get("stage") != "ttadapter"
            or observation.get("scope") != "module" or any(
                type(observation.get(key)) is not int or observation[key] < 0
                for key in ("indirect_load_ops", "indirect_store_ops"))):
        return "VV_MEMORY_LOWERING_NOT_PROVEN"
    if observation.get("indirect_load_ops", 0) or observation.get("indirect_store_ops", 0):
        return "VV_INDIRECT_MEMORY_NOT_SUPPORTED"
    return None


def memory_compile_options(metadata, compiler_path, supports_inlining):
    """Inline contiguous or proved independent-row DMA in VV candidates.

    This is a lowering policy, not a factor selector or a profitability test.
    Unsupported compiler versions retain their normal candidate compilation.
    """
    report = metadata.get("block_batching", {})
    lowering = report.get("memory_lowering", {})
    observation = report.get("layout", {}).get("lowering_observation", {})
    row_copy = (_has_independent_row_layout(report) and observation.get("stage") == "ttadapter"
                and observation.get("scope") == "module" and observation.get("indirect_load_ops") == 0
                and observation.get("indirect_store_ops") == 0 and type(observation.get("memref_copy_ops")) is int
                and observation["memref_copy_ops"] > 0)
    if (metadata.get("block_batching_factor", 1) <= 1 or report.get("owner") != "block_batching"
            or report.get("cv_mode") != "disabled" or not (lowering.get("dynamic_contiguous_copy") is True or row_copy)
            or not metadata["target"].arch.startswith("Ascend950") or metadata.get("mix_mode") != "aiv"
            or metadata.get("parallel_mode") != "simd"):
        return []
    lowering["structured_row_copy"] = row_copy
    lowering["libcall_inlining"] = bool(supports_inlining(compiler_path))
    return ["--enable-lib-call-no-inline=false"] if lowering["libcall_inlining"] else []


def validate_vv_loop_contract(metadata):
    report = metadata.get('block_batching', {})
    guard = report.get('guard', {})
    grouped = report.get('vv_lowering') == 'sequential_iterations_v1'
    if not grouped and 'loop_schedule' not in guard:
        return False
    try:
        loop = iteration_schedule(guard, report['lane_width'])
    except (GuardFailure, KeyError, TypeError) as error:
        raise BatchCompileError('VV_LOOP_SCHEDULE_MISMATCH', kind='InvalidArtifact', stage='validate') from error
    if (not grouped or loop is None or report.get('cv_mode') != 'disabled'
            or metadata.get('program_grid_transforms') is not None
            or metadata.get('program_grid_mapping_applied') is not False
            or metadata.get('row_coalescing_applied') is not False or metadata.get('ptsm_cap_authorized') is not False
            or metadata.get('coalesce_factor', 1) != 1):
        raise BatchCompileError('VV_LOOP_GRID_CONTRACT_MISMATCH', kind='InvalidArtifact', stage='validate')
    return True


def _validate_cv_contract(metadata):
    from .program_grid import normalize_program_grid_transforms
    report = metadata["block_batching"]
    full_tile_lowerings = ("rank3_full_tile_batch_v1", "rank3_full_tile_batch_v2")
    lowerings = {
        "independent_batch_v1": ("batched_matmul", "static_masked_lanes_v1", "static_uniform_control_lanes_v1",
                                 "static_integer_lanes_v1", *CV_MASKED_BATCH_LOWERINGS, *full_tile_lowerings),
        "spatial_concat_v1":
        CV_SPATIAL_LOWERINGS,
    }
    if report.get("cv_lowering") not in lowerings.get(report.get("cv_mode"), ()):
        raise BatchCompileError("CV_LOWERING_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    if report.get("cv_lowering") == "static_integer_lanes_v1":
        expected = dict(version=1, input_bits=8, accumulator_bits=32, lane_semantics="original_program_clone",
                        dot_rank=2)
        proof = report.get("guard", {}).get("cv_integer_contract")
        if type(proof) is not dict or proof != expected or any(
                type(proof.get(k)) is not int for k in ('version', 'input_bits', 'accumulator_bits', 'dot_rank')):
            raise BatchCompileError("CV_INTEGER_LANE_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    uniform_contracts = {
        "static_uniform_control_lanes_v1": ("original_program_clone", 2),
        "m_concat_matmul_uniform_control": ("spatial_concatenation", 2),
        "n_concat_matmul_uniform_control": ("spatial_concatenation", 2),
        "rank3_uniform_control_batch_v1": ("independent_batch", 3),
    }
    if report.get("cv_lowering") in uniform_contracts:
        semantics, rank = uniform_contracts[report["cv_lowering"]]
        proof = report.get("guard", {}).get("cv_control_flow_contract", {})
        if (type(proof) is not dict or proof.get("version") != 1 or proof.get("lane_semantics") != semantics
                or proof.get("uniform_bounds") is not True or proof.get("dot_rank") != rank
                or type(proof.get("for_count")) is not int or proof["for_count"] < 0
                or type(proof.get("if_count")) is not int or proof["if_count"] < 0
                or proof["for_count"] + proof["if_count"] == 0):
            raise BatchCompileError("CV_UNIFORM_CONTROL_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    if report.get("cv_lowering") in full_tile_lowerings:
        if (metadata.get("enable_hivm_batch_matmul") is not True
                or report.get("guard", {}).get("require_full_masks") is not True):
            raise BatchCompileError("CV_FULL_TILE_BATCH_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    if report.get("cv_lowering") in CV_MASKED_BATCH_LOWERINGS:
        if (metadata.get("enable_hivm_batch_matmul") is not True or "require_full_masks" in report.get("guard", {})):
            raise BatchCompileError("CV_MASKED_BATCH_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
        if (report.get("cv_memory_lowering") != "full_reduction_guard_v3"
                or report.get("guard", {}).get("require_same_fractal_bounds") is not True):
            raise BatchCompileError("CV_MASKED_BATCH_MEMORY_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
        contract = report["guard"].get("cv_mask_contract")
        if (type(contract) is not dict or contract.get("version") != 1 or type(contract.get("inputs")) is not list
                or len(contract["inputs"]) != 2 or type(contract.get("outputs")) is not list
                or not contract["outputs"]):
            raise BatchCompileError("CV_MASKED_BATCH_DOT_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    if report.get("tail_policy") != "full_groups_only":
        raise BatchCompileError("CV_TAIL_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    contract = normalize_program_grid_transforms(metadata.get("program_grid_transforms"))
    expected = dict(order=0, kind="ceil_div", axis=report["selected_axis"], factor=report["lane_width"],
                    persistent_coverage=False, grid_stride_abi_verified=False)
    if (contract is None or contract["version"] != 3 or contract["hidden_extent_axes"] != [0, 1, 2]
            or contract["transforms"] != [expected]):
        raise BatchCompileError("CV_GRID_CONTRACT_MISMATCH", kind='InvalidArtifact', stage='validate')
    if (metadata.get("program_grid_mapping_applied") is not True
            or any(metadata.get(key) is not False for key in ("row_coalescing_applied", "ptsm_cap_authorized"))):
        raise BatchCompileError("CV_MAPPING_CONFLICT", kind='InvalidArtifact', stage='validate')
    auto_blockify = metadata.get("auto_blockify_enabled")
    if auto_blockify is not False and auto_blockify is not True:
        raise BatchCompileError("CV_MAPPING_CONFLICT", kind='InvalidArtifact', stage='validate')
    if auto_blockify and (report.get("cv_lowering") not in CV_AUTO_BLOCKIFY_LOWERINGS or metadata.get("mix_mode")
                          != "mix" or metadata.get("has_auto_blockify_blacklist_op") is not False):
        return BatchDecline("CV_AUTO_BLOCKIFY_NOT_PROVEN", 'npubin')
    # v1 validates independent programs, not cross-program synchronization.
    # Standard MIX/AIC workspace and per-core CV synchronization are retained.
    locks = metadata.get("sync_block_lock_layout", 0)
    if type(locks) is not int or locks != 0:
        return BatchDecline("CV_GLOBAL_SYNC_NOT_SUPPORTED", 'npubin')
    task = metadata.get("bs_task_type", 0)
    if type(task) is not int or (task != 0 and task // 10 not in (1, 2, 3, 4)):
        raise BatchCompileError("CV_INVALID_TASK_TYPE", kind='InvalidArtifact', stage='validate')


def validate_compilation_result(metadata):
    # Reuse the normal launcher's callback/default-zero workspace contract.
    # Explicit invalid values must not silently become the default.
    workspace = metadata.get("workspace_size", 0)
    if type(workspace) is not int or workspace < 0:
        raise BatchCompileError("INVALID_WORKSPACE_SIZE", kind='InvalidArtifact', stage='validate')
    cv = metadata["block_batching"].get("cv_mode") in ("independent_batch_v1", "spatial_concat_v1")
    if metadata.get("is_pure_simt") or metadata.get("mix_mode") not in (("mix", "aic") if cv else ("aiv", )):
        return BatchDecline("UNSUPPORTED_FINAL_EXECUTION_MODE", 'npubin')
    if cv:
        decline = _validate_cv_contract(metadata)
        if decline is not None:
            return decline
    else:
        validate_vv_loop_contract(metadata)
    metadata["block_batching"].update(
        compile_status="COMPILED_GUARDED",
        owner="block_batching",
        validation_policy=CV_VALIDATION_POLICY if cv else VALIDATION_POLICY,
        resource_validation="backend_compile_success",
        execution_mode_validation="standard_backend_metadata",
        internal_simt="not_inspected",
        workspace_bytes=workspace,
        workspace_source="callback" if "workspace_size" in metadata else "standard_backend_default",
    )


def validated_candidate_report(candidate, request):
    """Check the complete compiled candidate before publishing its report.

    Preserve the existing check order and shallow report-copy semantics.
    Runtime proof, lazy handle initialization and variant selection are separate.
    """
    native_report = getattr(candidate.metadata, "block_batching", {})
    cv = _is_cv_report(native_report)
    if (native_report.get("cv_mode") not in ("disabled", "independent_batch_v1", "spatial_concat_v1")
            or native_report.get("compile_status") != "COMPILED_GUARDED"
            or native_report.get("validation_policy") != (CV_VALIDATION_POLICY if cv else VALIDATION_POLICY)):
        raise BatchCompileError("CANDIDATE_VALIDATION_MISSING", kind='InvalidArtifact', stage='validate')
    if native_report.get("lane_width") != request.factor:
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind='InvalidArtifact', stage='validate')
    if cv and native_report.get("tail_policy") != "full_groups_only":
        raise BatchCompileError("CV_CONTRACT_MISMATCH", kind='InvalidArtifact', stage='validate')
    expected = getattr(candidate.metadata, "block_batching_binary_sha256", None)
    if expected != hashlib.sha256(candidate.kernel).hexdigest():
        raise BatchCompileError("CANDIDATE_BINARY_CHANGED", kind='InvalidArtifact', stage='validate')
    guard = native_report.get("guard", {})
    if (not validate_plan_binding(guard)
            or getattr(candidate.metadata, "block_batching_plan_sha256", None) != guard.get("plan_fingerprint")):
        raise BatchCompileError("CANDIDATE_PLAN_CHANGED", kind='InvalidArtifact', stage='validate')
    validate_vv_loop_contract(candidate.metadata._asdict())
    return dict(native_report)


# Vendor diagnostic classification

# An MLIR location and severity may precede the actual vendor message. Keep
# this a whole diagnostic match: arbitrary text containing 'ub overflow' is
# not sufficient evidence for retrying compilation or selecting a baseline.
_PREFIX = r'(?:loc\([^\r\n]*?\):\s*)?(?:error:\s*)?'
_RESOURCE = re.compile(
    _PREFIX + r'(ub|cbuf|ca|cb|cc) overflow,\s*requires (\d{1,20}) bits while '
    r'(\d{1,20}) bits available[!.]?', re.I)
_PIPELINE = re.compile(_PREFIX + r'Failed to run BishengHIR pipeline[.!]?', re.I)
# Documented continuation of the vendor's UB message (Ascend programming guide).
_MULTIBUFFER_HINT = re.compile(
    r'\s*\(possible reason\s+large or block number is more than what user expect '
    r'due to multi-buffer feature is enabled and some ops need extra local buffer\.\s*\)', re.I)

# Ascend 950 A5 emits these together on stderr for a rejected regbase layout.
# Match the complete transcript: a pipeline summary alone is not a capacity error.
_A5_UB_DIAGNOSTIC = re.compile(
    r'\[INFO\] Using merged native A5 regbase pipeline\n'
    r'\[WARNING\] --limit-auto-multi-buffer-only-for-local-buffer, --limit-auto-multi-buffer-of-local-buffer '
    r'and --limit-auto-multi-buffer-buffer are deprecated and will be removed in BiShengIR 1\.4\.0\. '
    r'Equivalent setting: --multibuffer-mode="\[\(gm, 2\), \(l1, 2\), \(l0c, 2\), \(ub, 2\)\]"\. '
    r'A3 default gm=4, A5 default gm=2; set a level to 1 to disable it\.\n'
    r'(?:\[INFO\] libbisheng-llc\.so not found at /[^\r\n;]+/libbisheng-llc\.so; '
    r'falling back to external `bisheng` process\.\n)?'
    r"(?:warning: warning: --enable-preload=true overrides --enablecv-pipeline-mode; forcing 'Skew'\.\n)+"
    r'loc\("(?P<file>[^"\r\n]+/kernel(?:\.ttadapter)?\.mlir)":\d+:\d+\): error: Failed to run buildFinalHIVMPipelines pipeline\n+'
    r'loc\("(?P=file)":\d+:\d+\): error: ub overflow, requires (?P<required>\d{1,20}) bits while '
    r'(?P<available>\d{1,20}) bits available! \(possible reason: tiling basic block is too large '
    r'or block number is more than what user expect due to multi-buffer feature is enabled and some ops '
    r'need extra local buffer\.\)\n\[ERROR\] Failed to run BiShengIR regbase pipeline')

_A3_UB_DIAGNOSTIC = re.compile(
    r'(?:'
    r'\[NOTE\] Ub overflow detected; automatically set enable-code-motion to false and retrying compilation\.\n'
    r'\[NOTE\] Ub overflow detected; automatically set enable-auto-multi-buffer to false and retrying compilation\.\n'
    r'\[NOTE\] Due to Ub overflow, automatically set enable-code-motion to false, '
    r'set enable-auto-multi-buffer to false; compilation still failed\.\n'
    r'|'
    r'\[NOTE\] Ub overflow detected; automatically set enable-code-motion to false and retrying compilation\.\n'
    r'\[NOTE\] Due to Ub overflow, automatically set enable-code-motion to false; compilation still failed\.\n'
    r')'
    r'loc\("(?P<file>[^"\r\n]+/kernel(?:\.ttadapter)?\.mlir)":\d+:\d+\): error: Failed to run BiShengHIR pipeline\n+'
    r'loc\("(?P=file)":\d+:\d+\): error: ub overflow, requires (?P<required>\d{1,20}) bits while '
    r'(?P<available>\d{1,20}) bits available! \(possible reason: tiling basic block is too large '
    r'or block number is more than what user expect due to multi-buffer feature is enabled and some ops '
    r'need extra local buffer\.\)\n\[ERROR\] Failed to run BiShengIR pipeline')

# The A3 compiler may prepend an informational line to stderr and emit
# cv-pipelining warnings on stdout before the retry transcript.  Those lines
# do not change the resource diagnosis; unrelated errors must still prevent a
# fallback so that real compiler failures are not hidden.
_BENIGN_DIAGNOSTIC_LINE = re.compile(
    r'^(?:\s*|\[INFO\].*|\[WARNING\].*|warning:.*|'
    r'(?:loc\([^\r\n]*?\):\s*)+warning:.*)$', re.I)


def _benign_diagnostics(data):
    text = _text(data)
    return all(_BENIGN_DIAGNOSTIC_LINE.fullmatch(line) for line in text.splitlines() if line.strip())


def _a3_benign_diagnostics(data, expected_file):
    """Accept A3 warnings and the exact source-location echo for one retry."""
    text = _text(data)
    locations = re.compile(rf'^(?:loc\("{re.escape(expected_file)}":\d+:\d+\):\s*)+$')
    for line in text.splitlines():
        if not line.strip():
            continue
        if _BENIGN_DIAGNOSTIC_LINE.fullmatch(line) or locations.fullmatch(line):
            continue
        return False
    return True


def _a3_retry_match(stderr):
    """Match the complete A3 retry transcript with harmless compiler preamble."""
    text = _text(stderr)
    match = _A3_UB_DIAGNOSTIC.search(text)
    if match is None or int(match['required']) <= int(match['available']):
        return None
    if not _benign_diagnostics(text[:match.start()]) or not _benign_diagnostics(text[match.end():]):
        return None
    return match


def _text(data):
    return data.decode(errors='replace') if isinstance(data, bytes) else (data or '')


def resource_kind(returncode, stdout, stderr):
    """Return the buffer name only when all vendor diagnostics are accounted for."""
    if not 0 < returncode < 128:
        return None
    kind = None
    for stream in (stdout, stderr):
        for line in _MULTIBUFFER_HINT.sub('', _text(stream)).splitlines():
            line = line.strip()
            if not line or _PIPELINE.fullmatch(line):
                continue
            match = _RESOURCE.fullmatch(line)
            if match is None or int(match[2]) <= int(match[3]):
                return None
            buffer = match[1].lower()
            if kind is not None and kind != buffer:
                return None
            kind = buffer
    return kind


def diagnostic_text(stdout, stderr):
    return '\n'.join(filter(None, (_text(stdout), _text(stderr))))


def classify_vendor_failure(error, report, options, *, cv_resources):
    """Return a modeled refusal only for the matching candidate and npubin stage."""
    error.stage = 'npubin'
    kind = resource_kind(error.returncode, error.stdout, error.stderr)
    if kind is None and error.returncode == 1 and not _text(error.stdout).strip():
        match = _A5_UB_DIAGNOSTIC.fullmatch(_text(error.stderr).strip())
        if match and int(match['required']) > int(match['available']):
            kind = 'ub'
    if kind is None and error.returncode == 1:
        match = _a3_retry_match(error.stderr)
        if match and int(match['required']) > int(match['available']):
            # A3 can echo the same two locations on stdout without messages;
            # normal compiler warnings are also harmless.  Any non-benign
            # stdout (for example an LLVM error) remains an internal failure.
            if _a3_benign_diagnostics(error.stdout, match['file']):
                kind = 'ub'
    if kind is not None and cv_resources and _is_cv_report(report):
        return BatchDecline("CV_TARGET_RESOURCE_REJECTED", "npubin",
                            diagnostic=diagnostic_text(error.stdout, error.stderr)[-16000:])
    if options.block_batching_layout == 'auto' and any(
            row.get('rewritten') for row in report.get('layout', {}).get('accesses', ())):
        if kind == 'ub':
            return BatchDecline("LAYOUT_TARGET_RESOURCE_REJECTED", "npubin",
                                diagnostic=diagnostic_text(error.stdout, error.stderr)[-16000:],
                                factor=options.block_batching_factor, axis=options.block_batching_axis)
    if kind is not None and report.get('cv_mode') == 'disabled':
        return BatchDecline("VV_TARGET_RESOURCE_REJECTED", "npubin",
                            diagnostic=diagnostic_text(error.stdout, error.stderr)[-16000:])


def require_candidate_binary(path, result):
    """A zero exit needs a real, nonempty output before inspecting its metadata."""
    output = Path(path)
    if output.is_file() and output.stat().st_size > 0:
        return
    diagnostic = diagnostic_text(result.stdout, result.stderr)[-16000:]
    error = BatchCompileError(f'Compiler exited successfully without a nonempty {output.name}\n{diagnostic}',
                              kind='InvalidArtifact', stage='npubin')
    error.stdout, error.stderr = result.stdout, result.stderr
    raise error


# Frozen frontend input


@lru_cache(maxsize=1)
def _frozen_source_type():
    """Delay ASTSource import until backend discovery has completed."""
    from triton._C.libtriton import ir
    from triton.backends.compiler import Language
    from triton.compiler.compiler import ASTSource

    class FrozenSource(ASTSource):

        def __init__(self, source, path, fingerprint, digest):
            # Preserve launcher callbacks and the original signature in the caller only.
            self.__dict__.update(vars(source))
            self.path = str(Path(path).resolve())
            self.block_batching_source_hash = fingerprint
            self.digest = digest

        def hash(self):
            return self.block_batching_source_hash

        def to_wire(self):
            return dict(path=self.path, digest=self.digest, fingerprint=self.hash(), name=self.name, ext=self.ext,
                        language=self.language.name)

        @classmethod
        def from_wire(cls, record, directory):
            # Parse exactly the bytes we checked; a replaced/deleted source file must not
            # change the input between fingerprint verification and MLIR parsing.
            data = Path(record['path']).read_bytes()
            if hashlib.sha256(data).hexdigest() != record['digest']:
                raise ValueError('frozen frontend input changed')
            snapshot = Path(directory) / 'input.ttir'
            snapshot.write_bytes(data)
            source = cls.__new__(cls)
            source.fn = None
            source.name, source.ext, source.language = record['name'], record['ext'], Language[record['language']]
            source.path = str(snapshot)
            source.block_batching_source_hash, source.digest = record['fingerprint'], record['digest']
            return source

        def make_ir(self, target, options, codegen_fns, module_map, context):
            module = ir.parse_mlir_module(self.path, context)
            module.context = context
            return module

    return FrozenSource


# Automatic TTIR selection


class _NotApplicable(ValueError):
    """A modeled compiler decline, not an unexpected frontend error."""


class _SelectionMiss(Exception):
    """A cached decision has neither a binary nor a usable TTIR snapshot."""


def _cacheable_candidate(row):
    """Whether this candidate reaches the same outcome on the same inputs."""
    status = row.get("status")
    if status == "TTIR_COST_ESTIMATED":
        return True
    # _NotApplicable carries a modeled decline reason, never a frontend crash.
    if status == "COMPILE_REJECTED":
        return row.get("error") in _CACHEABLE_DECLINES
    # A limit of the cost model is a property of the TTIR, and the request
    # identity already covers the backend revision that model ships with.
    if status == "TTIR_MODEL_UNSUPPORTED":
        return row.get("error") in _DETERMINISTIC_MODEL_LIMITS
    return False


def _cacheable_selection(report):
    selection = report["selection"]
    # A decision persists when every outcome behind it reproduces, not only
    # when the model priced everything. A kernel the model cannot price is a
    # stable fact about that kernel, so each process rediscovering it buys
    # nothing. Resource limits and abnormal exits still arrive as a
    # failure_kind and stay retryable.
    return (not selection.get("failure_kind")
            and all(_cacheable_candidate(row) for row in selection["candidates"].values()) and all(
                _cacheable_decline({k: v
                                    for k, v in decline.items()
                                    if k not in ("factor", "axis")})
                for decline in report["plan"].get("declines", ())))


class _SelectionCache:
    """Persist decisions separately from executable generations, using their full request identity."""

    def __init__(self, body):
        from triton.runtime.cache import get_cache_manager
        self.identity = _digest(["ttir_selection", _implementation_identity(), body])
        self.cache = get_cache_manager(self.identity)

    def load(self):
        path = self.cache.get_file("block_auto.selection")
        if path is None:
            return None
        try:
            record = json.loads(Path(path).read_bytes())
            report = record["report"]
            if (type(record.get("version")) is int
                    and record == dict(version=1, identity=self.identity, report=report, digest=_digest(report))
                    and _cacheable_selection(report)):
                return report
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass  # Missing or stale decision metadata requires fresh selection.
        return None

    def restore_ttir(self, prepared, output):
        # Called only after the executable cache misses. Content-addressed files
        # remain valid when another process atomically publishes a newer index.
        digest = prepared["digest"]
        if (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise _SelectionMiss()
        path = self.cache.get_file(f"selected-{digest}.ttir")
        try:
            data = Path(path).read_bytes() if path is not None else None
        except OSError:
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != digest:
            raise _SelectionMiss()
        output.write_bytes(data)

    def store(self, report, output):
        prepared = report["prepared"]
        if prepared is not None:
            data = output.read_bytes()
            if hashlib.sha256(data).hexdigest() != prepared["digest"]:
                raise BatchCompileError("selected TTIR bytes changed", kind="InvalidArtifact", stage="select")
            self.cache.put(data, f"selected-{prepared['digest']}.ttir", binary=True)
        # FileCacheManager.put publishes atomically; the index is always last.
        self.cache.put(json.dumps(dict(version=1, identity=self.identity, report=report, digest=_digest(report))),
                       "block_auto.selection", binary=False)


def _native(action, contract, **inputs):
    from triton._C.libtriton import ascend
    contract = dict(contract, argument_order=contract.get("argument_order", list(contract.get("arguments", {}))))
    return json.loads(
        ascend.select_block_candidates(json.dumps(dict(action=action, contract=contract, **inputs), allow_nan=False)))


def candidate_plan(contract, *, probe, axis=-1):
    requested = _native("plan", contract, axis=axis)["probes"]
    reports = []
    for item in requested:
        try:
            reports.append(dict(item, report=probe(item["axis"], item["factor"])))
        except _NotApplicable:
            continue
    return _native("plan", contract, axis=axis, reports=reports)


def _select_ttir(backend, frozen, options, env_vars, contract, scalar_arguments, output):
    """Child-only frontend work. Retain the winner's exact TTIR for """
    from triton import knobs
    from triton._C.libtriton import ascend, ir
    from .compiler import make_ttir

    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    frontends, declines = {}, {}

    def frontend(axis, factor):
        identity = (axis, factor)
        if identity in declines:
            raise _NotApplicable(declines[identity]["reason"])
        if identity not in frontends:
            values = dict(options, block_batching_factor=factor, block_batching_axis=axis)
            if factor > 1:
                values["block_batching_grid"] = tuple(contract["grid"])
            opts = backend.parse_options(values)
            variant = _variant_key(frozen, backend, opts, env_vars)
            cache = _candidate_cache(variant) if factor > 1 else None
            refusal = _cached_decline(cache,
                                      variant) if cache is not None and not knobs.compilation.always_compile else None
            if refusal is None:
                module = frozen.make_ir(backend.target, opts, backend.get_codegen_implementation(opts),
                                        backend.get_module_map(), context)
                cv = _has_dot(module)
                metadata = dict(vars(opts), hash=variant)
                result = make_ttir(module, metadata, opts)
                if isinstance(result, BatchDecline):
                    refusal = result.payload()
            if refusal is not None:
                declines[identity] = refusal
                raise _NotApplicable(refusal["reason"])
            frontends[identity] = module, metadata, cv
        return frontends[identity][1].get("block_batching", {})

    frontend(-1, 1)
    cv = frontends[-1, 1][2]
    arch, _, limit, _ = backend.parse_options(options).block_compile_context
    if limit is None:
        raise ValueError("automatic TTIR selection requires explicit AIC/AIV core counts")
    axis = options.get("block_batching_axis", -1)
    if cv:
        plan = candidate_plan(contract, axis=axis, probe=frontend)
    else:
        extents = contract["grid"] if axis == -1 else [contract["grid"][axis]]
        plan = dict(candidates=[dict(axis=axis, factor=f) for f in (2, 4) if max(extents) >= f],
                    reason="VV_F2_F4_AUTOMATIC_AXIS")
    cores = limit[1 if cv else 2]
    rows, prepared = [], {}
    for spec in [dict(axis=-1, factor=1), *plan["candidates"]]:
        requested_axis, factor = spec["axis"], spec["factor"]
        try:
            report = frontend(requested_axis, factor)
        except _NotApplicable as error:
            rows.append(dict(factor=factor, axis=requested_axis, status="COMPILE_REJECTED", error=str(error)))
            continue
        module, metadata, _ = frontends[requested_axis, factor]
        selected_axis = report.get("selected_axis", -1)
        merge_kind = spec.get("merge_kind", "unmerged" if factor == 1 else "vv")
        config = dict(contract=contract, scalar_arguments=scalar_arguments, factor=factor, axis=selected_axis, cv=cv,
                      arch=arch, cores=cores, merge_kind=merge_kind,
                      preserve_grid=report.get("vv_lowering") == "sequential_iterations_v1")
        row = json.loads(ascend.score_block_ttir(module, json.dumps(config, allow_nan=False)))
        row.update(cv=cv, merge_kind=merge_kind, requested_axis=requested_axis)
        rows.append(row)
        prepared["unmerged" if factor == 1 else f"a{selected_axis}_f{factor}"] = module, metadata
    selection = _native("rank_ttir", contract, candidates=rows)
    chosen = selection["selected_key"]
    snapshot = _pack_ttir(*prepared[chosen], output) if chosen != "unmerged" else None
    plan["declines"] = [dict(axis=a, factor=f, **decline) for (a, f), decline in declines.items()]
    return dict(selection=selection, plan=plan, prepared=snapshot)


def compile_auto_bundle(backend, src, options, compile_variant, *, env_vars):
    """Score all variants at TTIR; keep a complete, capture-ready F1 fallback."""
    from triton import knobs

    common = {k: v for k, v in options.items() if k not in ("block_auto_contract", "block_batching_grid")}
    # F1 is the ordinary artifact. The parent-resolved device snapshot only
    # spares the candidate worker a device query the parent repeats here, so
    # keeping it would split F1 away from the entry a plain launch or a warmup
    # writes, and no automatic launch would ever hit the compilation cache.
    baseline_options = dict(common, block_batching_factor=1, block_batching_axis=-1, block_compile_context=None)
    if not options.get("block_auto_contract"):
        return compile_variant(baseline_options)
    contract = json.loads(options["block_auto_contract"])
    normalized = backend.parse_options(options)
    refusal = _freeze_refusal(normalized) or _candidate_refusal(backend, src, normalized)
    if refusal:
        return compile_variant(baseline_options)
    positions = _runtime_positions(src)
    if isinstance(positions, BatchDecline):
        return compile_variant(baseline_options)
    arguments = contract["arguments"]
    has_integer = any(type(arg.get("value")) is int for arg in arguments.values())
    frozen = _freeze_source(backend, src, baseline_options, normalized.block_batching_backend_revision,
                            scalar_positions=positions if has_integer else ())
    if isinstance(frozen, BatchDecline):
        return compile_variant(baseline_options)
    _generalize_data_arguments(arguments, vars(frozen).get("block_auto_data_arguments", ()))
    scalar_arguments = [arguments.get(src.fn.arg_names[index], {}).get("value") for index in positions]
    # The hook supplies the same immutable environment to F1 and each child.
    env_vars = dict(env_vars)
    selection_options = dict(common, block_batching_factor=1)
    variant = _variant_key(frozen, backend, backend.parse_options(selection_options), env_vars)
    body = _worker_request(backend, frozen, selection_options, env_vars, variant)
    body.update(contract=contract, scalar_arguments=scalar_arguments)
    saved = None if knobs.compilation.always_compile else _SelectionCache(body)
    with tempfile.TemporaryDirectory(prefix="triton-selected-ttir-") as directory:
        output = Path(directory) / "selected.ttir"
        report = saved.load() if saved is not None else None
        if report is not None:
            try:
                return _compile_selected(backend, frozen, common, baseline_options, compile_variant, env_vars,
                                         positions, contract, report, output, saved=saved)
            except _SelectionMiss:
                pass  # An evicted snapshot must not prevent normal compilation.
        body["output"] = str(output)
        try:
            report = _attempt("select", body, timeout=30).payload["report"]
        except BatchCompileError as error:
            if error.kind != "Timeout":
                raise
            report = dict(
                selection=dict(factor=1, selected_axis=-1, selected_key="unmerged", reason="TTIR_SELECTION_TIMEOUT",
                               failure_kind=error.kind, candidates={}, model_complete=False, device_timing_used=False),
                plan=dict(candidates=[]), prepared=None)
        # _compile_selected annotates the report when a candidate is rejected.
        record = json.loads(json.dumps(report)) if saved is not None and _cacheable_selection(report) else None
        result = _compile_selected(backend, frozen, common, baseline_options, compile_variant, env_vars, positions,
                                   contract, report, output)
        if record is not None and not result.block_auto_selection["compile_rejections"]:
            saved.store(record, output)
        return result


def _compile_selected(backend, frozen, common, baseline_options, compile_variant, env_vars, positions, contract, report,
                      output, *, saved=None):
    selection, plan, prepared = report["selection"], report["plan"], report["prepared"]
    for decline in plan.get("declines", ()):
        values = dict(common, block_batching_factor=decline["factor"], block_batching_axis=decline["axis"],
                      block_batching_grid=tuple(contract["grid"]))
        identity = _variant_key(frozen, backend, backend.parse_options(values), env_vars)
        _remember_decline(_candidate_cache(identity), identity,
                          {k: v
                           for k, v in decline.items()
                           if k not in ("axis", "factor")})
    factor, axis = selection["factor"], selection["selected_axis"]
    if type(factor) is not int or factor not in (1, 2, 4) or (factor > 1 and axis not in (0, 1, 2)):
        raise BatchCompileError("invalid TTIR selection", kind="ProtocolError", stage="select")
    # The frozen source exists to give the candidate a byte-identical reference,
    # and it carries a cache identity of its own. Without a candidate to compare
    # against, F1 is the ordinary artifact, so compiling it from the original
    # source keeps the entry an ordinary launch or a warmup already wrote.
    baseline = compile_variant(baseline_options, frozen if factor > 1 else None)
    if factor > 1 and baseline.hash != _variant_key(frozen, backend, backend.parse_options(baseline_options), env_vars):
        raise BatchCompileError("baseline cache identity changed", kind="InvalidArtifact", stage="bind")
    result, declines = None, []
    if factor > 1:
        key = f"a{axis}_f{factor}"
        row = selection["candidates"][key]
        requested_axis = row["requested_axis"]
        if (not isinstance(prepared, dict) or prepared.get("report", {}).get("selected_axis") != axis
                or selection["selected_key"] != key or row["factor"] != factor or row["axis"] != axis
                or not any(p["axis"] == requested_axis and p["factor"] == factor for p in plan["candidates"])):
            raise BatchCompileError("selection differs from candidate plan", kind="ProtocolError", stage="select")
        values = dict(common, block_batching_factor=factor, block_batching_axis=requested_axis,
                      block_batching_grid=tuple(contract["grid"]))
        request = BatchRequest(factor, requested_axis)
        compiler = CandidateCompiler(backend, frozen, env_vars, prepared=dict(prepared, path=str(output)))
        candidate = None
        if saved is not None:
            candidate = compiler.compile(baseline, values, request, positions, allow_layout_retry=False,
                                         cached_only=True)
            if candidate is None:
                saved.restore_ttir(prepared, output)
        if candidate is None:
            candidate = compiler.compile(baseline, values, request, positions, allow_layout_retry=False)
        if candidate.candidate is None:
            rejection = dict(key=key, reason=candidate.block_batching["reason"])
            for name in ("stage", "failure_kind", "backend_diagnostic"):
                if name in candidate.block_batching:
                    rejection[name] = candidate.block_batching[name]
            declines.append(rejection)
            selection["reason"] = "BASELINE_AFTER_CANDIDATE_REJECTION"
            factor = 1
        else:
            result = candidate
    if result is None:
        selection.update(selected_axis=-1, selected_key="unmerged")
        report = dict(compile_status="DISABLED", owner="none", requested_factor=1, applied_factor=1,
                      reason=selection["reason"])
        result = BatchKernel(baseline, None, BatchRequest(), report, [])
    selection.pop("factor")
    result.block_auto_selection = dict(selection, selected_factor=factor, candidate_plan=plan,
                                       compile_rejections=declines)
    if any(row.get("cv") for row in selection["candidates"].values()):
        result.block_auto_cache_grid = tuple(contract["grid"])
    if "block_auto_data_arguments" in vars(frozen):
        result.block_auto_data_arguments = frozen.block_auto_data_arguments
    return result
