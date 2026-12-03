# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Cached automatic baselines keep ordinary JIT semantics without auto preparation."""
from collections import namedtuple
from unittest.mock import Mock

import pytest

from test_block_batching_small_grid import host, jit_source, assign_npu  # noqa: F401 - shared CPU-only fixtures


@pytest.fixture
def cached(host):  # noqa: F811 - shared pytest fixture
    compile_plain = host.fn._do_compile
    metadata = namedtuple("Metadata", "mix_mode")
    host.state.failure = None
    host.state.cv = True

    def compile_kernel(key, signature, device, constexprs, options, attrs, warmup):
        kernel = compile_plain(key, signature, device, constexprs, options, attrs, warmup)
        if kernel is None or hasattr(kernel, "result") or options.get("block_batching_factor") != "auto":
            return kernel
        baseline = kernel.baseline
        baseline.hash = "ordinary-baseline"
        baseline.metadata = metadata(host.state.mode)
        baseline._init_handles = lambda: None
        report = dict(compile_status="DISABLED", reason="LOWEST_TTIR_SCORE", requested_factor=1, applied_factor=1)
        result = host.batching.BatchKernel(baseline, None, host.batching.BatchRequest(), report, [],
                                           publish_manifest=False)
        result.block_auto_selection = dict(selected_factor=1, failure_kind=host.state.failure, compile_rejections=[])
        if host.state.cv:
            result.block_auto_cache_grid = tuple(options["block_batching_grid"])
        host.fn.device_caches[device][0][key] = result
        return result

    host.fn._do_compile = compile_kernel
    return host


@pytest.mark.parametrize("explicit_auto", [False, True])
@pytest.mark.parametrize("grid", [(256, ), [256], (2, 128), (2, 8, 16)])
def test_cached_f1_skips_contract_json_options_and_dispatch(cached, monkeypatch, explicit_auto, grid):
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    first = cached.run(grid, **options)
    expected = first.last_launch.copy()
    cached.events.clear()
    forbidden = Mock(side_effect=AssertionError("cached F1 entered automatic preparation"))
    for name in ("_prepare_launch", "_argument", "initialize_auto_kernel"):
        monkeypatch.setattr(cached.batching, name, forbidden)
    monkeypatch.setattr(cached.batching.json, "dumps", forbidden)
    monkeypatch.setattr(cached.batching.BatchKernel, "_dispatch", forbidden)
    cached.backend.prepare_block_compile_options = forbidden
    for _ in range(3):
        assert cached.run(grid, **options) is first
        assert first.last_launch == expected
    assert cached.events.count("bind") == 3
    assert len([e for e in cached.events if isinstance(e, tuple) and e[0] == "launch"]) == 3
    assert forbidden.call_count == 0


def test_cached_f1_reuses_binding_with_new_arguments_and_stream(cached, monkeypatch):
    first = cached.run((256, ))
    received = []
    first.baseline.run = lambda *args: received.append(args)
    other_tensor = object()
    tail = lambda *a, **k: cached.namespace["_run_jit_tail"](cached.fn, *a, **k)
    result = cached.batching.get_launch_handler().run(cached.fn, (other_tensor, 8192), {}, (256, ), False, 0, 99,
                                                      cached.backend, tail)
    assert result is first
    assert received[-1][3] == 99
    assert received[-1][9:] == (other_tensor, 8192)


def test_cached_f1_resolves_callable_grid_once_per_launch(cached):
    grid = Mock(return_value=(256, ))
    first = cached.run(grid)
    cached.events.clear()
    assert cached.run(grid) is first
    assert grid.call_count == 2
    assert cached.events.count("bind") == 1


def test_changed_cv_grid_reselects_and_keeps_the_actual_launch_grid(cached):
    first = cached.run((256, ))
    second = cached.run((512, ))
    assert second is not first
    assert second.last_launch["original_grid"] == (512, 1, 1)
    assert cached.run((512, )) is second
    assert cached.run((256, )) is first


@pytest.mark.parametrize("name", ["NPU_DEVICE_LIMIT", "TA_BLOCK_BATCHING_CORE_FLOOR", "ASCEND_HOME_PATH"])
def test_configuration_change_invalidates_f1_decision(cached, monkeypatch, name):
    first = cached.run((256, ))
    monkeypatch.setenv(name, "0")
    second = cached.run((256, ))
    assert second is not first
    assert cached.run((256, )) is second


@pytest.mark.parametrize("field", ["npu_compiler_path", "cache", "always_compile"])
def test_knob_change_invalidates_f1_decision(cached, field):
    first = cached.run((256, ))
    if field == "cache":
        cached.knobs.cache.dir = "other-cache"
    elif field == "always_compile":
        cached.knobs.compilation.always_compile = True
    else:
        cached.knobs.ascend.npu_compiler_path = "other-compiler"
    assert cached.run((256, )) is not first


@pytest.mark.parametrize("index", [0, 1])
def test_clearing_either_jit_cache_invalidates_fast_entry(cached, index):
    first = cached.run((256, ))
    cached.fn.device_caches[0][index].clear()
    cached.events.clear()
    result = cached.run((256, ))
    if index == 0:
        assert result is not first
    else:
        assert result is first
    assert cached.events.count("bind") == 1


def test_failed_candidate_shortcut_expires_with_the_executable(cached):
    cached.state.failure = "Timeout"
    first = cached.run((256, ))
    assert cached.run((256, )) is first
    cached.fn.device_caches[0][0].clear()
    assert cached.run((256, )) is not first


def test_f1_capture_uses_the_ordinary_baseline(cached, monkeypatch):
    first = cached.run((256, ))
    launch = first.last_launch.copy()
    monkeypatch.setattr(cached.batching, "_capture_state", lambda: True)
    assert cached.run((256, )) is first.baseline
    assert first.last_launch == launch


def test_available_candidate_is_never_replaced_by_cached_f1(cached):
    first = cached.run((256, ))
    entry = next(iter(cached.fn.device_caches[0][1]["block_auto_f1"].values()))
    first.candidate = object()
    assert not entry.matches(cached.fn.device_caches[0][0], (256, ))


def test_warmup_never_launches_cached_f1(cached):
    first = cached.run((256, ))
    cached.events.clear()
    assert cached.run((256, ), warmup=True) is first
    assert cached.events == ["bind"]


def test_fast_f1_keeps_global_change_validation(cached):
    cached.run((256, ))
    cached.fn.used_global_vals = {("tile", 0): (4, {"tile": 8})}
    with pytest.raises(RuntimeError, match="Global variable tile has changed"):
        cached.run((256, ))


def test_cached_f1_preserves_metadata_and_live_hooks(cached):
    first = cached.run((256, ))
    metadata = Mock(return_value='launch metadata')
    received = []
    first.baseline.launch_metadata = metadata
    first.baseline.run = lambda *args: received.append(args)
    enter, leave = Mock(), Mock()
    cached.knobs.runtime.launch_enter_hook = enter
    cached.knobs.runtime.launch_exit_hook = leave
    assert cached.run((256, )) is first
    assert metadata.call_args.args[:2] == ((256, 1, 1), 42)
    assert received[-1][6:9] == ('launch metadata', enter, leave)


def test_changed_compiler_option_cannot_use_cached_f1(cached):
    first = cached.run((256, ))
    second = cached.run((256, ), enable_hivm_batch_matmul=False)
    assert second is not first
    assert cached.run((256, ), enable_hivm_batch_matmul=False) is second


def test_autotune_and_explicit_factors_do_not_use_f1_decision(cached):
    first = cached.run((256, ))
    token = cached.scope.set(cached.fn.fn)
    try:
        assert cached.run((256, )) is first.baseline
    finally:
        cached.scope.reset(token)
    explicit = cached.run((256, ), block_batching_factor=2)
    assert explicit is not first and explicit is not first.baseline
