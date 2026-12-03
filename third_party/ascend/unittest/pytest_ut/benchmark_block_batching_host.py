# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compare warm auto/F1 CPU costs; synchronize outside each measured batch.

Run with an isolated TRITON_CACHE_DIR and ASCEND_RT_VISIBLE_DEVICES set:
    python benchmark_block_batching_host.py --output host.json
The no_submission measurement replaces only the warmed low-level launcher,
retaining actual JIT specialization, caches and backend dispatch. Neither
measurement represents NPU kernel duration. No fixed timing assertion is used.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def rows_kernel(X, W, Y, D, SX, SY, SCALE, B: tl.constexpr, MODE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * SX + col, col < D, 0)
    if MODE == 'broadcast':
        w = tl.load(W + col, col < D, 0)
        value = x + w * SCALE
    elif MODE == 'rmsnorm':
        value = x * tl.rsqrt(tl.sum(x * x, 0) / D + 1.e-6)
    else:
        value = tl.cumsum(x, 0)
    tl.store(Y + row * SY + col, value, col < D)


@contextmanager
def without_submission(handles):
    saved = {}
    for handle in handles:
        kernel = getattr(handle, 'baseline', handle)
        saved.setdefault(kernel, kernel._run)
        kernel._run = lambda *args: None
    try:
        yield
    finally:
        for kernel, run in saved.items():
            kernel._run = run


def paired_measure(launches, repeats, rounds):
    samples = {name: [] for name in launches}
    for round_index in range(rounds):
        order = list(launches)
        if round_index % 2:
            order.reverse()
        for name in order:
            launch = launches[name]
            torch.npu.synchronize()
            wall_start, cpu_start = time.perf_counter_ns(), time.thread_time_ns()
            for _ in range(repeats):
                launch()
            cpu_end, wall_end = time.thread_time_ns(), time.perf_counter_ns()
            torch.npu.synchronize()
            samples[name].append(
                dict(wall_us=(wall_end - wall_start) / repeats / 1000, cpu_us=(cpu_end - cpu_start) / repeats / 1000))
    medians = {
        name: {metric: statistics.median(s[metric]
                                         for s in values)
               for metric in ('wall_us', 'cpu_us')}
        for name, values in samples.items()
    }
    extra = {
        name: {metric: medians[name][metric] - medians['f1'][metric]
               for metric in ('wall_us', 'cpu_us')}
        for name in medians
        if name != 'f1'
    }
    return dict(median=medians, extra_over_f1=extra, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rounds', type=int, default=15)
    parser.add_argument('--repeats', type=int, default=64)
    args = parser.parse_args()
    torch.manual_seed(42)
    target = triton.runtime.driver.active.get_current_target()
    native = Path(triton.__file__).parent / '_C/libtriton.so'
    record = dict(python=sys.executable, torch=torch.__file__, torch_npu=torch_npu.__file__, triton=triton.__file__,
                  native_sha256=hashlib.sha256(native.read_bytes()).hexdigest(), target=str(target), cases=[])
    print(json.dumps(record), flush=True)
    for mode, width in (('broadcast', 512), ('rmsnorm', 8192), ('scan', 128)):
        rows = 256
        x = torch.randn(rows, width, device='npu')
        w = torch.randn(width, device='npu')
        y = torch.empty_like(x)
        for callback in (False, True):
            grid = (lambda meta: (rows, )) if callback else (rows, )

            def launch(factor):
                options = {} if factor is None else dict(block_batching_factor=factor)
                return rows_kernel[grid](x, w, y, width, width, width, 2., B=width, MODE=mode, **options)

            launches = {
                name: (lambda factor=factor: launch(factor))
                for name, factor in (('f1', 1), ('auto', None), ('explicit_auto', 'auto'))
            }
            handles = {name: fn() for name, fn in launches.items()}
            torch.npu.synchronize()
            reference = (x + w * 2. if mode == 'broadcast' else x *
                         torch.rsqrt((x * x).mean(1, keepdim=True) + 1.e-6) if mode == 'rmsnorm' else x.cumsum(1))
            torch.testing.assert_close(y, reference, rtol=1.e-4, atol=1.e-4)
            for _ in range(30):
                for fn in launches.values():
                    fn()
            automatic = handles['auto']
            selection = getattr(automatic, 'block_auto_selection', {})
            case = dict(mode=mode, width=width, callable_grid=callback,
                        selected_factor=selection.get('selected_factor', 1), selection_reason=selection.get('reason'),
                        last_launch=getattr(automatic, 'last_launch',
                                            None), baseline_hash=getattr(automatic, 'baseline', automatic).hash,
                        explicit_f1_hash=handles['f1'].hash)
            case['submission'] = paired_measure(launches, args.repeats, args.rounds)
            if case['selected_factor'] == 1:
                with without_submission(handles.values()):
                    case['no_submission'] = paired_measure(launches, args.repeats * 4, args.rounds)
            record['cases'].append(case)
            print(json.dumps({k: v for k, v in case.items() if k not in ('submission', 'no_submission')}), flush=True)
            for name in ('submission', 'no_submission'):
                if name in case:
                    print(name, json.dumps(case[name]['median']), 'extra', json.dumps(case[name]['extra_over_f1']),
                          flush=True)
    if args.output:
        args.output.write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
