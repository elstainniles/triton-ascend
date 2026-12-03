# Block batching host flow

`block_batching.py` owns launch preparation, runtime guards, isolated workers,
candidate validation and automatic selection. `compiler.py` connects those
operations to the backend compilation stages. Frontend imports remain lazy to
avoid importing `ASTSource` while Triton is discovering backends.

## Cached automatic F1

The first automatic launch prepares the input contract and selects a candidate.
After a successful launch resolves that JIT entry to a complete F1 executable,
the device's existing key cache records a shortcut to that executable.

On a hit, the handler binds arguments once using the ordinary JIT binder,
resolves a callable grid once, and checks the ordinary specialization/options,
actual grid, configuration and ownership of the executable cache entry. It then
calls the existing JIT continuation with the current arguments and stream.
It does not rebuild tensor descriptors, serialize JSON, prepare compile options,
initialize a bundle or enter candidate dispatch.

The ordinary JIT continuation still checks changed globals and forwards launch
hooks. F1 launch reports are materialized when `last_launch` is read. Graph
capture uses the already initialized ordinary baseline. Autotuning, explicit
numeric factors, dynamic reuse and compile-only retain their own paths.

The shortcut expires when its executable disappears, its grid changes, or a
tracked configuration changes. Tracked configuration includes device limits,
core-floor override, CANN/compiler selection, cache directory, compilation mode
and process identity. Kernel arguments always come from the current call;
ordinary specialization continues to decide when another executable is needed.
Different layouts within the same specialization can safely execute F1 without
rebuilding a merge contract.

A candidate that still exists but temporarily fails a runtime guard is **not**
eligible. It retains its guard checks so that later launches can merge again.
A failed compilation with no candidate can reuse F1 only for the lifetime of
that existing JIT entry; this does not persist the failure or suppress retries
after invalidation.

## Cache identity

There is no manually synchronized Python/native implementation counter or worker
protocol counter. The module's content digest identifies private worker requests,
artifact manifests, decline records and bound plans. The existing backend/native
fingerprint and artifact checksums remain part of compilation validation. Format
versions that distinguish actual guard/proof schemas remain: those determine how
to interpret native data and are not implementation release numbers.

## Validation

`test_block_batching_cached_f1.py` exercises the real patched JIT continuation
with fake executables, including invalidation, changed arguments, hooks, capture,
warmup and zero automatic-contract work on a hit. `test_block_batching_e2e.py`
adds real NPU checks with changing pointers, views and scalar inputs.

`benchmark_block_batching_host.py` compares warmed F1, omitted auto and explicit
auto with alternating measurement order. Synchronization occurs outside each
timed batch. It also reports a measurement with only the low-level submission
function replaced, retaining real JIT caches and specialization. This separates
Python overhead from device queue/driver effects; neither number is NPU kernel
duration. The benchmark reports measurements rather than asserting a universal
microsecond threshold.
