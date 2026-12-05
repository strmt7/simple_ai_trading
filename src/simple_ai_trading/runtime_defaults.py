"""Shared runtime defaults for operators and command registration."""

from pathlib import Path

DEFAULT_POLYMARKET_LIVE_ACTIVATION = Path("data/polymarket/live-activation.json")
IMPACT_CAPTURE_DEFAULT_DATABASE_SIZE_CAP_BYTES = 8 * 1024 * 1024 * 1024
IMPACT_CAPTURE_DEFAULT_PAYLOAD_CAP_BYTES = 2_147_483_648
ROUND73_MODEL_SLICE_DEFAULT_MEMORY_BUDGET_BYTES = 3 * 1024**3
MICROSTRUCTURE_STREAM_WARMUP_SECONDS = 3_600

# Bound forced provider benchmark grids and their per-trial status records.
MAX_SIGNAL_BENCHMARK_TRIALS = 256
