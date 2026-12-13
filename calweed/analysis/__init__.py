"""Reading finished runs back for analysis. The paper's report scripts use only this package and
`calweed.metrics`; they never parse run files themselves."""
from calweed.analysis.benchmark_run import BenchmarkRun

__all__ = ["BenchmarkRun"]
