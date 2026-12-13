"""The functions `main.py run|grid --function <name>` calls, one module each. A pipeline reads its
config, does its work through the library, and writes a self-describing run directory (its
params.yaml, log.log, raw measurements, and summary.yaml written last as the mark of a finished
run). It holds no measurement logic of its own: that lives in the library, with tests."""
