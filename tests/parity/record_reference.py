"""Record the parity reference using the reference import paths:

    python tests/parity/record_reference.py OUT_DIR [GROUP ...]

Run with the reference commits listed in ``reference/manifest.json``. Each group
of :mod:`calls` runs in a fresh interpreter in the environment :data:`parity.ENV` fixes."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import parity  # noqa: E402

if __name__ == "__main__":
    parity.record(sys.argv[1], "before", sys.argv[2:] or None)
