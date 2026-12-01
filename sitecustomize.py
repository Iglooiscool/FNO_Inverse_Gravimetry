"""Keep Python bytecode for this project in one root-level cache directory."""

import sys
from pathlib import Path


sys.pycache_prefix = str(Path(__file__).resolve().parent / "__pycache__")
