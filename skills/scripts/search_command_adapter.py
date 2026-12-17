"""Backwards-compatible adapter for loading by file path."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.Loop_Optimization.search_command_adapter import execute
