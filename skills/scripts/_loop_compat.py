"""Forward existing script paths and imports to the canonical package."""
import importlib
from pathlib import Path
import runpy
import sys


def delegate(name, filename):
    path = Path(filename).resolve()
    sys.path.insert(0, str(path.parents[2]))
    module = "utils.Loop_Optimization." + path.stem
    if name == "__main__":
        runpy.run_module(module, run_name="__main__")
    else:
        sys.modules[name] = importlib.import_module(module)
