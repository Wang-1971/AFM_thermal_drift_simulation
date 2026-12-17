"""Execute the Phase 2 notebooks against the current interpreter environment.

The Jupyter kernel specification uses the command ``python``.  To ensure that
the kernel sees the same dependencies as this process (for example a project
virtual environment that is not on the global PATH), the directory containing
the current interpreter is prepended to PATH before launching the kernel.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def main() -> int:
    interpreter_dir = str(Path(sys.executable).resolve().parent)
    os.environ["PATH"] = interpreter_dir + os.pathsep + os.environ.get("PATH", "")
    for relative in (
        "notebooks/02_parameter_identification.ipynb",
        "notebooks/03_observability_and_uncertainty.ipynb",
    ):
        path = ROOT / relative
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
        )
        client.execute()
        nbformat.write(notebook, path)
        print("executed", relative)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
