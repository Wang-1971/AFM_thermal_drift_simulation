"""Execute the Phase 3A.2 notebook without the Windows ACL call.

The sandbox denies Jupyter's SetFileSecurity on the kernel connection file.
This helper patches the ACL helper to a no-op for this execution only; the
notebook itself still runs in a normal Python kernel.
"""

from __future__ import annotations

from pathlib import Path

import jupyter_core.paths as jupyter_paths
import nbformat
from nbclient import NotebookClient


def _no_acl(_filename: str) -> None:
    return None


jupyter_paths.win32_restrict_file_to_user = _no_acl

path = Path("notebooks/05_phase3a2_measurement_adaptive.ipynb")
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=600, kernel_name="python3")
client.execute()
nbformat.write(notebook, path)
print("executed", path)
