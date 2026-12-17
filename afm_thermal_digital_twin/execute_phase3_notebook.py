#!/usr/bin/env python3
"""Execute the Phase 3A notebook with outputs embedded.

The notebook consumes the executed pilot artifacts and only displays tables,
verification snippets, and figures.  A lightweight cell executor is used here
because some Windows sandbox configurations deny Jupyter's attempt to set ACLs
on its temporary kernel connection file.  The code cells are still executed,
and standard notebook ``stream``/``display_data`` outputs are written back.
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import sys
import traceback
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_output

try:
    import IPython.display as ipd
except ImportError as exc:  # pragma: no cover
    raise SystemExit("IPython is required to execute the Phase 3 notebook") from exc


def main() -> int:
    root = Path(__file__).resolve().parent
    os.chdir(root)
    path = root / "notebooks" / "04_phase3a_forecasting.ipynb"
    nb = nbf.read(path, as_version=4)
    namespace = {"__name__": "__main__"}
    records = []

    def recorder(*objects, **kwargs):
        for obj in objects:
            if isinstance(obj, ipd.Image):
                records.append(
                    new_output(
                        "display_data",
                        data={
                            "image/png": base64.b64encode(obj.data).decode("ascii"),
                            "text/plain": "<IPython.core.display.Image object>",
                        },
                        metadata={},
                    )
                )
            else:
                records.append(
                    new_output(
                        "display_data",
                        data={"text/plain": str(obj)},
                        metadata={},
                    )
                )

    ipd.display = recorder
    execution_count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        execution_count += 1
        cell.execution_count = execution_count
        records.clear()
        stdout = io.StringIO()
        outputs = []
        try:
            with contextlib.redirect_stdout(stdout):
                exec(
                    compile(cell.source, f"<phase3 notebook cell {execution_count}>", "exec"),
                    namespace,
                )
            text = stdout.getvalue()
            if text:
                outputs.append(new_output("stream", name="stdout", text=text))
            outputs.extend(records)
        except Exception:
            outputs.append(
                new_output(
                    "error",
                    ename=type(sys.exc_info()[1]).__name__,
                    evalue=str(sys.exc_info()[1]),
                    traceback=traceback.format_exc().splitlines(),
                )
            )
            cell.outputs = outputs
            nbf.write(nb, path)
            print(f"Notebook failed in code cell {execution_count}")
            raise
        cell.outputs = outputs
    nbf.write(nb, path)
    print(f"Executed {execution_count} code cells: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
