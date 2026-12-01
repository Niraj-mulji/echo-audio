"""
Run Pre-trained_1.ipynb locally using nbclient.
Fixes the Windows ProactorEventLoop/ZMQ incompatibility.
"""
import sys
import asyncio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Fix for Windows: ZMQ requires SelectorEventLoop, not ProactorEventLoop
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os
import time
import nbformat
from nbclient import NotebookClient
from pathlib import Path

NB_PATH = Path("Pre-trained_1.ipynb")
TIMEOUT = 7200  # 2 hours max

print(f"Loading {NB_PATH} ...")
nb = nbformat.read(NB_PATH, as_version=4)
code_cells = sum(1 for c in nb.cells if c.cell_type == "code")
print(f"  {len(nb.cells)} cells total, {code_cells} code cells")
print(f"  Working dir: {os.getcwd()}\n")

client = NotebookClient(
    nb,
    timeout=TIMEOUT,
    kernel_name="python3",
    resources={"metadata": {"path": str(Path.cwd())}},
)

start = time.time()
print("Starting kernel and executing notebook ...")
print("(progress is visible in the notebook itself as cells complete)\n")

try:
    client.execute()
    elapsed = time.time() - start
    print(f"\nAll cells executed in {elapsed/60:.1f} min")
except Exception as e:
    elapsed = time.time() - start
    print(f"\nExecution stopped after {elapsed/60:.1f} min: {e}")

# Save regardless of errors — partial outputs are useful
nbformat.write(nb, NB_PATH)
print(f"Notebook saved: {NB_PATH}")

# Quick output summary
PREVIEW_WIDTH = 80
print("\n=== Cell output summary ===")
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    has_error = has_image = False
    stream_preview = ""
    for o in cell.outputs:
        if o.output_type == "error":
            has_error = True
        elif o.output_type in ("display_data", "execute_result") and "image/png" in o.get("data", {}):
            has_image = True
        elif o.output_type == "stream" and not stream_preview:
            lines = o.text.strip().splitlines()
            stream_preview = lines[-1][:PREVIEW_WIDTH] if lines else ""
    status = "ERROR" if has_error else ("IMG" if has_image else "OK")
    print(f"  Cell {i+1:2d} [{status:5s}]  {len(cell.outputs)} output(s)  {stream_preview}")
