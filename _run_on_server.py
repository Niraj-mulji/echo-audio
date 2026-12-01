"""
Execute Pre-trained_1.ipynb on a running Jupyter server via REST + WebSocket API.
Captures all cell outputs and saves the executed notebook back to disk.
"""

import os
import sys
import json
import time
import uuid
import requests
import websocket
import nbformat
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Server config ─────────────────────────────────────────────────────────────
BASE_URL  = "http://localhost:8888"
TOKEN     = os.environ["JUPYTER_TOKEN"]  # set JUPYTER_TOKEN in your environment
NB_PATH   = Path("Pre-trained_1.ipynb")
HEADERS   = {"Authorization": f"token {TOKEN}"}
WS_BASE   = BASE_URL.replace("http", "ws")

# ── Load notebook ─────────────────────────────────────────────────────────────
print(f"Loading {NB_PATH} …")
nb = nbformat.read(NB_PATH, as_version=4)
code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
print(f"  {len(nb.cells)} cells total, {len(code_cells)} code cells")

# ── Test server connection ────────────────────────────────────────────────────
try:
    r = requests.get(f"{BASE_URL}/api", headers=HEADERS, timeout=5)
    r.raise_for_status()
    print(f"  Server OK: {BASE_URL}")
except Exception as e:
    raise SystemExit(f"Cannot reach Jupyter server: {e}")

# ── Upload notebook to server (so it appears in the file browser) ─────────────
print("\nUploading notebook to server …")
nb_content = NB_PATH.read_text(encoding="utf-8")
payload = {
    "type": "notebook",
    "format": "json",
    "content": json.loads(nb_content),
}
r = requests.put(
    f"{BASE_URL}/api/contents/{NB_PATH.name}",
    headers={**HEADERS, "Content-Type": "application/json"},
    data=json.dumps(payload),
)
r.raise_for_status()
print(f"  Uploaded: {NB_PATH.name}")

# ── Create a kernel ───────────────────────────────────────────────────────────
print("\nStarting kernel …")
r = requests.post(f"{BASE_URL}/api/kernels", headers=HEADERS,
                  json={"name": "python3"})
r.raise_for_status()
kernel = r.json()
kernel_id = kernel["id"]
print(f"  Kernel ID: {kernel_id}  ({kernel['name']})")

# ── WebSocket execution helper ────────────────────────────────────────────────
ws_url = f"{WS_BASE}/api/kernels/{kernel_id}/channels?token={TOKEN}"

def execute_cell(ws, source: str, cell_idx: int, timeout: int = 1800):
    """Send an execute_request and collect reply messages until idle."""
    msg_id = str(uuid.uuid4())
    msg = {
        "header": {
            "msg_id":   msg_id,
            "username": "claude",
            "session":  str(uuid.uuid4()),
            "msg_type": "execute_request",
            "version":  "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code":             source,
            "silent":           False,
            "store_history":    True,
            "user_expressions": {},
            "allow_stdin":      False,
            "stop_on_error":    True,
        },
        "channel": "shell",
    }
    ws.send(json.dumps(msg))

    outputs  = []
    exec_count = None
    deadline = time.time() + timeout
    idle     = False

    while not idle:
        if time.time() > deadline:
            print(f"    ⚠ Cell {cell_idx} timed out after {timeout}s")
            break
        try:
            raw = ws.recv()
        except Exception:
            break
        reply = json.loads(raw)
        mt    = reply.get("msg_type", "")
        cnt   = reply.get("content", {})

        if mt == "execute_input":
            exec_count = cnt.get("execution_count")

        elif mt == "stream":
            outputs.append(nbformat.v4.new_output(
                output_type="stream",
                name=cnt.get("name", "stdout"),
                text=cnt.get("text", ""),
            ))

        elif mt in ("display_data", "execute_result"):
            out = nbformat.v4.new_output(
                output_type=mt,
                data=cnt.get("data", {}),
                metadata=cnt.get("metadata", {}),
            )
            if mt == "execute_result":
                out["execution_count"] = cnt.get("execution_count")
            outputs.append(out)

        elif mt == "error":
            outputs.append(nbformat.v4.new_output(
                output_type="error",
                ename=cnt.get("ename", ""),
                evalue=cnt.get("evalue", ""),
                traceback=cnt.get("traceback", []),
            ))
            print(f"    ✗ Error in cell {cell_idx}: {cnt.get('ename')}: {cnt.get('evalue')}")

        elif mt == "status" and cnt.get("execution_state") == "idle":
            # Only stop once we've seen our own execute_reply first
            if exec_count is not None or any(
                o.output_type == "error" for o in outputs
            ):
                idle = True

        elif mt == "execute_reply":
            # Fallback: treat reply as end-of-cell marker
            idle = True

    return outputs, exec_count

# ── Open WebSocket and execute all code cells ─────────────────────────────────
print(f"\nConnecting to kernel WebSocket …")
ws = websocket.create_connection(ws_url, timeout=30)
print("  Connected.\n")

start_total = time.time()
for cell_idx, (nb_idx, cell) in enumerate(code_cells, start=1):
    preview = cell.source[:60].replace("\n", " ")
    print(f"[{cell_idx:2d}/{len(code_cells)}] Executing: {preview!r} …")
    t0 = time.time()

    outputs, exec_count = execute_cell(ws, cell.source, cell_idx)

    elapsed = time.time() - t0
    nb.cells[nb_idx].outputs        = outputs
    nb.cells[nb_idx].execution_count = exec_count

    # Print any stream output (truncated)
    STREAM_TAIL_LINES = 6
    for o in outputs:
        if o.output_type == "stream":
            lines = o.text.strip().splitlines()
            for line in lines[-STREAM_TAIL_LINES:]:
                print(f"    {line}")

    print(f"    ✓ done in {elapsed:.1f}s\n")

ws.close()

# ── Delete the kernel ─────────────────────────────────────────────────────────
requests.delete(f"{BASE_URL}/api/kernels/{kernel_id}", headers=HEADERS)
print("Kernel deleted.")

# ── Save executed notebook ────────────────────────────────────────────────────
nbformat.write(nb, NB_PATH)
print(f"\nExecuted notebook saved to: {NB_PATH}")
print(f"Total time: {(time.time()-start_total)/60:.1f} min")
