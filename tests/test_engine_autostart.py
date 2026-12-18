"""The engine that is not running gets started by Kai, not by a terminal.

A player who presses "draw" with ComfyUI switched off should get a picture,
not a lecture: the engine remembers the folder, starts it on the first
refused connection, waits for it to answer, and retries the request once.
"""

from __future__ import annotations

import os
import signal
import sys

from app.runtime.comfyui import ComfyClient, ComfyEngine

def _free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_a_dead_engine_is_started_by_kai_and_the_request_retried(tmp_path):
    port = _free_port()
    pid_file = tmp_path / "pid"
    cmd = [
        sys.executable,
        "-c",
        f"import http.server,os;open({str(pid_file)!r},'w').write(str(os.getpid()));"
        f"http.server.HTTPServer(('127.0.0.1',{port}),http.server.SimpleHTTPRequestHandler).serve_forever()",
    ]
    engine = ComfyEngine(tmp_path / "comfyui.json", base_url=f"http://127.0.0.1:{port}")
    engine.set_autostart(cmd, str(tmp_path))
    client = ComfyClient(engine.base_url, on_down=engine._revive, timeout=2.0)
    try:
        res = client._send("GET", "/queue")  # refused → started → retried → answered
        assert res.status_code == 404  # http.server's answer to /queue; the point is: not unreachable
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGTERM)
            except (ProcessLookupError, ValueError):
                pass


def test_the_folder_survives_a_reboot(tmp_path):
    path = tmp_path / "comfyui.json"
    engine = ComfyEngine(path, base_url="http://127.0.0.1:9")
    engine.set_autostart(["/bin/true"], "/Data/LocalAI/ComfyUI")
    again = ComfyEngine(path)
    assert again._autostart == (["/bin/true"], "/Data/LocalAI/ComfyUI")  # noqa: SLF001


def test_connecting_with_a_folder_teaches_kai_to_start_it(bootstrapped_client, tmp_path):
    port = _free_port()
    sh = tmp_path / "start.sh"
    sh.write_text(
        f"#!/bin/sh\nexec {sys.executable} -m http.server {port} --bind 127.0.0.1\n"
    )
    res = bootstrapped_client.post(
        "/api/v1/setup/comfyui/connect",
        headers={"Authorization": f"Bearer {bootstrapped_client.admin_token}"},
        json={"base_url": f"http://127.0.0.1:{port}", "dir": str(tmp_path)},
    )
    assert res.status_code == 200, res.text
    engine = bootstrapped_client.app.state.comfy
    assert engine._autostart is not None  # noqa: SLF001
    assert engine._autostart[1] == str(tmp_path)  # noqa: SLF001