"""Own and terminate a spawned Devin child process and its entire process tree."""

from __future__ import annotations

import os
import signal
import subprocess
from typing import Any


def no_window_kwargs() -> dict[str, Any]:
    """Suppress flashing console windows for subprocesses on Windows."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def own_process_group() -> dict[str, Any]:
    """Popen kwargs that place the child in its own process group/session."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def unreaped(process: subprocess.Popen[Any], *, block: bool = False) -> bool:
    """True while our leader PID is still unreaped (so its PGID cannot be recycled)."""
    if not hasattr(os, "waitid"):
        return process.poll() is None
    try:
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | (0 if block else os.WNOHANG))
    except ChildProcessError:
        return False
    return True


def kill_process_tree(process: subprocess.Popen[Any]) -> None:
    """Terminate the spawned process and every descendant in its process group."""
    if process is None:
        return
    if os.name == "nt":
        if process.poll() is not None:
            return
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            **no_window_kwargs(),
        )
        return
    if not unreaped(process):
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
