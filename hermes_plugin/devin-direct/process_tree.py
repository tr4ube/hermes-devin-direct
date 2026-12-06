"""Own and terminate a spawned Devin child process and its entire process tree."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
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
    if process.returncode is not None:
        return False
    if not (hasattr(os, "waitid") and hasattr(os, "WNOWAIT")):
        return process.poll() is None
    try:
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | (0 if block else os.WNOHANG))
    except ChildProcessError:
        return False
    return True


def is_process_alive(process: subprocess.Popen[Any] | None) -> bool:
    """Return True if ``process`` is still running, without reaping it on POSIX."""
    if process is None or process.returncode is not None:
        return False
    if os.name != "nt" and hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        try:
            info = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return False
        return info is None
    return process.poll() is None


def peek_returncode(process: subprocess.Popen[Any] | None) -> int | None:
    """Inspect a child's exit status without reaping it on POSIX (returns None if still running)."""
    if process is None:
        return None
    if process.returncode is not None:
        return process.returncode
    if os.name != "nt" and hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        try:
            info = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return process.returncode
        if info is None:
            return None
        if info.si_code == getattr(os, "CLD_EXITED", 1):
            return int(info.si_status)
        if info.si_code in (getattr(os, "CLD_KILLED", 2), getattr(os, "CLD_DUMPED", 3)):
            return -int(info.si_status)
        return int(info.si_status)
    return process.poll()


def kill_process_tree(
    process: subprocess.Popen[Any] | None,
    *,
    grace_seconds: float = 0.15,
    wait_timeout: float = 3.0,
) -> None:
    """Terminate the spawned process and every descendant in its process group, then reap once."""
    if process is None:
        return
    if os.name == "nt":
        if process.poll() is None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                **no_window_kwargs(),
            )
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            process.wait(timeout=wait_timeout)
        return
    if not unreaped(process):
        return

    pgid = process.pid
    leader_alive = is_process_alive(process)
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        with contextlib.suppress(OSError):
            process.terminate()
    except PermissionError:
        pass

    grace = max(0.0, float(grace_seconds))
    if grace > 0:
        if leader_alive:
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and is_process_alive(process):
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
        else:
            time.sleep(min(grace, 0.02))

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        with contextlib.suppress(OSError):
            process.kill()
    except PermissionError:
        pass

    with contextlib.suppress(OSError, subprocess.SubprocessError):
        process.wait(timeout=wait_timeout)
