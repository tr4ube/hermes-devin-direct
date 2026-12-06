"""Own and terminate a spawned Devin child process and its entire process tree."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import signal
import struct
import subprocess
import sys
import time
from typing import Any

_DARWIN_P_PID = 1
_DARWIN_WNOHANG = 0x00000001
_DARWIN_WEXITED = 0x00000004
_DARWIN_WNOWAIT = 0x00000020
_DARWIN_CLD_EXITED = 1
_DARWIN_CLD_KILLED = 2
_DARWIN_CLD_DUMPED = 3
_DARWIN_LIBC: Any | None = None
_DARWIN_LIBC_INIT = False


def _get_darwin_waitid() -> Any | None:
    """Return ctypes handle to libc ``waitid`` on macOS where Python omits ``os.waitid``."""
    global _DARWIN_LIBC, _DARWIN_LIBC_INIT
    if sys.platform != "darwin":
        return None
    if not _DARWIN_LIBC_INIT:
        _DARWIN_LIBC_INIT = True
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            fn = libc.waitid
            fn.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_void_p, ctypes.c_int]
            fn.restype = ctypes.c_int
            _DARWIN_LIBC = fn
        except (OSError, AttributeError):
            _DARWIN_LIBC = None
    return _DARWIN_LIBC


def _waitid_nowait(pid: int, *, block: bool = False) -> tuple[bool, int | None]:
    """Non-reaping waitid query.

    Returns ``(is_unreaped, exit_code_or_none)`` where:
    - ``(True, None)`` means the process is still running (unreaped).
    - ``(True, rc)`` means the process exited with ``rc`` and is still unreaped (zombie).
    - ``(False, None)`` means the process is already reaped (``ECHILD``).
    Raises ``NotImplementedError`` if the platform supports neither ``os.waitid`` nor Darwin libc ``waitid``.
    """
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        flags = os.WEXITED | os.WNOWAIT | (0 if block else os.WNOHANG)
        try:
            info = os.waitid(os.P_PID, pid, flags)
        except ChildProcessError:
            return False, None
        if info is None:
            return True, None
        if info.si_code == getattr(os, "CLD_EXITED", 1):
            return True, int(info.si_status)
        if info.si_code in (getattr(os, "CLD_KILLED", 2), getattr(os, "CLD_DUMPED", 3)):
            return True, -int(info.si_status)
        return True, int(info.si_status)

    darwin_waitid = _get_darwin_waitid()
    if darwin_waitid is not None:
        buf = ctypes.create_string_buffer(256)
        flags = _DARWIN_WEXITED | _DARWIN_WNOWAIT | (0 if block else _DARWIN_WNOHANG)
        ctypes.set_errno(0)
        rc = darwin_waitid(_DARWIN_P_PID, pid, ctypes.byref(buf), flags)
        if rc != 0:
            err = ctypes.get_errno()
            if err == errno.ECHILD:
                return False, None
            raise OSError(err, os.strerror(err))
        # Darwin 64-bit siginfo_t prefix: int si_signo(0), int si_errno(4), int si_code(8),
        # pid_t si_pid(12), uid_t si_uid(16), int si_status(20).
        _si_signo, _si_errno, si_code, si_pid, _si_uid, si_status = struct.unpack_from("=iiiiIi", buf.raw, 0)
        if si_pid == 0:
            return True, None
        if si_code == _DARWIN_CLD_EXITED:
            return True, int(si_status)
        if si_code in (_DARWIN_CLD_KILLED, _DARWIN_CLD_DUMPED):
            return True, -int(si_status)
        return True, int(si_status)

    raise NotImplementedError("Non-reaping waitid is unavailable on this platform")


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
    if os.name != "nt":
        try:
            is_unreaped, _rc = _waitid_nowait(process.pid, block=block)
        except (NotImplementedError, OSError):
            return process.poll() is None
        return is_unreaped
    return process.poll() is None


def is_process_alive(process: subprocess.Popen[Any] | None) -> bool:
    """Return True if ``process`` is still running, without reaping it on POSIX."""
    if process is None or process.returncode is not None:
        return False
    if os.name != "nt":
        try:
            is_unreaped, rc = _waitid_nowait(process.pid, block=False)
        except (NotImplementedError, OSError):
            return process.poll() is None
        return is_unreaped and rc is None
    return process.poll() is None


def peek_returncode(process: subprocess.Popen[Any] | None) -> int | None:
    """Inspect a child's exit status without reaping it on POSIX (returns None if still running)."""
    if process is None:
        return None
    if process.returncode is not None:
        return process.returncode
    if os.name != "nt":
        try:
            is_unreaped, rc = _waitid_nowait(process.pid, block=False)
        except (NotImplementedError, OSError):
            return process.poll()
        return rc if is_unreaped else process.returncode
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
