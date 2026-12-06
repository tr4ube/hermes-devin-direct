"""Typed exceptions with HTTP status_code values for Hermes error classification."""

from __future__ import annotations

from typing import Any


class DevinDirectError(RuntimeError):
    """Base error raised by devin-direct; carries an HTTP-compatible ``status_code``."""

    status_code: int | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        self.body = body


class DevinCLIMissingError(DevinDirectError):
    """The Devin CLI executable could not be found."""

    # Use 424 (< 500) so Hermes' streaming 5xx unmask probe never re-runs a missing CLI non-streaming.
    status_code = 424


class DevinAuthError(DevinDirectError):
    """Devin CLI is not logged in or its authentication expired."""

    status_code = 401


class DevinRefusalError(DevinDirectError):
    """Devin or the upstream model refused the request."""

    status_code = 400


class DevinRateLimitError(DevinDirectError):
    """Devin reported a rate limit or quota exhaustion."""

    status_code = 429


class DevinTimeoutError(DevinDirectError, TimeoutError):
    """Timed out waiting for Devin to respond."""

    # Use 408 Request Timeout (< 500) so Hermes' streaming 5xx unmask probe does not double a 300s timeout to 600s.
    status_code = 408


class DevinCancelledError(DevinDirectError):
    """The in-flight Devin request was cancelled."""

    status_code = 499


class DevinProcessError(DevinDirectError):
    """The Devin ACP subprocess exited unexpectedly or returned a protocol error."""

    status_code = 502


def classify_api_error(error: BaseException, **_: Any) -> dict[str, Any] | None:
    """ProviderProfile ``classify_api_error`` hook for Hermes' failover pipeline."""
    name = type(error).__name__
    if name == "DevinCancelledError":
        # Hermes' stale-call watchdog cancels hung calls via client.cancel(); classify as timeout.
        return {"reason": "timeout"}
    if name == "DevinTimeoutError":
        return {"reason": "timeout", "retryable": True}
    if name == "DevinAuthError":
        return {"reason": "auth", "retryable": False, "should_fallback": False}
    if name == "DevinCLIMissingError":
        # Avoid FailoverReason.overloaded (in Hermes' RETRYABLE_CLIENT_REASONS, which retries with
        # backoff and renders misleading "overloaded" copy). "unknown" + retryable=False fails fast,
        # triggers immediate fallback if configured, and preserves the missing-CLI install hint.
        return {"reason": "unknown", "retryable": False, "should_fallback": True}
    if name == "DevinRefusalError":
        return {"reason": "content_policy_blocked", "retryable": False, "should_fallback": True}
    if name == "DevinRateLimitError":
        return {"reason": "rate_limit", "retryable": True, "should_fallback": True}
    if name == "DevinProcessError":
        return {"reason": "server_error", "retryable": True, "should_fallback": True}
    return None
