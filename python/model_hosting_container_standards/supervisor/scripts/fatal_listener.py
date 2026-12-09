#!/usr/bin/env python3
"""
Supervisord event listener that fails the container closed on FATAL.

supervisord runs with ``nodaemon`` and never exits on its own when a supervised
program exhausts its start retries: it simply marks the program FATAL and keeps
running. That leaves the container "up" with nothing listening on the serving
port, which the orchestrator cannot detect, so the host is never replaced (a
black hole).

This listener subscribes to ``PROCESS_STATE_FATAL``. When any supervised program
(other than this listener itself) enters FATAL, it:

1. logs which program went FATAL to stderr, for diagnostics;
2. sends SIGTERM to its parent (supervisord) to trigger a graceful shutdown of
   all programs;
3. acknowledges the event only after the signal succeeds. If the signal fails,
   it rejects the event (FAIL) instead of acking, so supervisord re-queues the
   event and a later delivery retries the signal.

A malformed event payload is a separate, practically unreachable case
(supervisord emits well-formed payloads): it is logged and acked so a parse bug
cannot wedge the listener. Rejecting an un-parseable event would spin -- the
same event re-delivers and fails to parse again with no backoff -- so a parse
error is deliberately NOT treated as a retryable signal failure.

The container fails closed because the entrypoint treats any supervisord
shutdown it did not itself request as a failure and exits 1. The SIGTERM sent
here goes to supervisord, not to the entrypoint, so the entrypoint never marks
the shutdown as requested -- it exits non-zero.

Communication with supervisord uses the event listener protocol over this
process's stdin/stdout, so this module MUST NOT write anything to stdout except
the protocol tokens emitted by ``supervisor.childutils``. All diagnostics go to
stderr. Importing this module also imports the package's logging setup, which
attaches a ``StreamHandler(sys.stdout)`` to the package loggers; ``main``
redirects any such handler to stderr before the protocol starts (see
``_redirect_stdout_logging_to_stderr``) so stray package log records cannot
corrupt the protocol. ``supervisor`` is already a dependency of this package.
"""

import logging
import os
import signal
import sys

from supervisor import childutils

FATAL_EVENT = "PROCESS_STATE_FATAL"


def _log(message: str) -> None:
    """Write a diagnostic line to stderr (stdout is the protocol channel)."""
    print(f"[fatal_listener] {message}", file=sys.stderr, flush=True)


def _redirect_stdout_logging_to_stderr() -> None:
    """Keep the event-listener protocol channel (stdout) free of log records.

    Importing this module pulls in the package's ``supervisor`` subpackage,
    whose ``logging_config`` attaches a ``logging.StreamHandler(sys.stdout)`` to
    the package loggers at import time. In an event-listener process stdout is
    the supervisord protocol channel, so a log record emitted through one of
    those handlers would corrupt the protocol and silently defeat fail-closed.
    Point every logging handler that currently targets this process's stdout at
    stderr instead; diagnostics (see ``_log``) already go to stderr.
    """
    stdout = sys.stdout
    loggers = [logging.getLogger()]
    loggers += [
        logging.getLogger(name) for name in list(logging.root.manager.loggerDict)
    ]
    for lg in loggers:
        for handler in list(getattr(lg, "handlers", [])):
            if (
                isinstance(handler, logging.StreamHandler)
                and getattr(handler, "stream", None) is stdout
            ):
                handler.setStream(sys.stderr)


def _shutdown_supervisord() -> None:
    """Ask the parent supervisord to shut down gracefully via SIGTERM.

    Raises ``OSError`` if the signal cannot be delivered. The caller must treat
    that as a failure to fail closed (it does not swallow the error): acking the
    event anyway would let supervisord keep running with nothing serving.
    """
    ppid = os.getppid()
    _log(f"requesting supervisord shutdown (SIGTERM to pid {ppid})")
    os.kill(ppid, signal.SIGTERM)


def run(
    stdin=sys.stdin,
    stdout=sys.stdout,
    own_name: str = "",
) -> int:
    """Listen for FATAL events and fail the container closed when one occurs."""
    while True:
        headers, payload = childutils.listener.wait(stdin, stdout)
        try:
            actionable = False
            processname = ""
            if headers.get("eventname") == FATAL_EVENT:
                pheaders = childutils.get_headers(payload)
                processname = pheaders.get("processname", "")
                # Ignore a FATAL for the listener itself to avoid self-triggering.
                actionable = bool(processname) and processname != own_name
        except Exception as e:  # never let a parse error wedge the listener
            # Any exception here is raised while parsing a FATAL event
            # (get_headers runs only for FATAL). Acking -- not rejecting -- is
            # deliberate: a parse failure is deterministic, so FAIL would
            # re-deliver the same unparseable event forever with no backoff.
            # This branch is practically unreachable; supervisord emits
            # well-formed payloads.
            _log(f"error handling event: {e}")
            childutils.listener.ok(stdout)
            continue

        if not actionable:
            # Not an actionable event: acknowledge and keep listening.
            childutils.listener.ok(stdout)
            continue

        # Actionable FATAL. Signal supervisord BEFORE acknowledging the event so
        # a failed signal is not masked by a successful ACK. This process only
        # requests the shutdown; the entrypoint is what exits 1, once supervisord
        # actually stops (it treats an unrequested supervisord shutdown as a
        # failure). If the signal fails we must NOT ack: acking and returning
        # would let supervisord restart this listener and keep running with
        # nothing serving. Instead we reject the event (FAIL), which makes
        # supervisord re-queue it so a later delivery retries the signal.
        _log(
            f"program '{processname}' entered FATAL; requesting supervisord "
            "shutdown so the entrypoint fails the container closed (exit 1)"
        )
        try:
            _shutdown_supervisord()
        except OSError as e:
            _log(
                f"failed to signal supervisord: {e}; rejecting the event so "
                "supervisord re-delivers it and the signal is retried"
            )
            childutils.listener.fail(stdout)
            continue
        childutils.listener.ok(stdout)
        return 0


def main() -> int:
    # Importing this module attaches stdout logging handlers (see module
    # docstring); redirect them to stderr before the event-listener protocol
    # starts so a stray package log record cannot corrupt the protocol channel.
    _redirect_stdout_logging_to_stderr()
    # supervisord launches this module with a fixed command and no arguments;
    # it reads only the process name supervisord exports in the environment.
    own_name = os.environ.get("SUPERVISOR_PROCESS_NAME", "")
    return run(
        stdin=sys.stdin,
        stdout=sys.stdout,
        own_name=own_name,
    )


if __name__ == "__main__":
    sys.exit(main())
