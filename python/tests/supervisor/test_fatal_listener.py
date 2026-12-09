"""Unit tests for the FATAL event listener.

These drive ``fatal_listener.run()`` directly so every branch runs: an
actionable FATAL, a FATAL for the listener's own name, an empty process name, a
non-FATAL event, a payload-parse exception, and a failure to signal supervisord.

Two styles are used:
* a faithful protocol test that speaks the real supervisor event-listener
  protocol over ``io.StringIO`` and asserts the READY/RESULT tokens, and
* mock-based tests that control the event stream precisely to exercise each
  decision branch and assert exactly one SIGTERM is sent, and only for an
  actionable FATAL.
"""

import io
import signal
import sys
from unittest.mock import MagicMock, patch

from model_hosting_container_standards.supervisor.scripts import fatal_listener

_LISTENER = "model_hosting_container_standards.supervisor.scripts.fatal_listener"


def _fatal_payload(processname: str) -> str:
    return (
        f"processname:{processname} groupname:{processname} "
        "from_state:BACKOFF to_state:FATAL"
    )


def _header_line(eventname: str, payload: str) -> str:
    return (
        "ver:3.0 server:supervisor serial:1 pool:fatal_exit poolserial:1 "
        f"eventname:{eventname} len:{len(payload)}\n"
    )


class TestRunProtocol:
    """Faithful protocol test using the real supervisor.childutils."""

    @patch(f"{_LISTENER}.os.kill")
    @patch(f"{_LISTENER}.os.getppid", return_value=4321)
    def test_fatal_event_acks_and_signals_supervisord(self, mock_getppid, mock_kill):
        payload = _fatal_payload("app")
        stdin = io.StringIO(_header_line("PROCESS_STATE_FATAL", payload) + payload)
        stdout = io.StringIO()

        rc = fatal_listener.run(stdin=stdin, stdout=stdout, own_name="fatal_exit")

        assert rc == 0
        out = stdout.getvalue()
        # Listener announced readiness and acknowledged the event.
        assert "READY" in out
        assert "RESULT 2\nOK" in out
        # Exactly one SIGTERM to the parent supervisord.
        mock_kill.assert_called_once_with(4321, signal.SIGTERM)


class TestRunBranches:
    """Mock-based branch coverage with a controlled event stream."""

    def _run_with_events(self, events, own_name="fatal_exit", kill_side_effect=None):
        """Feed ``events`` (list of (eventname, processname)) to run().

        Each event becomes one (headers, payload) pair. get_headers is stubbed
        to return the process name. os.kill/os.getppid are patched. Returns
        (return_code, mock_childutils, mock_kill).
        """
        wait_results = [({"eventname": ev}, pn) for ev, pn in events]
        header_lookup = {pn: {"processname": pn} for _, pn in events}

        mock_childutils = MagicMock()
        mock_childutils.listener.wait.side_effect = wait_results
        mock_childutils.get_headers.side_effect = lambda payload: header_lookup.get(
            payload, {"processname": payload}
        )

        with patch(f"{_LISTENER}.childutils", mock_childutils):
            with patch(f"{_LISTENER}.os.getppid", return_value=99):
                with patch(
                    f"{_LISTENER}.os.kill", side_effect=kill_side_effect
                ) as mock_kill:
                    rc = fatal_listener.run(own_name=own_name)
        return rc, mock_childutils, mock_kill

    def test_signals_once_for_actionable_fatal(self):
        rc, cu, mock_kill = self._run_with_events([("PROCESS_STATE_FATAL", "app")])
        assert rc == 0
        mock_kill.assert_called_once_with(99, signal.SIGTERM)
        cu.listener.ok.assert_called_once()

    def test_ignores_fatal_for_own_name_then_acts_on_app(self):
        # First a FATAL for the listener itself (ignored), then the app FATAL.
        rc, cu, mock_kill = self._run_with_events(
            [("PROCESS_STATE_FATAL", "fatal_exit"), ("PROCESS_STATE_FATAL", "app")]
        )
        assert rc == 0
        # Signalled only for 'app', not for the listener's own FATAL.
        mock_kill.assert_called_once_with(99, signal.SIGTERM)
        # Acknowledged both events.
        assert cu.listener.ok.call_count == 2

    def test_ignores_empty_processname_then_acts_on_app(self):
        rc, cu, mock_kill = self._run_with_events(
            [("PROCESS_STATE_FATAL", ""), ("PROCESS_STATE_FATAL", "app")]
        )
        assert rc == 0
        mock_kill.assert_called_once_with(99, signal.SIGTERM)
        assert cu.listener.ok.call_count == 2

    def test_ignores_non_fatal_event_then_acts_on_app(self):
        rc, cu, mock_kill = self._run_with_events(
            [("PROCESS_STATE_RUNNING", "app"), ("PROCESS_STATE_FATAL", "app")]
        )
        assert rc == 0
        mock_kill.assert_called_once_with(99, signal.SIGTERM)
        assert cu.listener.ok.call_count == 2

    def test_parse_exception_is_handled_then_acts_on_app(self):
        # get_headers raises for the first event; run() must not wedge and must
        # still acknowledge, then handle the next (app) FATAL normally.
        mock_childutils = MagicMock()
        mock_childutils.listener.wait.side_effect = [
            ({"eventname": "PROCESS_STATE_FATAL"}, "bad"),
            ({"eventname": "PROCESS_STATE_FATAL"}, "app"),
        ]
        mock_childutils.get_headers.side_effect = [
            ValueError("malformed payload"),
            {"processname": "app"},
        ]

        with patch(f"{_LISTENER}.childutils", mock_childutils):
            with patch(f"{_LISTENER}.os.getppid", return_value=99):
                with patch(f"{_LISTENER}.os.kill") as mock_kill:
                    rc = fatal_listener.run(own_name="fatal_exit")

        assert rc == 0
        mock_kill.assert_called_once_with(99, signal.SIGTERM)
        # The errored event was still acknowledged, plus the app event.
        assert mock_childutils.listener.ok.call_count == 2

    def test_signals_for_non_app_program(self):
        # The listener fails the container closed for ANY supervised program
        # that reaches FATAL, not only 'app' (e.g. a program added via
        # SUPERVISOR_PROGRAM__<NAME>_*). Only the listener's own FATAL is ignored.
        rc, cu, mock_kill = self._run_with_events([("PROCESS_STATE_FATAL", "sidecar")])
        assert rc == 0
        mock_kill.assert_called_once_with(99, signal.SIGTERM)
        cu.listener.ok.assert_called_once()

    def test_kill_failure_rejects_event_and_retries_on_redelivery(self):
        # If the signal to supervisord fails, the listener must NOT ack (acking
        # would leave supervisord running with nothing serving). It rejects the
        # event (FAIL) so supervisord re-queues it; a later delivery retries and,
        # once the signal succeeds, the listener acks and returns 0.
        rc, cu, mock_kill = self._run_with_events(
            [("PROCESS_STATE_FATAL", "app"), ("PROCESS_STATE_FATAL", "app")],
            kill_side_effect=[OSError("no such process"), None],
        )
        assert rc == 0
        # Signalled on both the first (failed) and second (successful) delivery.
        assert mock_kill.call_count == 2
        # First delivery rejected; second acknowledged. Never acked the failure.
        cu.listener.fail.assert_called_once()
        cu.listener.ok.assert_called_once()


class TestMain:
    """main() wiring."""

    def test_main_reads_own_name_from_env_and_runs(self):
        with patch.dict(
            "os.environ", {"SUPERVISOR_PROCESS_NAME": "fatal_exit"}, clear=False
        ):
            with patch(f"{_LISTENER}.run", return_value=0) as mock_run:
                with patch("sys.argv", ["fatal_listener"]):
                    rc = fatal_listener.main()

        assert rc == 0
        _, kwargs = mock_run.call_args
        assert kwargs["own_name"] == "fatal_exit"

    def test_main_redirects_stdout_logging_before_running(self):
        """main() must neutralize stdout log handlers before the protocol runs.

        The event-listener protocol owns stdout, so main() must call
        _redirect_stdout_logging_to_stderr before run(), otherwise a package
        log record could corrupt the protocol (F10).
        """
        order = []
        with patch.dict("os.environ", {"SUPERVISOR_PROCESS_NAME": ""}, clear=False):
            with patch(
                f"{_LISTENER}._redirect_stdout_logging_to_stderr",
                side_effect=lambda: order.append("redirect"),
            ):
                with patch(
                    f"{_LISTENER}.run",
                    side_effect=lambda **_: order.append("run") or 0,
                ):
                    rc = fatal_listener.main()

        assert rc == 0
        assert order == ["redirect", "run"]


class TestRedirectStdoutLogging:
    """_redirect_stdout_logging_to_stderr (F10)."""

    def test_stdout_streamhandler_is_pointed_at_stderr(self):
        import logging

        lg = logging.getLogger("test_redirect_stdout_logging_fixture")
        for h in list(lg.handlers):
            lg.removeHandler(h)
        handler = logging.StreamHandler(sys.stdout)
        lg.addHandler(handler)
        try:
            assert handler.stream is sys.stdout
            fatal_listener._redirect_stdout_logging_to_stderr()
            # The handler no longer writes to the protocol channel.
            assert handler.stream is sys.stderr
        finally:
            lg.removeHandler(handler)

    def test_leaves_non_stdout_handlers_untouched(self):
        import io
        import logging

        lg = logging.getLogger("test_redirect_stdout_logging_fixture2")
        for h in list(lg.handlers):
            lg.removeHandler(h)
        other = io.StringIO()
        handler = logging.StreamHandler(other)
        lg.addHandler(handler)
        try:
            fatal_listener._redirect_stdout_logging_to_stderr()
            # A handler bound to some other stream is left alone.
            assert handler.stream is other
        finally:
            lg.removeHandler(handler)
