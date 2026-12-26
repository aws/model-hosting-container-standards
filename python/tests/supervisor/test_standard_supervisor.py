"""
Unit tests for StandardSupervisor CLI components.

These tests focus on individual components of the standard-supervisor CLI
without requiring actual supervisor processes or system integration.
"""

import logging
import os
import shlex
import signal
import subprocess
import sys
from unittest.mock import Mock, patch

import pytest

from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
    ProcessManager,
    SignalHandler,
    StandardSupervisor,
)


class TestProcessManager:
    """Test the ProcessManager class."""

    def test_init(self):
        """Test ProcessManager initialization."""
        logger = Mock()
        manager = ProcessManager(logger)

        assert manager.logger == logger
        assert manager.process is None

    @patch("subprocess.Popen")
    @patch("subprocess.run")
    @patch("time.sleep")
    def test_start_success(self, mock_sleep, mock_run, mock_popen):
        """Test successful process start."""
        # Mock successful process start
        mock_process = Mock()
        mock_process.poll.return_value = None  # Process is running
        mock_process.pid = 12345
        mock_popen.return_value = mock_process

        logger = Mock()
        manager = ProcessManager(logger)

        result = manager.start("/tmp/test.conf")

        assert result == mock_process
        assert manager.process == mock_process
        mock_popen.assert_called_once_with(["supervisord", "-c", "/tmp/test.conf"])
        mock_sleep.assert_called_once_with(1.0)

    @patch("subprocess.Popen")
    @patch("time.sleep")
    def test_start_failure(self, mock_sleep, mock_popen):
        """Test process start failure."""
        # Mock failed process start
        mock_process = Mock()
        mock_process.poll.return_value = 1  # Process exited with error
        mock_process.returncode = 1
        mock_popen.return_value = mock_process

        logger = Mock()
        manager = ProcessManager(logger)

        with pytest.raises(RuntimeError, match="Supervisord failed to start"):
            manager.start("/tmp/test.conf")

    def test_terminate_no_process(self):
        """Test terminate when no process is running."""
        logger = Mock()
        manager = ProcessManager(logger)

        # Should not raise an exception
        manager.terminate()

    def test_terminate_success(self):
        """Test successful process termination."""
        mock_process = Mock()
        mock_process.terminate.return_value = None
        mock_process.wait.return_value = 0

        logger = Mock()
        manager = ProcessManager(logger)
        manager.process = mock_process

        manager.terminate()

        mock_process.terminate.assert_called_once()
        mock_process.wait.assert_called_once_with(timeout=5)

    def test_terminate_timeout_and_kill(self):
        """Test process termination with timeout and force kill."""
        mock_process = Mock()
        mock_process.terminate.return_value = None
        mock_process.wait.side_effect = [subprocess.TimeoutExpired("cmd", 5), 0]
        mock_process.kill.return_value = None

        logger = Mock()
        manager = ProcessManager(logger)
        manager.process = mock_process

        manager.terminate()

        mock_process.terminate.assert_called_once()
        mock_process.kill.assert_called_once()
        assert mock_process.wait.call_count == 2


class TestSignalHandler:
    """Test the SignalHandler class."""

    def test_init(self):
        """Test SignalHandler initialization."""
        process_manager = Mock()
        logger = Mock()
        handler = SignalHandler(process_manager, logger)

        assert handler.process_manager == process_manager
        assert handler.logger == logger
        assert handler._original_handlers == {}

    @patch("signal.signal")
    def test_setup(self, mock_signal):
        """Test signal handler setup."""
        process_manager = Mock()
        logger = Mock()
        handler = SignalHandler(process_manager, logger)

        # Mock original handlers
        original_term = Mock()
        original_int = Mock()
        mock_signal.side_effect = [original_term, original_int]

        handler.setup()

        # Verify signal handlers were set
        assert mock_signal.call_count == 2
        calls = mock_signal.call_args_list
        assert calls[0][0][0] == signal.SIGTERM
        assert calls[1][0][0] == signal.SIGINT

        # Verify original handlers were stored
        assert handler._original_handlers[signal.SIGTERM] == original_term
        assert handler._original_handlers[signal.SIGINT] == original_int


class TestStandardSupervisor:
    """Test the StandardSupervisor main class."""

    def test_init(self):
        """Test StandardSupervisor initialization."""
        supervisor = StandardSupervisor()

        assert supervisor.logger is not None
        assert supervisor.process_manager is not None
        assert supervisor.signal_handler is not None

    @pytest.mark.parametrize(
        "env, expected",
        [
            ({"LOG_LEVEL": "DEBUG"}, logging.DEBUG),
            ({"LOG_LEVEL": "ERROR"}, logging.ERROR),
            ({"LOG_LEVEL": "warning"}, logging.WARNING),
            ({"LOG_LEVEL": "10"}, logging.DEBUG),
            ({"LOG_LEVEL": "40"}, logging.ERROR),
            ({"LOG_LEVEL": "invalid"}, logging.ERROR),
            ({}, logging.ERROR),
            (
                {"SAGEMAKER_CONTAINER_LOG_LEVEL": "30", "LOG_LEVEL": "DEBUG"},
                logging.WARNING,
            ),
        ],
    )
    def test_setup_logging(self, env, expected):
        """Use the shared logging configuration for supervisor messages."""
        with patch.dict(os.environ, env, clear=True):
            assert StandardSupervisor().logger.level == expected

    def test_parse_arguments_valid(self):
        """Test argument parsing with valid arguments."""
        supervisor = StandardSupervisor()

        with patch.object(sys, "argv", ["standard-supervisor", "echo", "hello"]):
            result = supervisor.parse_arguments()
            assert result == ["echo", "hello"]

    def test_parse_arguments_complex(self):
        """Test argument parsing with complex command."""
        supervisor = StandardSupervisor()

        with patch.object(
            sys,
            "argv",
            ["standard-supervisor", "vllm", "serve", "model", "--host", "0.0.0.0"],
        ):
            result = supervisor.parse_arguments()
            assert result == ["vllm", "serve", "model", "--host", "0.0.0.0"]

    def test_parse_arguments_empty(self):
        """Test argument parsing with no arguments."""
        supervisor = StandardSupervisor()

        with patch.object(sys, "argv", ["standard-supervisor"]):
            with pytest.raises(SystemExit) as exc_info:
                supervisor.parse_arguments()
            assert exc_info.value.code == 1

    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.parse_environment_variables"
    )
    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.write_supervisord_config"
    )
    def test_run_requested_shutdown_returns_supervisord_code(
        self, mock_write_config, mock_parse_env
    ):
        """A shutdown the entrypoint requested returns supervisord's own code.

        When the entrypoint has received an external SIGTERM/SIGINT (modelled
        here by ``shutdown_requested`` being True), supervisord's exit is
        expected, so the entrypoint returns supervisord's exit code unchanged
        (0 for a clean SageMaker/Docker stop) rather than failing closed.
        """
        mock_config = Mock()
        mock_config.config_path = "/tmp/test.conf"
        mock_parse_env.return_value = mock_config

        mock_process = Mock()
        mock_process.poll.side_effect = [None, None, 0]  # Running, then exit
        mock_process.returncode = 0

        supervisor = StandardSupervisor()
        supervisor.process_manager.start = Mock(return_value=mock_process)
        supervisor.signal_handler.setup = Mock()
        # Simulate the entrypoint having handled an external termination signal.
        supervisor.signal_handler.shutdown_requested = True

        with patch.object(sys, "argv", ["standard-supervisor", "echo", "test"]):
            with patch("time.sleep"):  # Mock sleep to speed up test
                result = supervisor.run()

        assert result == 0
        mock_write_config.assert_called_once()
        supervisor.process_manager.start.assert_called_once()

    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.parse_environment_variables"
    )
    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.write_supervisord_config"
    )
    def test_run_fails_closed_on_unrequested_shutdown(
        self, mock_write_config, mock_parse_env, tmp_path
    ):
        """An unrequested supervisord shutdown must fail the container closed.

        The FATAL event listener shuts supervisord down, which exits gracefully
        (code 0). The entrypoint did NOT request that shutdown
        (``shutdown_requested`` is False), so the container must fail closed with
        exit code 1 so orchestrators replace the host. The decision depends only
        on whether the entrypoint requested the shutdown.
        """
        config_path = str(tmp_path / "supervisord.conf")
        mock_config = Mock()
        mock_config.config_path = config_path
        mock_parse_env.return_value = mock_config

        mock_process = Mock()
        mock_process.poll.side_effect = [None, 0]
        mock_process.returncode = 0  # graceful supervisord shutdown exits 0

        supervisor = StandardSupervisor()
        supervisor.process_manager.start = Mock(return_value=mock_process)
        supervisor.signal_handler.setup = Mock()

        with patch.object(sys, "argv", ["standard-supervisor", "echo", "test"]):
            with patch("time.sleep"):
                result = supervisor.run()

        assert result == 1

    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.parse_environment_variables"
    )
    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.write_supervisord_config"
    )
    def test_run_fails_closed_when_supervisord_dies_nonzero(
        self, mock_write_config, mock_parse_env, tmp_path
    ):
        """An unexpected supervisord death (nonzero exit) also fails closed.

        Any supervisord exit the entrypoint did not request -- whatever code
        supervisord returns -- must map to container exit code 1.
        """
        config_path = str(tmp_path / "supervisord.conf")
        mock_config = Mock()
        mock_config.config_path = config_path
        mock_parse_env.return_value = mock_config

        mock_process = Mock()
        mock_process.poll.side_effect = [None, 3]
        mock_process.returncode = 3  # unexpected supervisord death

        supervisor = StandardSupervisor()
        supervisor.process_manager.start = Mock(return_value=mock_process)
        supervisor.signal_handler.setup = Mock()

        with patch.object(sys, "argv", ["standard-supervisor", "echo", "test"]):
            with patch("time.sleep"):
                result = supervisor.run()

        assert result == 1

    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.parse_environment_variables"
    )
    def test_run_configuration_error(self, mock_parse_env):
        """Test run with configuration error."""
        from model_hosting_container_standards.supervisor.models import (
            ConfigurationError,
        )

        mock_parse_env.side_effect = ConfigurationError("Invalid config")

        supervisor = StandardSupervisor()
        supervisor.process_manager.check_tools_available = Mock(return_value=(True, ""))

        with patch.object(sys, "argv", ["standard-supervisor", "echo", "test"]):
            result = supervisor.run()

        assert result == 1

    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.parse_environment_variables"
    )
    @patch(
        "model_hosting_container_standards.supervisor.scripts.standard_supervisor.write_supervisord_config"
    )
    def test_run_preserves_quoted_json_argument(
        self, mock_write_config, mock_parse_env
    ):
        """Regression test for SM_VLLM_SPECULATIVE_CONFIG quote stripping.

        An argv element that contains spaces and double quotes (such as the JSON
        passed to vLLM's --speculative-config) must be shell-quoted when joined
        into supervisord's ``command=`` field. supervisord re-parses that field
        with ``shlex.split``; with a plain ``" ".join`` the quotes were stripped
        and the JSON broke apart into multiple tokens. See ticket P446501135.
        """
        mock_config = Mock()
        mock_config.config_path = "/tmp/test.conf"
        mock_parse_env.return_value = mock_config

        mock_process = Mock()
        mock_process.poll.side_effect = [None, 0]
        mock_process.returncode = 0

        supervisor = StandardSupervisor()
        supervisor.process_manager.start = Mock(return_value=mock_process)
        supervisor.signal_handler.setup = Mock()

        speculative_config = (
            '{"model": "/opt/ml/additional-model-data-sources/eagle", '
            '"method": "eagle3", "num_speculative_tokens": 3, '
            '"parallel_drafting": true}'
        )
        argv = [
            "python3",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--speculative-config",
            speculative_config,
            "--host",
            "0.0.0.0",
        ]

        with patch.object(sys, "argv", ["standard-supervisor", *argv]):
            with patch("time.sleep"):
                supervisor.run()

        # The launch_command written to the config must round-trip back to the
        # original argv when supervisord parses it with shlex.split.
        _, kwargs = mock_write_config.call_args
        launch_command = kwargs["launch_command"]
        assert shlex.split(launch_command) == argv
        # The JSON value must remain a single intact token.
        assert speculative_config in shlex.split(launch_command)


class TestHelperFunctions:
    """Test helper functions in standard_supervisor module."""

    def test_is_supervisor_enabled_true_values(self):
        """Test _is_supervisor_enabled with values that should return True."""
        from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
            _is_supervisor_enabled,
        )

        true_values = ["true", "True", "TRUE", "1"]
        for value in true_values:
            with patch.dict(os.environ, {"PROCESS_AUTO_RECOVERY": value}):
                assert (
                    _is_supervisor_enabled() is True
                ), f"PROCESS_AUTO_RECOVERY={value} should return True"

    def test_is_supervisor_enabled_false_values(self):
        """Test _is_supervisor_enabled with values that should return False."""
        from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
            _is_supervisor_enabled,
        )

        false_values = ["false", "False", "0", "yes", "on", "no", "off", ""]
        for value in false_values:
            with patch.dict(os.environ, {"PROCESS_AUTO_RECOVERY": value}):
                assert (
                    _is_supervisor_enabled() is False
                ), f"PROCESS_AUTO_RECOVERY={value} should return False"

    def test_is_supervisor_enabled_default(self):
        """Test _is_supervisor_enabled with no environment variable set."""
        from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
            _is_supervisor_enabled,
        )

        # Clear PROCESS_AUTO_RECOVERY if it exists
        env = {k: v for k, v in os.environ.items() if k != "PROCESS_AUTO_RECOVERY"}
        with patch.dict(os.environ, env, clear=True):
            assert (
                _is_supervisor_enabled() is True
            ), "Default should be True when PROCESS_AUTO_RECOVERY is not set"

    def test_launch_command_directly_no_args(self):
        """Test _launch_command_directly with no arguments."""
        from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
            _launch_command_directly,
        )

        with patch.object(sys, "argv", ["standard-supervisor"]):
            with pytest.raises(SystemExit) as exc_info:
                _launch_command_directly()
            assert exc_info.value.code == 1

    @patch("os.execvp")
    def test_launch_command_directly_success(self, mock_execvp):
        """Test _launch_command_directly with valid command."""
        from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
            _launch_command_directly,
        )

        with patch.object(sys, "argv", ["standard-supervisor", "echo", "test"]):
            _launch_command_directly()
            mock_execvp.assert_called_once_with("echo", ["echo", "test"])

    @patch("os.execvp")
    def test_launch_command_directly_file_not_found(self, mock_execvp):
        """Test _launch_command_directly with non-existent command."""
        from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
            _launch_command_directly,
        )

        mock_execvp.side_effect = FileNotFoundError("Command not found")

        with patch.object(sys, "argv", ["standard-supervisor", "nonexistent_command"]):
            with pytest.raises(FileNotFoundError):
                _launch_command_directly()

    @patch("os.execvp")
    def test_launch_command_directly_permission_error(self, mock_execvp):
        """Test _launch_command_directly with permission error."""
        from model_hosting_container_standards.supervisor.scripts.standard_supervisor import (
            _launch_command_directly,
        )

        mock_execvp.side_effect = PermissionError("Permission denied")

        with patch.object(sys, "argv", ["standard-supervisor", "echo", "test"]):
            with pytest.raises(PermissionError):
                _launch_command_directly()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
