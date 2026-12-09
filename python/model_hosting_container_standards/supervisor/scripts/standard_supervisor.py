#!/usr/bin/env python3
"""
Standard Supervisor CLI Script

Simplified CLI command that wraps and manages user launch processes under supervision.
Users can prepend 'standard-supervisor' to their existing launch commands.

Usage:
    standard-supervisor <launch_command> [args...]

Example:
    standard-supervisor vllm serve model --host 0.0.0.0 --port 8080
"""

import logging
import os
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from model_hosting_container_standards.logging_config import get_logger
from model_hosting_container_standards.supervisor.generator import (
    write_supervisord_config,
)
from model_hosting_container_standards.supervisor.models import (
    ConfigurationError,
    parse_environment_variables,
)


class ProcessManager:
    """Manages supervisord process lifecycle without supervisorctl dependency."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.process: Optional[subprocess.Popen] = None

    def start(self, config_path: str) -> subprocess.Popen:
        """Start supervisord process with the given configuration."""
        self.logger.info("Starting supervisord...")

        self.process = subprocess.Popen(["supervisord", "-c", config_path])
        time.sleep(1.0)  # Give supervisord time to start

        if self.process.poll() is not None:
            error_msg = (
                f"Supervisord failed to start. Exit code: {self.process.returncode}"
            )
            self.logger.error(error_msg)
            raise RuntimeError(error_msg)

        self.logger.info(f"Supervisord started with PID: {self.process.pid}")
        return self.process

    def terminate(self) -> None:
        """Terminate the supervisord process."""
        if not self.process:
            return

        try:
            self.process.terminate()
            self.process.wait(timeout=5)
            self.logger.info("Supervisord terminated")
        except subprocess.TimeoutExpired:
            self.logger.warning("Termination timed out, force killing...")
            self.process.kill()
            self.process.wait()
            self.logger.info("Supervisord force killed")
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")


class SignalHandler:
    """Handles process signals for graceful shutdown."""

    def __init__(self, process_manager: ProcessManager, logger: logging.Logger):
        self.process_manager = process_manager
        self.logger = logger
        self._original_handlers: Dict[int, Any] = {}
        # True once the entrypoint itself has received an external termination
        # signal (SIGTERM/SIGINT from SageMaker/Docker). The entrypoint uses
        # this to tell a shutdown it requested (exit with supervisord's code)
        # apart from an unrequested supervisord shutdown (fail closed, exit 1).
        self.shutdown_requested = False

    def setup(self) -> None:
        """Set up signal handlers."""

        def signal_handler(signum: int, frame) -> None:
            self.logger.info(f"Received signal {signum}, shutting down...")
            self.shutdown_requested = True
            self._restore_default_handlers()
            self.process_manager.terminate()
            sys.exit(0)

        # Store original handlers and set new ones
        self._original_handlers[signal.SIGTERM] = signal.signal(
            signal.SIGTERM, signal_handler
        )
        self._original_handlers[signal.SIGINT] = signal.signal(
            signal.SIGINT, signal_handler
        )

    def _restore_default_handlers(self) -> None:
        """Restore default signal handlers to prevent recursive calls."""
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)


class StandardSupervisor:
    """Main supervisor orchestrator."""

    def __init__(self):
        self.logger = get_logger(__name__)
        self._setup_logging()

        self.process_manager = ProcessManager(self.logger)
        self.signal_handler = SignalHandler(self.process_manager, self.logger)

    def _setup_logging(self) -> None:
        """Configure logging based on environment."""
        log_level = os.getenv("LOG_LEVEL", "INFO").upper()
        self.logger.setLevel(getattr(logging, log_level, logging.INFO))

    def parse_arguments(self) -> List[str]:
        """Parse command-line arguments to extract launch command."""
        launch_command = sys.argv[1:]

        if not launch_command:
            print("ERROR: No launch command provided", file=sys.stderr)
            print(
                "Usage: standard-supervisor <launch_command> [args...]", file=sys.stderr
            )
            print(
                "Example: standard-supervisor vllm serve model --host 0.0.0.0 --port 8080",
                file=sys.stderr,
            )
            sys.exit(1)

        return launch_command

    def _install_dependencies(self, launch_command: List[str]) -> bool:
        """Install customer dependencies if enabled via STANDARD_AUTO_INSTALL_REQ.

        Extracts the Python interpreter from the launch command so that packages
        are installed into the same site-packages the framework will use.

        Args:
            launch_command: The framework launch command (e.g.
                ["python3", "-m", "vllm.entrypoints.openai.api_server", ...]).

        Returns:
            True if installation succeeded or was skipped.
            False if installation failed.
        """
        from model_hosting_container_standards.common.dependency_manager import (
            STANDARD_PIP_ARGS,
            install_requirements,
            is_auto_install_enabled,
            resolve_python_from_command,
        )

        if not is_auto_install_enabled():
            self.logger.info("Automatic requirements installation disabled")
            return True

        python_executable = resolve_python_from_command(launch_command)
        pip_args = os.getenv(STANDARD_PIP_ARGS)
        success = install_requirements(
            pip_args=pip_args,
            python_executable=python_executable,
        )
        if not success:
            self.logger.error("Dependency installation failed, aborting startup")
        return success

    def run(self) -> int:
        """Main execution method."""
        launch_command = self.parse_arguments()
        self.logger.info(f"Starting: {' '.join(launch_command)}")

        # Parse configuration
        try:
            config = parse_environment_variables()
        except ConfigurationError as e:
            self.logger.error(f"Configuration error: {e}")
            return 1

        # Pre-launch: install customer dependencies from model artifacts
        if not self._install_dependencies(launch_command):
            return 1

        config_path = config.config_path
        program_name = "app"

        try:
            # Generate and start supervisor
            self.logger.info("Generating supervisor configuration...")
            # Use shlex.join (inverse of supervisord's shlex.split on command=) so
            # that arguments containing spaces or quotes — e.g. a JSON value passed
            # to vLLM's --speculative-config — survive the round-trip intact.
            write_supervisord_config(
                config_path=config_path,
                config=config,
                launch_command=shlex.join(launch_command),
                program_name=program_name,
                python_executable=sys.executable,
            )

            supervisord_process = self.process_manager.start(config_path)
            self.signal_handler.setup()

            # Wait for supervisord to exit using poll loop
            # This allows signal handlers to interrupt and respond quickly
            self.logger.info("Supervisord running, waiting for completion...")
            while supervisord_process.poll() is None:
                time.sleep(0.5)  # Check twice per second

            exit_code = supervisord_process.returncode
            self.logger.info(f"Supervisord exited with code: {exit_code}")

            # Reaching here means supervisord exited WITHOUT the entrypoint
            # requesting it. A normal/requested shutdown (SIGTERM/SIGINT from
            # SageMaker/Docker) is handled by SignalHandler, which terminates
            # supervisord and exits this process with code 0 before control
            # returns here -- so that path never reaches this code. Any
            # supervisord exit observed at this point is therefore unrequested:
            # a FATAL-triggered shutdown from our event listener, or an
            # unexpected supervisord death. Fail closed with exit code 1 so
            # orchestrators (SageMaker, Docker, Kubernetes) replace the host.
            # The FATAL event listener logs (to stderr) which program went
            # FATAL, so no additional state is tracked here.
            if self.signal_handler.shutdown_requested:
                # Defensive fallback: the signal handler exits the process
                # directly today, so this branch is normally unreachable. If a
                # future change lets the handler fall through to here, honor the
                # requested graceful shutdown and return supervisord's own code.
                return exit_code

            self.logger.error(
                "Supervisord shut down without a shutdown request from the "
                f"entrypoint (supervisord exit code {exit_code}); this means "
                "the supervised program reached FATAL or supervisord died "
                "unexpectedly. Exiting with code 1 so the container is replaced."
            )
            return 1

        except Exception as e:
            self.logger.error(f"Unexpected error: {e}")
            return 1
        finally:
            # Cleanup - only delete auto-generated temp files, not user-specified configs
            user_specified_config = os.getenv("SUPERVISOR_CONFIG_PATH")
            should_cleanup = (
                config_path.startswith("/tmp/")
                and os.path.exists(config_path)
                and not user_specified_config
            )
            if should_cleanup:
                try:
                    os.unlink(config_path)
                except OSError as e:
                    self.logger.warning(f"Failed to clean up config file: {e}")


def _is_supervisor_enabled() -> bool:
    """Check if supervisor mode is enabled via environment variable."""
    return os.getenv("PROCESS_AUTO_RECOVERY", "true").lower() in ("true", "1")


def _launch_command_directly() -> None:
    """Launch command directly without supervisor (replaces current process)."""
    launch_command = sys.argv[1:]

    if not launch_command:
        print("ERROR: No launch command provided", file=sys.stderr)
        print("Usage: standard-supervisor <launch_command> [args...]", file=sys.stderr)
        sys.exit(1)

    # Pre-launch: install customer dependencies from model artifacts
    from model_hosting_container_standards.common.dependency_manager import (
        STANDARD_PIP_ARGS,
        install_requirements,
        is_auto_install_enabled,
        resolve_python_from_command,
    )

    if is_auto_install_enabled():
        python_executable = resolve_python_from_command(launch_command)
        pip_args = os.getenv(STANDARD_PIP_ARGS)
        if not install_requirements(
            pip_args=pip_args,
            python_executable=python_executable,
        ):
            print("ERROR: Dependency installation failed", file=sys.stderr)
            sys.exit(1)

    # Replace current process with the command
    # If execvp fails, it will raise an exception and Python will exit
    os.execvp(launch_command[0], launch_command)


def main() -> int:
    """Main entry point for standard-supervisor CLI."""
    if not _is_supervisor_enabled():
        _launch_command_directly()
        # Note: execvp replaces process, so we never reach here

    # Run with supervisor
    supervisor = StandardSupervisor()
    return supervisor.run()


if __name__ == "__main__":
    sys.exit(main())
