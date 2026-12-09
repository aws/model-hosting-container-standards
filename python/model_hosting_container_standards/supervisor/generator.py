"""
Supervisord configuration generation for ML framework process management.

This module provides functionality to generate supervisord configuration files
based on environment variables and framework-specific settings.
"""

import shlex
import sys
from pathlib import Path
from typing import Optional

from ..logging_config import get_logger
from .models import ConfigurationError, SupervisorConfig

logger = get_logger(__name__)

# Fully-qualified module for the FATAL event listener, run as `python -m ...`.
_FATAL_LISTENER_MODULE = (
    "model_hosting_container_standards.supervisor.scripts.fatal_listener"
)


def _quote_supervisord_arg(value: str) -> str:
    """Quote one token for a supervisord ``command=`` value.

    supervisord parses ``command=`` in two steps: it first applies ``%(...)s``
    expansion (plain ``value % expansions``) and then ``shlex.split``. A token
    therefore needs both:

    * ``shlex.quote`` so a path containing a space or shell metacharacter
      (e.g. ``/opt/my venv/bin/python``) stays a single token after the split,
      and
    * any literal ``%`` doubled to ``%%`` so the expansion emits a single
      ``%`` instead of raising on an unknown/incomplete format key.

    The doubling is purely for supervisord's own runtime ``%(...)s`` expansion
    of ``command=``. The INI file itself is written by ``_dict_to_ini_string``
    with ``configparser(interpolation=None)``, which serializes values verbatim
    and does not reject a lone ``%`` -- so this is not about configparser
    interpolation.

    ``shlex.quote`` leaves ``%`` untouched (it is a shell-safe character), so the
    doubling must be applied after quoting.
    """
    return shlex.quote(value).replace("%", "%%")


# Supervisord configuration template for LLM service monitoring
#
# Key behavior: LLM services are expected to run indefinitely. Any exit is considered an error.
# - exitcodes=255: Only exit code 255 is "expected" - all other exits (0,1,2...) are unexpected
# - startsecs=1: Process must run at least 1 second to be considered successfully started
# - autorestart=true/false: Controls restart behavior
#   When PROCESS_AUTO_RECOVERY=true: autorestart=true (restart on unexpected exits)
#   When PROCESS_AUTO_RECOVERY=false: autorestart=false (never restart)
# - startretries=N: Maximum restart attempts before entering FATAL state
#
# Exit code behavior with autorestart=true:
# - Exit 0-254: Unexpected → triggers restart (up to startretries limit)
# - Exit 255: Expected → no restart, process stays in EXITED state
#
# FATAL state examples (supervisorctl status output):
#   app                       FATAL     Exited too quickly (process log may have details)
#   app                       FATAL     can't find command '/path/to/missing/binary'
#   app                       FATAL     spawn error
#
# Fail-closed on FATAL:
# supervisord runs with nodaemon and does NOT exit when a program exhausts its
# start retries; it marks the program FATAL and keeps running, leaving the
# container up with nothing serving (a black hole SageMaker cannot detect). To
# make the container fail closed, the base config registers an
# [eventlistener:fatal_exit] subscribed to PROCESS_STATE_FATAL. When any
# supervised program (other than the listener itself) enters FATAL the listener
# signals supervisord to shut down; the
# entrypoint (standard_supervisor.run) treats that unrequested supervisord
# shutdown as a failure and exits with code 1 so orchestrators (SageMaker,
# Docker, Kubernetes) replace the host.
#
# Note: a program reaches FATAL only after exhausting start retries from
# BACKOFF, i.e. when each attempt exits within ``startsecs``. A process that
# stays up past ``startsecs`` and then crashes resets backoff and (with
# autorestart=true) is respawned indefinitely, so FATAL never fires. To fail
# closed on a crash that happens after a long model load, set
# SUPERVISOR_PROGRAM__APP_STARTSECS above the worst-case startup time.
def get_base_config_template(
    program_name: str,
    log_level: str,
    framework_command: str,
    auto_restart: str,
    max_start_retries: int,
    python_executable: Optional[str] = None,
) -> dict:
    """Get base supervisord configuration as dictionary structure.

    Note: We don't use supervisorctl for process management, but supervisord
    still needs minimal RPC configuration for its internal operations.

    An [eventlistener:fatal_exit] section is always included so that the
    container fails closed when the supervised program enters FATAL state. It
    runs this package's fatal_listener module, which triggers supervisord
    shutdown. ``python_executable`` selects the interpreter used to run the
    listener (defaults to the current interpreter, which is the one running the
    entrypoint and therefore has this package and supervisor installed).
    """
    # supervisord re-parses command= (it expands %(...)s and then runs
    # shlex.split), so the interpreter token must be both shell-quoted and
    # percent-escaped: an interpreter path containing a space or a '%' (e.g.
    # "/opt/my venv/bin/python") must stay a single intact token so the event
    # listener starts -- an unparseable command= would silently prevent the
    # listener from starting and defeat the fail-closed guarantee.
    interpreter = _quote_supervisord_arg(python_executable or sys.executable)
    fatal_listener_command = f"{interpreter} -m {_FATAL_LISTENER_MODULE}"
    return {
        "supervisord": {
            "nodaemon": "true",
            "loglevel": log_level,
            "logfile": "/dev/null",
            "pidfile": f"/tmp/supervisord-{program_name}.pid",
        },
        f"program:{program_name}": {
            # Escape any literal '%' in the launch command. supervisord
            # re-applies %(...)s expansion to command= at runtime, so a lone
            # '%' in a value (e.g. a vLLM arg) would otherwise raise on an
            # unknown/incomplete format key; doubling it to '%%' makes
            # supervisord emit a single literal '%' into the program's argv.
            # (The INI writer, _dict_to_ini_string, uses
            # configparser(interpolation=None) and does not itself reject '%'.)
            # framework_command is already a shlex-joined literal argv, so only
            # the '%'->'%%' doubling is applied here -- no shell re-quoting, and
            # any supervisord-style %(...)s token in the launch command is
            # passed through to argv literally rather than expanded.
            "command": framework_command.replace("%", "%%"),
            "autostart": "true",
            "autorestart": auto_restart,
            "startretries": str(max_start_retries),
            "stdout_logfile": "/dev/stdout",
            "stdout_logfile_maxbytes": "0",
            "stderr_logfile": "/dev/stderr",
            "stderr_logfile_maxbytes": "0",
            "redirect_stderr": "true",
            "exitcodes": "255",
            "startsecs": "1",
            "stopsignal": "TERM",
            "stopwaitsecs": "30",
            "stopasgroup": "true",
            "killasgroup": "true",
        },
        # Event listener that fails the container closed on PROCESS_STATE_FATAL.
        # stdout is reserved for the event listener protocol, so it is sent to
        # /dev/null here; diagnostics from the listener go to stderr.
        "eventlistener:fatal_exit": {
            "command": fatal_listener_command,
            "events": "PROCESS_STATE_FATAL",
            "autostart": "true",
            "autorestart": "true",
            "stdout_logfile": "/dev/null",
            "stdout_logfile_maxbytes": "0",
            "stderr_logfile": "/dev/stderr",
            "stderr_logfile_maxbytes": "0",
        },
    }


def generate_supervisord_config(
    config: SupervisorConfig,
    launch_command: str,
    program_name: str = "app",
    python_executable: Optional[str] = None,
) -> str:
    """Generate supervisord configuration content with validation and logging.

    Creates a supervisord configuration file content based on the provided
    configuration and launch command. Merges custom SUPERVISOR_* configuration
    with the base template.

    Args:
        config: SupervisorConfig instance with supervisor settings.
        launch_command: Command to execute in the supervised program
        program_name: Name for the supervisord program section
        python_executable: Interpreter used to run the FATAL event listener
            (defaults to the current interpreter)

    Returns:
        str: Complete supervisord configuration file content

    Raises:
        ConfigurationError: If configuration generation fails
        ValueError: If required parameters are invalid
    """
    # Validate required parameters
    if not program_name or not program_name.strip():
        error_msg = "Program name cannot be empty"
        logger.error(error_msg)
        raise ValueError(error_msg)

    # Validate launch command parameter
    if not launch_command or not launch_command.strip():
        error_msg = "Launch command cannot be empty"
        logger.error(error_msg)
        raise ValueError(error_msg)

    # Convert boolean auto_recovery to supervisord format
    # autorestart=true: restart on unexpected exits (exitcodes not in exitcodes list)
    # autorestart=false: never restart
    auto_restart = "true" if config.auto_recovery else "false"

    try:
        # Get base configuration as dictionary
        base_config = get_base_config_template(
            program_name=program_name,
            log_level=config.log_level,
            framework_command=launch_command,
            auto_restart=auto_restart,
            max_start_retries=config.max_start_retries,
            python_executable=python_executable,
        )

        # Merge custom configuration sections
        merged_config = _merge_custom_sections(base_config, config.custom_sections)

        # Convert to INI format string
        return _dict_to_ini_string(merged_config)

    except Exception as e:
        error_msg = f"Failed to generate supervisord configuration: {str(e)}"
        logger.error(error_msg)
        raise ConfigurationError(error_msg) from e


def write_supervisord_config(
    config_path: str,
    config: SupervisorConfig,
    launch_command: str,
    program_name: str = "app",
    python_executable: Optional[str] = None,
) -> None:
    """Write supervisord configuration to file with comprehensive error handling.

    Generates supervisord configuration content and writes it to the
    specified file path. Creates parent directories if they don't exist.

    Args:
        config_path: Path where the configuration file should be written
        config: SupervisorConfig instance with supervisor settings.
        launch_command: Command to execute in the supervised program
        program_name: Name for the supervisord program section
        python_executable: Interpreter used to run the FATAL event listener
            (defaults to the current interpreter)

    Raises:
        ConfigurationError: If configuration generation or validation fails
        OSError: If the configuration file cannot be written
        ValueError: If required parameters are invalid
    """
    try:
        # Generate configuration content
        config_content = generate_supervisord_config(
            config,
            launch_command,
            program_name,
            python_executable=python_executable,
        )

        # Create parent directories if they don't exist
        Path(config_path).parent.mkdir(parents=True, exist_ok=True, mode=0o755)

        # Write configuration to file
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(config_content)

        logger.info(f"Successfully wrote supervisord configuration to '{config_path}'")

    except (OSError, IOError) as e:
        error_msg = f"Failed to write configuration file '{config_path}': {str(e)}"
        logger.error(error_msg)
        raise OSError(error_msg) from e
    except Exception as e:
        error_msg = f"Unexpected error writing configuration: {str(e)}"
        logger.error(error_msg)
        raise ConfigurationError(error_msg) from e


def _merge_custom_sections(base_config: dict, custom_sections: dict) -> dict:
    """Merge custom configuration sections with base configuration.

    Args:
        base_config: Base configuration dictionary
        custom_sections: Custom configuration sections to merge

    Returns:
        dict: Merged configuration dictionary
    """
    if not custom_sections:
        return base_config

    # Merge custom sections directly into base config
    for section_name, custom_config in custom_sections.items():
        if section_name in base_config:
            # Update existing section
            for key, value in custom_config.items():
                if key in base_config[section_name]:
                    logger.info(f"Overrode setting in [{section_name}]: {key}={value}")
                else:
                    logger.info(
                        f"Added custom setting to [{section_name}]: {key}={value}"
                    )
                base_config[section_name][key] = value
        else:
            # Add new section
            base_config[section_name] = custom_config.copy()
            logger.info(
                f"Added new custom section [{section_name}] with {len(custom_config)} settings"
            )

    return base_config


def _dict_to_ini_string(config_dict: dict) -> str:
    """Convert configuration dictionary to INI format string using configparser.

    Args:
        config_dict: Configuration dictionary

    Returns:
        str: INI format configuration string
    """
    import configparser
    from io import StringIO

    # Use no interpolation: configparser is only a serializer here and must not
    # impose its own %(...)s interpolation on values. With the default
    # BasicInterpolation, config.set() raises ValueError on any lone '%' in a
    # value -- base OR a custom SUPERVISOR_* override -- which would fail config
    # generation outright. Writing verbatim keeps each value's native supervisord
    # syntax (a literal '%' doubled to '%%', or a '%(ENV_X)s' expansion) intact
    # and consistent across base and custom sections. The base command and the
    # listener interpreter are still '%'-escaped at construction time because
    # they carry a literal launch command / path that supervisord un-doubles at
    # runtime; custom sections are authored as supervisord config and keep their
    # own escaping, exactly as a hand-written supervisord.conf would.
    config = configparser.ConfigParser(interpolation=None)

    # Add sections and their key-value pairs
    for section_name, section_config in config_dict.items():
        config.add_section(section_name)
        for key, value in section_config.items():
            config.set(section_name, key, str(value))

    # Write to string buffer
    output = StringIO()
    config.write(output)

    return output.getvalue()
