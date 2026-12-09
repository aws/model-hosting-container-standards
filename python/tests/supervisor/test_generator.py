"""
Unit tests for supervisor configuration generator.

These tests focus on the configuration generation logic
without requiring actual file I/O or supervisor processes.
"""

import shlex
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from model_hosting_container_standards.supervisor.generator import (
    _dict_to_ini_string,
    _merge_custom_sections,
    generate_supervisord_config,
    get_base_config_template,
    write_supervisord_config,
)
from model_hosting_container_standards.supervisor.models import (
    ConfigurationError,
    SupervisorConfig,
)


class TestGetBaseConfigTemplate:
    """Test the base configuration template generation."""

    def test_basic_template_structure(self):
        """Test that basic template has all required sections."""
        template = get_base_config_template(
            program_name="test_program",
            log_level="info",
            framework_command="echo test",
            auto_restart="true",
            max_start_retries=3,
        )

        # Check all required sections exist
        expected_sections = [
            "supervisord",
            "program:test_program",
        ]

        for section in expected_sections:
            assert section in template

    def test_program_section_configuration(self):
        """Test program section has correct configuration."""
        template = get_base_config_template(
            program_name="llm_engine",
            log_level="debug",
            framework_command="vllm serve model",
            auto_restart="false",
            max_start_retries=5,
        )

        program_section = template["program:llm_engine"]

        assert program_section["command"] == "vllm serve model"
        assert program_section["autorestart"] == "false"
        assert program_section["startretries"] == "5"
        assert program_section["exitcodes"] == "255"
        assert program_section["startsecs"] == "1"
        assert program_section["stdout_logfile"] == "/dev/stdout"
        assert program_section["stderr_logfile"] == "/dev/stderr"

    def test_supervisord_section_configuration(self):
        """Test supervisord section has correct configuration."""
        template = get_base_config_template(
            program_name="test_program",
            log_level="debug",
            framework_command="echo test",
            auto_restart="true",
            max_start_retries=3,
        )

        supervisord_section = template["supervisord"]

        assert supervisord_section["nodaemon"] == "true"
        assert supervisord_section["loglevel"] == "debug"
        assert supervisord_section["logfile"] == "/dev/null"
        assert "test_program" in supervisord_section["pidfile"]

    def test_fatal_eventlistener_section_present(self):
        """The base template must register a PROCESS_STATE_FATAL event listener.

        This is the fail-closed mechanism: without it, supervisord stays alive
        on FATAL and the container black-holes.
        """
        template = get_base_config_template(
            program_name="app",
            log_level="info",
            framework_command="echo test",
            auto_restart="true",
            max_start_retries=3,
        )

        assert "eventlistener:fatal_exit" in template
        listener = template["eventlistener:fatal_exit"]
        assert listener["events"] == "PROCESS_STATE_FATAL"
        assert listener["autostart"] == "true"
        # The listener protocol owns stdout; it must not be echoed to the
        # container's stdout stream.
        assert listener["stdout_logfile"] == "/dev/null"
        assert "scripts.fatal_listener" in listener["command"]

    def test_fatal_eventlistener_uses_given_interpreter(self):
        """The listener command must honor the given interpreter."""
        template = get_base_config_template(
            program_name="app",
            log_level="info",
            framework_command="echo test",
            auto_restart="true",
            max_start_retries=3,
            python_executable="/opt/venv/bin/python",
        )

        command = template["eventlistener:fatal_exit"]["command"]
        assert command.startswith("/opt/venv/bin/python -m ")
        assert command.endswith("scripts.fatal_listener")

    def test_fatal_eventlistener_quotes_interpreter_with_space(self):
        """A python_executable path containing a space must stay one token.

        supervisord re-parses the ``command=`` value with ``shlex.split``. If
        the interpreter path is interpolated raw, a space in it (e.g. a venv at
        "/opt/my venv/bin/python") splits into two tokens and the event listener
        fails to start, silently defeating the fail-closed guarantee.
        """
        template = get_base_config_template(
            program_name="app",
            log_level="info",
            framework_command="echo test",
            auto_restart="true",
            max_start_retries=3,
            python_executable="/opt/my venv/bin/python",
        )

        command = template["eventlistener:fatal_exit"]["command"]
        # Parse exactly as supervisord does.
        tokens = shlex.split(command)
        # Interpreter survives as a single intact token.
        assert tokens[0] == "/opt/my venv/bin/python"
        assert tokens[1] == "-m"
        assert tokens[2] == (
            "model_hosting_container_standards.supervisor.scripts.fatal_listener"
        )

    def test_generated_config_contains_eventlistener(self):
        """generate_supervisord_config should emit the eventlistener section."""
        config = SupervisorConfig(
            auto_recovery=True, max_start_retries=3, log_level="info"
        )

        result = generate_supervisord_config(config, "echo test", "app")

        assert "[eventlistener:fatal_exit]" in result
        assert "events = PROCESS_STATE_FATAL" in result

    def test_fatal_eventlistener_escapes_percent_in_interpreter(self):
        """A '%' (with a space) in the interpreter must survive supervisord parsing.

        supervisord expands ``%(...)s`` in ``command=`` (plain
        ``value % expansions``) *before* ``shlex.split``. A literal '%' must be
        doubled to '%%' so it round-trips to a single '%' instead of raising on
        an unknown/incomplete format key. This is the second half of the quoting
        concern alongside shell-quoting for spaces.
        """
        template = get_base_config_template(
            program_name="app",
            log_level="info",
            framework_command="echo test",
            auto_restart="true",
            max_start_retries=3,
            python_executable="/opt/py%dir/my venv/python",
        )

        command = template["eventlistener:fatal_exit"]["command"]
        # Stored value doubles the percents so supervisord's %(...)s expansion
        # of command= collapses them back to a single literal '%'.
        assert "%%" in command
        # Reproduce supervisord's parse: expand %(...)s, then shlex.split.
        tokens = shlex.split(command % {})
        assert tokens[0] == "/opt/py%dir/my venv/python"
        assert tokens[1] == "-m"
        assert tokens[2] == (
            "model_hosting_container_standards.supervisor.scripts.fatal_listener"
        )

    def test_program_command_escapes_percent(self):
        """A '%' in the launch command must be doubled in the program command.

        supervisord re-applies its own %(...)s expansion to command= at runtime,
        so a launch command carrying a literal '%' (e.g. a vLLM arg value) must
        be doubled to '%%' to survive as a single literal '%' in argv. The
        program's command= escapes '%' to '%%' just like the listener's
        interpreter does. (The INI writer uses configparser(interpolation=None),
        so configparser itself does not reject or require escaping a '%'.)
        """
        template = get_base_config_template(
            program_name="app",
            log_level="info",
            framework_command="serve --arg 50%done",
            auto_restart="true",
            max_start_retries=3,
        )

        command = template["program:app"]["command"]
        assert command == "serve --arg 50%%done"
        # supervisord's %(...)s expansion recovers the single literal '%'.
        assert command % {} == "serve --arg 50%done"

    def test_generated_config_with_percent_command_round_trips(self):
        """generate_supervisord_config must not raise on a '%' launch command.

        The INI writer uses configparser(interpolation=None), so a lone '%' is
        serialized verbatim rather than rejected. This exercises the full write
        path end to end for both the launch command and the listener
        interpreter, and that supervisord's runtime %(...)s expansion recovers
        the original values.
        """
        import configparser

        config = SupervisorConfig(
            auto_recovery=True, max_start_retries=3, log_level="info"
        )

        result = generate_supervisord_config(
            config,
            "serve --arg 50%done",
            "app",
            python_executable="/opt/py%dir/python",
        )

        parsed = configparser.ConfigParser()
        parsed.read_string(result)
        # Read raw so the doubled percent is intact, then apply supervisord's
        # expand step to recover the original values.
        raw_program = parsed.get("program:app", "command", raw=True)
        assert raw_program % {} == "serve --arg 50%done"
        raw_listener = parsed.get("eventlistener:fatal_exit", "command", raw=True)
        tokens = shlex.split(raw_listener % {})
        assert tokens[0] == "/opt/py%dir/python"

    def test_custom_section_percent_value_does_not_fail_generation(self):
        """A '%' in a custom SUPERVISOR_* override must not break generation.

        configparser is only a serializer here, so it must not reject or rewrite
        a custom value because it contains '%'. Custom sections are authored as
        supervisord config and are written verbatim: a literal '%' is left for
        the author to double (as supervisord requires), and a '%(ENV_X)s'
        expansion is preserved rather than escaped. Escaping every value here
        would corrupt such expansions, so generation must simply not fail.
        """
        import configparser

        config = SupervisorConfig(
            auto_recovery=True,
            max_start_retries=3,
            log_level="info",
            custom_sections={
                "program:app": {"environment": "PCT=50%,HOME=%(ENV_HOME)s"}
            },
        )

        # Must not raise ConfigurationError while writing the INI.
        result = generate_supervisord_config(config, "echo test", "app")

        parsed = configparser.ConfigParser(interpolation=None)
        parsed.read_string(result)
        # Written verbatim: the lone '%' and the %(...)s expansion are intact.
        assert parsed.get("program:app", "environment") == "PCT=50%,HOME=%(ENV_HOME)s"


class TestMergeCustomSections:
    """Test custom configuration section merging."""

    def test_merge_empty_custom_sections(self):
        """Test merging with empty custom sections."""
        base_config = {"program:test": {"command": "echo test", "autorestart": "true"}}
        custom_sections = {}

        result = _merge_custom_sections(base_config, custom_sections)

        assert result == base_config

    def test_merge_override_existing_setting(self):
        """Test overriding existing settings in base config."""
        base_config = {
            "program:test": {
                "command": "echo test",
                "autorestart": "true",
                "startsecs": "1",
            }
        }
        custom_sections = {"program:test": {"startsecs": "10", "stopwaitsecs": "30"}}

        result = _merge_custom_sections(base_config, custom_sections)

        expected = {
            "program:test": {
                "command": "echo test",
                "autorestart": "true",
                "startsecs": "10",  # Overridden
                "stopwaitsecs": "30",  # Added
            }
        }
        assert result == expected

    def test_merge_add_new_section(self):
        """Test adding completely new sections."""
        base_config = {"program:test": {"command": "echo test"}}
        custom_sections = {
            "eventlistener:memmon": {
                "command": "memmon -a 200MB",
                "events": "PROCESS_STATE_FATAL",
            }
        }

        result = _merge_custom_sections(base_config, custom_sections)

        assert "program:test" in result
        assert "eventlistener:memmon" in result
        assert result["eventlistener:memmon"]["command"] == "memmon -a 200MB"

    def test_merge_modifies_base_config(self):
        """Test that merging modifies the base config in place."""
        base_config = {"program:test": {"command": "echo test", "autorestart": "true"}}
        original_base = {
            "program:test": {"command": "echo test", "autorestart": "true"}
        }

        custom_sections = {"program:test": {"startsecs": "10"}}

        result = _merge_custom_sections(base_config, custom_sections)

        # Should modify base config in place
        assert result is base_config
        assert base_config != original_base
        assert base_config["program:test"]["startsecs"] == "10"


class TestDictToIniString:
    """Test INI string generation from dictionary."""

    def test_simple_config(self):
        """Test simple configuration conversion."""
        config_dict = {
            "section1": {"key1": "value1", "key2": "value2"},
            "section2": {"key3": "value3"},
        }

        result = _dict_to_ini_string(config_dict)

        assert "[section1]" in result
        assert "key1 = value1" in result
        assert "key2 = value2" in result
        assert "[section2]" in result
        assert "key3 = value3" in result

    def test_empty_config(self):
        """Test empty configuration conversion."""
        config_dict = {}
        result = _dict_to_ini_string(config_dict)
        assert result == ""

    def test_section_ordering(self):
        """Test that sections are properly separated with empty lines."""
        config_dict = {"section1": {"key1": "value1"}, "section2": {"key2": "value2"}}

        result = _dict_to_ini_string(config_dict)
        lines = result.split("\n")

        # Expected structure:
        # [section1]      <- lines[0]
        # key1=value1     <- lines[1]
        # (empty line)    <- lines[2]
        # [section2]      <- lines[3]
        # key2=value2     <- lines[4]
        # (empty line)    <- lines[5]

        # Find section positions
        section1_idx = lines.index("[section1]")
        section2_idx = lines.index("[section2]")

        # Verify empty line after section1's content (section1 + key + empty line)
        assert lines[section1_idx + 2] == "", "Missing empty line after section1"

        # Verify empty line after section2's content for consistency
        assert lines[section2_idx + 2] == "", "Missing empty line after section2"

        # Verify sections are in correct order
        assert section1_idx < section2_idx, "Sections should maintain order"


class TestGenerateSupervisordConfig:
    """Test the main configuration generation function."""

    def test_basic_generation(self):
        """Test basic configuration generation."""
        config = SupervisorConfig(
            auto_recovery=True, max_start_retries=3, log_level="info"
        )

        result = generate_supervisord_config(config, "echo test", "test_program")

        assert "[program:test_program]" in result
        assert "command = echo test" in result
        assert "autorestart = true" in result
        assert "startretries = 3" in result

    def test_auto_recovery_disabled(self):
        """Test configuration with auto recovery disabled."""
        config = SupervisorConfig(
            auto_recovery=False, max_start_retries=1, log_level="debug"
        )

        result = generate_supervisord_config(config, "python script.py", "my_program")

        assert "autorestart = false" in result
        assert "startretries = 1" in result
        assert "loglevel = debug" in result

    def test_custom_sections_integration(self):
        """Test integration with custom sections."""
        custom_sections = {
            "program:llm_engine": {"startsecs": "15", "stopwaitsecs": "45"},
            "supervisord": {"logfile_maxbytes": "100MB"},
        }

        config = SupervisorConfig(
            auto_recovery=True,
            max_start_retries=5,
            log_level="info",
            custom_sections=custom_sections,
        )

        result = generate_supervisord_config(config, "vllm serve model", "llm_engine")

        assert "startsecs = 15" in result
        assert "stopwaitsecs = 45" in result
        assert "logfile_maxbytes = 100MB" in result
        assert "startretries = 5" in result

    def test_empty_launch_command_error(self):
        """Test error handling for empty launch command."""
        config = SupervisorConfig()

        with pytest.raises(ValueError, match="Launch command cannot be empty"):
            generate_supervisord_config(config, "", "test_program")

        with pytest.raises(ValueError, match="Launch command cannot be empty"):
            generate_supervisord_config(config, "   ", "test_program")

    def test_empty_program_name_error(self):
        """Test error handling for empty program name."""
        config = SupervisorConfig()

        with pytest.raises(ValueError, match="Program name cannot be empty"):
            generate_supervisord_config(config, "echo test", "")

        with pytest.raises(ValueError, match="Program name cannot be empty"):
            generate_supervisord_config(config, "echo test", "   ")

    def test_special_characters_in_command(self):
        """Test handling of special characters in launch command."""
        config = SupervisorConfig()

        command_with_quotes = "python -c \"print('Hello World')\""
        result = generate_supervisord_config(
            config, command_with_quotes, "test_program"
        )

        assert command_with_quotes in result

    @patch(
        "model_hosting_container_standards.supervisor.generator.get_base_config_template"
    )
    def test_exception_handling(self, mock_get_template):
        """Test exception handling in configuration generation."""
        mock_get_template.side_effect = Exception("Template error")

        config = SupervisorConfig()

        with pytest.raises(
            ConfigurationError, match="Failed to generate supervisord configuration"
        ):
            generate_supervisord_config(config, "echo test", "test_program")


class TestWriteSupervisordConfig:
    """Test configuration file writing."""

    def test_successful_write(self):
        """Test successful configuration file writing."""
        config = SupervisorConfig(
            auto_recovery=True, max_start_retries=2, log_level="info"
        )

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            temp_path = f.name

        try:
            write_supervisord_config(temp_path, config, "echo test", "test_program")

            # Verify file was created and has content
            content = Path(temp_path).read_text()
            assert "[program:test_program]" in content
            assert "command = echo test" in content
            assert "startretries = 2" in content

        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_directory_creation(self):
        """Test that parent directories are created if they don't exist."""
        config = SupervisorConfig()

        with tempfile.TemporaryDirectory() as temp_dir:
            nested_path = Path(temp_dir) / "nested" / "dir" / "config.conf"

            write_supervisord_config(
                str(nested_path), config, "echo test", "test_program"
            )

            assert nested_path.exists()
            content = nested_path.read_text()
            assert "[program:test_program]" in content

    @patch("builtins.open", side_effect=OSError("Permission denied"))
    def test_write_permission_error(self, mock_open):
        """Test handling of file write permission errors."""
        config = SupervisorConfig()

        with pytest.raises(OSError, match="Failed to write configuration file"):
            write_supervisord_config(
                "/invalid/path/config.conf", config, "echo test", "test_program"
            )

    def test_invalid_launch_command_propagation(self):
        """Test that validation errors are properly propagated."""
        config = SupervisorConfig()

        with tempfile.NamedTemporaryFile() as f:
            with pytest.raises(
                ConfigurationError, match="Launch command cannot be empty"
            ):
                write_supervisord_config(f.name, config, "", "test_program")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
