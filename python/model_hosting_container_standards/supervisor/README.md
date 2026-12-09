# Supervisor Process Management

Provides supervisord-based process management for ML frameworks with automatic recovery and container-friendly logging.

## Overview

This module wraps your ML framework (vLLM, TensorRT-LLM, etc.) with supervisord to provide:

- **Automatic Process Monitoring**: Detects when your service crashes or exits unexpectedly
- **Auto-Recovery**: Automatically restarts failed processes with configurable retry limits
- **Container-Friendly**: Exits with code 1 after max retries so orchestrators (Docker, Kubernetes) can detect failures
- **Production Ready**: Structured logging, configurable behavior, and battle-tested supervisord underneath

**Use Case**: Deploy ML frameworks on SageMaker or any container platform with automatic crash recovery and proper failure signaling.

## Quick Setup (Simplified CLI Approach)

### 1. Install the Package
```bash
pip install model-hosting-container-standards
```

### 2. Use standard-supervisor with Your Command
Simply prepend `standard-supervisor` to your existing framework command:

```dockerfile
# Basic usage - just add standard-supervisor before your command
CMD ["standard-supervisor", "vllm", "serve", "model", "--host", "0.0.0.0", "--port", "8080"]
```

### 3. Alternative: Entrypoint Style
```dockerfile
# Use as entrypoint for more flexibility
ENTRYPOINT ["standard-supervisor"]
CMD ["vllm", "serve", "model", "--host", "0.0.0.0", "--port", "8080"]
```

That's it! No complex setup, no script extraction, no custom entrypoints needed.

## Configuration

Configure supervisor behavior using the unified `SUPERVISOR_*` environment variable pattern. These can be set in your Dockerfile with `ENV` or overridden at container runtime.

### Default Behavior
- **Config file**: `/tmp/supervisord.conf` (generated automatically)
- **Auto-recovery**: Enabled by default (disable with `PROCESS_AUTO_RECOVERY=false`)
- **Max retries**: 3 attempts (when auto-recovery is enabled)
- **Log level**: info

### Configuration Options

#### Application-Level Configuration (Recommended)
Use these simple environment variables for common settings:

```bash
# Basic application behavior
export PROCESS_AUTO_RECOVERY=false                  # Auto-restart on failure (default: true)
export PROCESS_MAX_START_RETRIES=3                  # Max restart attempts (default: 3, only applies when auto-recovery is enabled)
export LOG_LEVEL=info                               # Log level (default: info, options: debug, info, warn, error, critical)
```

#### Advanced SUPERVISOR_* Configuration
Use the pattern `SUPERVISOR_{SECTION}_{KEY}=VALUE` for advanced supervisord customization:

**Important**:
- The default program name is `app`
- To target specific programs, use double underscores `__` to represent colons in section names
- Program names in environment variables use the same format (e.g., `APP` for `app`)

```bash
# Program section overrides (for default program "app")
export SUPERVISOR_PROGRAM__APP_STARTSECS=10              # Seconds to wait before considering started (default: 1)
export SUPERVISOR_PROGRAM__APP_STOPWAITSECS=30           # Seconds to wait for graceful shutdown (default: 10)
export SUPERVISOR_PROGRAM__APP_AUTORESTART=unexpected    # Advanced restart control (true/false/unexpected)

# For program-specific overrides, use the program name (default: "app")
# Or use application-level variables like PROCESS_MAX_START_RETRIES for simpler configuration

# Supervisord daemon configuration
export SUPERVISOR_SUPERVISORD_LOGLEVEL=debug        # Daemon log level (can differ from application LOG_LEVEL)
export SUPERVISOR_SUPERVISORD_LOGFILE=/tmp/supervisord.log  # Log file location

# Unix HTTP server configuration
export SUPERVISOR_UNIX_HTTP_SERVER_FILE=/tmp/supervisor.sock  # Socket file location
```

### Common Configuration Examples

```bash
# High availability setup with more retries (recommended approach)
export PROCESS_MAX_START_RETRIES=10
export SUPERVISOR_PROGRAM__APP_STARTSECS=30
export SUPERVISOR_PROGRAM__APP_STARTRETRIES=10

# Debug mode with verbose logging
export LOG_LEVEL=debug
export SUPERVISOR_SUPERVISORD_LOGLEVEL=debug

# Quick restart for development
export SUPERVISOR_PROGRAM__APP_STARTSECS=1
export SUPERVISOR_PROGRAM__APP_STOPWAITSECS=5
export SUPERVISOR_PROGRAM__APP_STARTRETRIES=1

# Enable auto-recovery for production
export PROCESS_AUTO_RECOVERY=true
export PROCESS_MAX_START_RETRIES=3
```

### Runtime Override Examples

Environment variables set in the Dockerfile can be overridden when launching the container:

```bash
# Override max retries at runtime (recommended)
docker run -e PROCESS_MAX_START_RETRIES=5 my-image

# Enable auto-recovery at runtime (recommended for production)
docker run -e PROCESS_AUTO_RECOVERY=true my-image

# Change log level for debugging (recommended)
docker run -e LOG_LEVEL=debug my-image

# Override multiple settings (recommended approach)
docker run \
  -e PROCESS_MAX_START_RETRIES=10 \
  -e PROCESS_AUTO_RECOVERY=true \
  -e LOG_LEVEL=debug \
  my-image

# Advanced: Direct supervisord configuration override
docker run \
  -e SUPERVISOR_PROGRAM__APP_STARTSECS=30 \
  -e SUPERVISOR_PROGRAM__APP_STARTRETRIES=5 \
  -e SUPERVISOR_SUPERVISORD_LOGLEVEL=debug \
  my-image
```

## Automatic Dependency Installation

`standard-supervisor` automatically installs Python dependencies from a `requirements.txt` file in the model directory before starting the inference server. This uses `uv` when available, falling back to `pip`.

### Default Behavior

If `/opt/ml/model/requirements.txt` exists, it is installed automatically. No configuration needed.

### Configuration

```bash
# Disable automatic installation
export STANDARD_AUTO_INSTALL_REQ=false

# Use explicit pip arguments instead of auto-discovery
export STANDARD_PIP_ARGS="-r /custom/path/requirements.txt --index-url https://my-index/simple"
```

When `STANDARD_PIP_ARGS` is set, auto-discovery is skipped — the value is passed directly as arguments to the install command.

### Offline Installs

Place wheel files in a `requirements/` subdirectory alongside `requirements.txt`:

```
/opt/ml/model/
├── requirements.txt
└── requirements/
    └── my_package-1.0.0-py3-none-any.whl
```

The installer automatically adds `--find-links` to resolve packages locally.

For full details, see [Dependency Installation Guide](../../../docs/sagemaker/06_dependency_installation.md).

## Complete Examples

### Basic vLLM Example
```dockerfile
FROM vllm/vllm-openai:latest

# Install model hosting container standards (includes supervisor)
RUN pip install model-hosting-container-standards

# Use standard-supervisor with your vLLM command
CMD ["standard-supervisor", "vllm", "serve", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "--host", "0.0.0.0", "--port", "8080", "--dtype", "auto"]
```

### TensorRT-LLM Example
```dockerfile
FROM nvcr.io/nvidia/tensorrt:23.08-py3

# Install dependencies and model hosting container standards
RUN pip install tensorrt-llm model-hosting-container-standards

# Use standard-supervisor with TensorRT-LLM
CMD ["standard-supervisor", "python", "-m", "tensorrt_llm.hlapi.llm_api", "--host", "0.0.0.0", "--port", "8080"]
```

### Advanced Configuration Example
```dockerfile
FROM vllm/vllm-openai:latest

# Install model hosting container standards
RUN pip install model-hosting-container-standards

# Configure supervisor behavior (recommended approach)
ENV PROCESS_MAX_START_RETRIES=5
ENV LOG_LEVEL=debug
ENV SUPERVISOR_PROGRAM__APP_STARTSECS=30
ENV SUPERVISOR_PROGRAM__APP_STARTRETRIES=5

# Use standard-supervisor with custom configuration
CMD ["standard-supervisor", "vllm", "serve", "model", "--host", "0.0.0.0", "--port", "8080"]
```

### SageMaker Integration with Custom Script
```dockerfile
FROM vllm/vllm-openai:latest

# Install model hosting container standards
RUN pip install model-hosting-container-standards

# Copy your custom startup script
COPY sagemaker-entrypoint.sh .
RUN chmod +x sagemaker-entrypoint.sh

# Configure supervisor for production (recommended approach)
ENV PROCESS_MAX_START_RETRIES=3
ENV PROCESS_AUTO_RECOVERY=true

# Use standard-supervisor with your custom script
CMD ["standard-supervisor", "./sagemaker-entrypoint.sh"]
```

### Entrypoint Style for Flexibility
```dockerfile
FROM vllm/vllm-openai:latest

# Install model hosting container standards
RUN pip install model-hosting-container-standards

# Optional: Configure supervisor (recommended approach)
ENV PROCESS_MAX_START_RETRIES=5
ENV LOG_LEVEL=info

# Use as entrypoint for runtime flexibility
ENTRYPOINT ["standard-supervisor"]
CMD ["vllm", "serve", "model", "--host", "0.0.0.0", "--port", "8080"]
```

### Service Monitoring Behavior

**Expected Behavior**: LLM services should run indefinitely. Any exit is treated as an error.

**Restart Logic**:
1. If your service exits for any reason (crash, OOM, etc.), it will be automatically restarted
2. Maximum restart attempts: `PROCESS_MAX_START_RETRIES` (default: 3)
3. If restart limit is exceeded, the program enters supervisord's FATAL state
4. A built-in event listener (`[eventlistener:fatal_exit]`) detects `PROCESS_STATE_FATAL`,
   shuts supervisord down, and `standard-supervisor` exits with code **1**
5. This signals to container orchestrators (SageMaker, Docker, Kubernetes) that the service failed

**Why This Matters**: supervisord runs with `nodaemon` and does not exit on its own when a
program reaches FATAL — it keeps running with nothing serving, which an orchestrator cannot
detect (a "black hole"). The FATAL event listener makes the container **fail closed** so the
orchestrator can replace the host. Normal shutdown signals (e.g. SIGTERM from SageMaker/Docker)
are unaffected and still exit 0.

> **Important — what counts as a "restart failure".** A program only reaches
> FATAL after exhausting its start retries from the `BACKOFF` state, i.e. when
> each attempt exits **within `startsecs`** (default `1`). A process that stays
> up longer than `startsecs` and then crashes resets the backoff counter, goes
> `RUNNING → EXITED`, and (with `autorestart=true`) is respawned indefinitely —
> so FATAL never fires and the container does **not** fail closed. If your
> server can crash *after* a long model load (e.g. an LLM loading weights for
> tens of seconds), set `SUPERVISOR_PROGRAM__APP_STARTSECS` above the worst-case
> startup time so a post-load crash is still counted against the retry limit.
>
> **Scope.** The exit-code-1 behaviour is provided by the `standard-supervisor`
> entrypoint, which detects the listener-triggered supervisord shutdown. Running
> `supervisord` directly against a generated config still gets the FATAL
> listener (supervisord shuts down), but not the entrypoint's exit-1 mapping.
>
> **Which program triggers it.** The listener fails the container closed when
> **any** supervised program reaches FATAL, not only `app`. A program you add
> through `SUPERVISOR_PROGRAM__<NAME>_*` is included: if it exhausts its start
> retries the whole container exits 1. This is intentional for a serving
> container, where any supervised program failing to start means the container
> cannot do its job. There is currently no per-program opt-out; a program that
> is allowed to fail should set `autorestart=true` with a `startsecs` large
> enough that it never reaches FATAL.
>
> **Literal `%` in the launch command.** The launch command you pass is a
> literal argv. A `%` in it is preserved and delivered to the program verbatim
> (it is doubled internally so supervisord's own `%(...)s` expansion of
> `command=` collapses it back to a single `%`). As a consequence, a
> supervisord-style token such as `%(ENV_X)s` written into the **launch
> command** is passed through literally rather than expanded; use a
> `SUPERVISOR_PROGRAM__APP_ENVIRONMENT` override if you need supervisord
> expansion.


## Troubleshooting

### Common Errors

**"No command provided"**
```bash
# Fix: Provide a command after standard-supervisor
standard-supervisor vllm serve model --host 0.0.0.0 --port 8080
```

**"supervisord command not found"**
```bash
# Fix: Install supervisor (usually included with model-hosting-container-standards)
pip install supervisor
```

**Process keeps restarting**
```bash
# Note: Auto-recovery is enabled by default
# If you want to see the actual error without restarts, disable it:
export PROCESS_AUTO_RECOVERY=false
```

**Configuration not taking effect**
```bash
# Fix: Use recommended application-level variables first
# Recommended: PROCESS_MAX_START_RETRIES=5
# Advanced (specific program): SUPERVISOR_PROGRAM__APP_STARTRETRIES=5
```

## Framework-Specific Examples

### vLLM Examples
```bash
# Basic vLLM server
standard-supervisor vllm serve model --host 0.0.0.0 --port 8080

# vLLM with specific model and parameters
standard-supervisor vllm serve microsoft/DialoGPT-medium --host 0.0.0.0 --port 8080 --dtype auto --max-model-len 2048

# vLLM with OpenAI-compatible API
standard-supervisor python -m vllm.entrypoints.openai.api_server --model model --host 0.0.0.0 --port 8080
```

### TensorRT-LLM Examples
```bash
# TensorRT-LLM API server
standard-supervisor python -m tensorrt_llm.hlapi.llm_api --host 0.0.0.0 --port 8080

# TensorRT-LLM with custom model path
standard-supervisor python -m tensorrt_llm.hlapi.llm_api --model-dir /opt/model --host 0.0.0.0 --port 8080
```

### Custom Python Scripts
```bash
# Your custom ML serving script
standard-supervisor python my_model_server.py --port 8080

# FastAPI application
standard-supervisor uvicorn app:app --host 0.0.0.0 --port 8080

# Any other command
standard-supervisor ./my-custom-entrypoint.sh
```



## Key Files

- `scripts/standard_supervisor.py` - Main CLI entry point (`standard-supervisor` command)
- `scripts/generate_supervisor_config.py` - Configuration generator (used internally)
- `scripts/fatal_listener.py` - Supervisord event listener that fails the container closed on `PROCESS_STATE_FATAL`
- `../common/dependency_manager.py` - Pre-launch dependency installation logic

That's all you need! The supervisor system handles the rest automatically.
