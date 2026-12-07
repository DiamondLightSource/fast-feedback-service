"""Helpers shared between the entrypoints in this package."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from rich.logging import RichHandler

logger = logging.getLogger(__name__)


class ExecutableError(RuntimeError):
    """A compiled FFS executable cannot be used."""


class ExecutableNotFound(ExecutableError):
    """The executable is missing. A packaging or configuration fault."""


class DeviceProbeFailed(ExecutableError):
    """The executable runs but cannot enumerate GPU devices. A node fault."""


# spdlog level names that logging does not define, mapped to their
# logging equivalents; LOG_LEVEL is shared with the C++ stages
SPDLOG_LEVEL_NAMES = {"err": "ERROR", "trace": "DEBUG", "off": "CRITICAL"}


def setup_rich_logging(
    level: int | str | None = None, filename: str | None = None
) -> None:
    """
    Configure the root logger's level, console handler and log file.

    https://github.com/DiamondLightSource/python-workflows/blob/main/src/workflows/services/common_service.py

    Args:
        level:    Logging constant or level name. Defaults to the
                  LOG_LEVEL environment variable, then INFO.
        filename: Log file, written whether or not stdout is a terminal.
    """
    # Resolve a level name to its logging constant. An unknown name
    # falls back to INFO and is reported once the handlers exist
    level = level or os.getenv("LOG_LEVEL") or "INFO"
    unknown_level = None
    if isinstance(level, str):
        name = SPDLOG_LEVEL_NAMES.get(level.lower(), level.upper())
        loglevel = logging.getLevelNamesMapping().get(name)
        if loglevel is None:
            unknown_level, loglevel = level, logging.INFO
    else:
        loglevel = level

    rootLogger = logging.getLogger()
    rootLogger.setLevel(loglevel)

    # Replace console/file stream handlers while preserving any
    # non-stream handlers such as the workflows CallbackHandler.
    for handler in list(rootLogger.handlers):
        # We want to replace the streamhandlers
        if isinstance(handler, logging.StreamHandler):
            rootLogger.removeHandler(handler)
            handler.close()

    # Check if we're in a TTY (interactive) or not (k8s container)
    is_tty = sys.stdout.isatty()

    # For non-interactive, simple format: just the message
    not_tty_formatter = logging.Formatter("%(message)s")

    if is_tty:
        # Interactive mode: use RichHandler with formatting
        console = RichHandler(
            rich_tracebacks=True,
            show_time=True,
            show_level=True,
            show_path=False,
            log_time_format="[%Y-%m-%d %H:%M:%S]",
        )
        console.setLevel(loglevel)
        console.setFormatter(
            logging.Formatter("[PID:%(process)d] [%(filename)s:%(lineno)d] %(message)s")
        )
    else:
        # Container mode: simple output for Graylog
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(loglevel)
        console.setFormatter(not_tty_formatter)

    rootLogger.addHandler(console)

    if filename:
        file_handler = logging.FileHandler(
            filename,
            mode="w",
            encoding="utf-8",
        )
        file_handler.setLevel(loglevel)
        file_handler.setFormatter(not_tty_formatter)
        rootLogger.addHandler(file_handler)

    if unknown_level:
        logger.warning("Unknown log level %r, using INFO", unknown_level)


def find_executable(env_var: str, name: str, probe: bool = True) -> Path:
    """
    Find one of the compiled FFS executables and check that it runs.

    The environment variable takes precedence over PATH, so that a
    development build can be pointed at without reordering PATH.

    Args:
        env_var: Environment variable holding an explicit path
        name:    Executable name to fall back to searching PATH for
        probe:   Run the executable to enumerate GPU devices. Only the
                 CUDA executables accept --list-devices; the baseline
                 tools do not.

    Returns:
        Path: The path to the executable

    Raises:
        ExecutableNotFound: The executable is missing.
        DeviceProbeFailed: The executable ran but could not enumerate
            GPU devices.
    """
    path: str | Path | None = os.getenv(env_var)

    if not path:
        path = shutil.which(name)

    if not path or not Path(path).is_file():
        raise ExecutableNotFound(
            f"Could not find {name} executable. Please set the {env_var} environment variable."
        )

    path = Path(path)

    if probe:
        # Run this, to enumerate GPUs and check it works
        proc = subprocess.run([path, "--list-devices"], capture_output=True, text=True)
        if proc.returncode:
            detail = (
                proc.stderr.strip()
                or proc.stdout.strip()
                or f"exit code {proc.returncode}"
            )
            raise DeviceProbeFailed(
                f"{name} at {path} failed to enumerate devices: {detail}"
            )

    logger.info(f"Using {name}: {path}")

    return path
