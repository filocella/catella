# bench.py

import re

import callers


def has_env(env):
    """Return whether conda env `env` exists and has samtools."""
    try:
        callers.run_in_env(env, ["samtools", "--version"])
    except (RuntimeError, FileNotFoundError):
        return False
    return True


def pdf_pages(path):
    """Count the pages of a PDF file."""
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", path.read_bytes()))
