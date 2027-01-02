"""Shared locations for independently maintained business assets."""
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_FACTS_ROOT = DEFAULT_DATA / "facts"
DEFAULT_HELP_ROOT = DEFAULT_DATA / "knowledge" / "help"
DEFAULT_POLICY_ROOT = DEFAULT_DATA / "knowledge" / "policy"
