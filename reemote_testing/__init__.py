"""Fixture testing harness for reemote."""

from .facts import make_fact_tests
from .operations import make_operation_tests

__all__ = ["make_fact_tests", "make_operation_tests"]
