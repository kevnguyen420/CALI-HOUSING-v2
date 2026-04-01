"""
tests/conftest.py
-----------------
Shared pytest configuration.

Adds src/ to sys.path so all test files can import from src/ without
needing to install the package or set PYTHONPATH manually.
"""

import sys
import os

# Make src/ importable from any test file
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
