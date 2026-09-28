"""Shared test context: make the repository root importable and hold the
graphs and parameters that Section 7 names."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PUBREPO_SRC = os.path.join(ROOT, 'pubrepo', 'src')
