"""Shared test context: make the repository root importable and hold the
graphs and parameters that Section 7 names.

This file holds no check, so unlike every test_c*.py it carries no rationale
paragraph (agent-spec.md Section 15)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PUBREPO_SRC = os.path.join(ROOT, 'pubrepo', 'src')
