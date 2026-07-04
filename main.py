"""Unified command-line entry point for step3.

Example:

    PYTHONPATH=step3/src python step3/main.py \
      --prompt "a woman wearing a silver puffer jacket and black pants"
"""

from __future__ import annotations

from clothedreamer_repro.main import main


if __name__ == "__main__":
    main()
