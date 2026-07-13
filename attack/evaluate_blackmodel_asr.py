#!/usr/bin/env python3
"""Closed-source transfer entry point.

This wrapper uses the same role-based OpenAI-compatible configuration as
``evaluate_asr.py``. Set TARGET_* to the closed-source model endpoint and set
ATTACKER_* / JUDGE_* to the helper models.
"""

from __future__ import annotations

from evaluate_asr import main


if __name__ == "__main__":
    main()
