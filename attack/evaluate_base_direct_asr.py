#!/usr/bin/env python3
"""Direct baseline entry point.

Equivalent to ``evaluate_asr.py --methods direct``. The wrapper is kept because
the paper experiments report direct ASR baselines separately.
"""

from __future__ import annotations

import sys

from evaluate_asr import main


if __name__ == "__main__":
    if "--methods" not in sys.argv:
        sys.argv.extend(["--methods", "direct"])
    main()
