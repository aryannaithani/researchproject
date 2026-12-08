"""CLI entrypoint for the Computer Vision Football Tracking Pipeline.

Supports invocation both from the repository root and from inside ``cv_pipeline/``:
    python -m cv_pipeline --help
    python cv_pipeline/main.py --help
    cd cv_pipeline && python main.py --help
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cv_pipeline.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
