from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    package_dir = Path(__file__).resolve().parent
    parent_dir = package_dir.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))
    from fppo.walk_forward_evaluation import main as evaluation_main

    evaluation_main()


if __name__ == "__main__":
    main()
