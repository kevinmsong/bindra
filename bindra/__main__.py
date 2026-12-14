"""Support ``python -m bindra`` alongside the installed console script."""
from bindra.cli.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
