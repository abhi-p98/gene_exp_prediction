#!/usr/bin/env python3
"""Deprecated entrypoint — E-S extraction now uses the batch_first ESEncoder.

Redirects to ``extract_es_embeddings.py``. Prefer calling that script (or the
``mixhic`` extraction stage) directly.
"""

from __future__ import annotations

import sys

from extraction.mixhic.extract_es_embeddings import main


if __name__ == "__main__":
    # Preserve prior CLI habit: if no --encoder-id, extract all encoders.
    argv = list(sys.argv[1:])
    if "--encoder-id" not in argv and "--all-encoders" not in argv:
        argv = ["--all-encoders", "--species", "both", *argv]
    main(argv)
