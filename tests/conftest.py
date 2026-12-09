import os
import sys
from pathlib import Path

# TRANSCRIBE_DIR lets a changed copy of the script be tested without editing the original.
sys.path.insert(0, os.environ.get("TRANSCRIBE_DIR", str(Path(__file__).resolve().parent.parent)))
