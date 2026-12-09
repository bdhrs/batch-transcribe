# /// script
# requires-python = ">=3.11"
# dependencies = ["faster-whisper>=1.2.1", "av<17", "pyannote.audio==4.0.7", "torch", "torchaudio", "numpy"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Runs the real speaker engine on a 1-second silent wav. It needs the heavy packages, so pytest does not collect it."""
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import transcribe

with tempfile.TemporaryDirectory(prefix="batch-transcribe-") as tmp:
    wav = Path(tmp) / "silence.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)
    turns = transcribe.diarize(wav, None)
    assert turns == [], turns
    turns = transcribe.diarize(wav, 2)
    assert turns == [], turns
    print("contract ok: silent 1 s wav gives []")
