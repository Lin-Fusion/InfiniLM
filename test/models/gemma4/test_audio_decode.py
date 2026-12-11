"""Test real local media containers through the same decoder used by Gemma4Processor."""

import subprocess
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from infinilm.processors.gemma4_processor import _decode_local_audio


@pytest.mark.parametrize("format", ["wav", "flac", "ogg", "mp3"])
def test_local_audio(tmp_path, format):
    source = tmp_path / "source.wav"
    samples = np.sin(2 * np.pi * 440 * np.arange(24000) / 24000).astype("float32") * 0.2
    sf.write(source, np.column_stack((samples, samples)), 24000)
    encoded = tmp_path / ("audio." + format)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), str(encoded)], check=True
    )
    native = _decode_local_audio(encoded, 16000)
    with patch("soundfile.read", side_effect=RuntimeError("unsupported codec")):
        fallback = _decode_local_audio(encoded, 16000)
    for waveform in (native, fallback):
        assert waveform.dtype == np.float32 and waveform.ndim == 1
        assert abs(waveform.size - 16000) < 200
        assert np.isfinite(waveform).all()
        spectrum = np.abs(np.fft.rfft(waveform, n=16000))
        assert np.argmax(spectrum) == 440
    np.testing.assert_allclose(
        np.linalg.norm(native), np.linalg.norm(fallback), rtol=0.02
    )
