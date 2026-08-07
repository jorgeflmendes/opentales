import numpy as np

from opentales.audio import apply_lfo_gain


def test_triangle_lfo_modulates_audio() -> None:
    audio = np.ones((1000, 2), dtype=np.float32)
    output = apply_lfo_gain(audio, sample_rate=1000, freq=2.0, depth=0.8, lfo_type="triangle")

    assert output.shape == audio.shape
    assert np.min(output) < 0.3
    assert np.max(output) > 0.95
