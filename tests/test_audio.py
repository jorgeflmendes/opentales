import numpy as np

from opentales.audio import (
    apply_gain_automation,
    apply_lfo_gain,
    apply_reverb,
    fit_music_to_slot,
    insert_silences,
    loop_with_crossfade,
    pan_stereo,
    region_duck_envelope,
    voice_duck_envelope,
)
from opentales.mixer import _prepare_bgm


def test_ducking_reduces_music_during_voice():
    sr = 1000
    voice = np.zeros((2000, 2), dtype=np.float32)
    voice[500:1000] = 0.5
    envelope = voice_duck_envelope(voice, sr, -40, -12, 10, 100)
    assert envelope[800] < 0.4
    assert envelope[0] == 1
    assert envelope[-1] > envelope[1000]


def test_region_ducking_is_stable_inside_spoken_phrase():
    envelope = region_duck_envelope(
        samples=3000,
        sample_rate=1000,
        regions=[(1.0, 2.0)],
        reduction_db=-8,
        attack_ms=200,
        release_ms=500,
    )

    assert np.allclose(envelope[1000:2000], envelope[1000])
    assert envelope[750] == 1
    assert envelope[900] < 1
    assert envelope[2200] > envelope[2000]


def test_loop_has_requested_length():
    source = np.ones((100, 2), dtype=np.float32)
    assert loop_with_crossfade(source, 350, 10).shape == (350, 2)


def test_loop_with_crossfade_exact_length_is_noop():
    source = np.arange(20, dtype=np.float32).reshape(10, 2)

    output = loop_with_crossfade(source, len(source), 3)

    np.testing.assert_array_equal(output, source)


def test_fit_music_to_slot_preserves_exact_length_and_source_tail():
    source = np.column_stack(
        (
            np.linspace(0.0, 1.0, 100, dtype=np.float32),
            np.linspace(1.0, 0.0, 100, dtype=np.float32),
        )
    )

    output = fit_music_to_slot(
        source,
        60,
        loop_crossfade=10,
        end_tail=20,
        end_crossfade=6,
    )

    assert output.shape == (60, 2)
    np.testing.assert_allclose(output[-10:], source[-10:], atol=1e-6)


def test_fit_music_to_slot_loops_short_source_but_resolves_to_tail():
    source = np.zeros((20, 2), dtype=np.float32)
    source[:5] = 1.0
    source[-5:] = 0.25

    output = fit_music_to_slot(
        source,
        55,
        loop_crossfade=4,
        end_tail=10,
        end_crossfade=4,
    )

    assert output.shape == (55, 2)
    np.testing.assert_allclose(output[-5:], source[-5:], atol=1e-6)


def test_pan_extremes():
    source = np.ones((10, 2), dtype=np.float32)
    left = pan_stereo(source, -1)
    assert np.allclose(left[:, 1], 0, atol=1e-6)


def test_insert_silences_preserves_audio_around_editorial_gap():
    source = np.arange(20, dtype=np.float32).reshape(10, 2)
    output = insert_silences(source, 10, [(0.4, 300)])
    assert output.shape == (13, 2)
    assert np.array_equal(output[:4], source[:4])
    assert np.all(output[4:7] == 0)
    assert np.array_equal(output[7:], source[4:])


def test_insert_silences_at_end_appends_without_truncating_audio():
    source = np.arange(20, dtype=np.float32).reshape(10, 2)

    output = insert_silences(source, 10, [(1.0, 300)])

    assert output.shape == (13, 2)
    np.testing.assert_array_equal(output[:10], source)
    assert np.all(output[10:] == 0)


def test_insert_silences_microfades_splice_edges_without_changing_duration():
    source = np.ones((20, 2), dtype=np.float32)

    output = insert_silences(source, 10, [(1.0, 500)], microfade_ms=200)

    assert output.shape == (25, 2)
    assert output[8, 0] > output[9, 0]
    assert np.all(output[10:15] == 0)
    assert output[15, 0] < output[16, 0]
    np.testing.assert_allclose(output[-1], 1.0)


def test_mono_bgm_is_not_turned_into_phasey_pseudo_stereo():
    sample_rate = 48_000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    mono = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    audio = np.column_stack((mono, mono))

    processed = _prepare_bgm(
        audio,
        sample_rate,
        highpass_hz=32,
        bass_cut_db=-2,
        presence_db=1.2,
        brightness=0.25,
        width=1.3,
        maximum_side_db=-6,
    )

    np.testing.assert_allclose(processed[:, 0], processed[:, 1], atol=1e-6)


def test_bgm_side_is_limited_for_mono_compatibility():
    sample_rate = 48_000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    mid = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    side = np.sin(2 * np.pi * 440 * time).astype(np.float32) * 2
    audio = np.column_stack((mid + side, mid - side))

    processed = _prepare_bgm(
        audio,
        sample_rate,
        highpass_hz=32,
        bass_cut_db=0,
        presence_db=0,
        brightness=0.25,
        width=1.3,
        maximum_side_db=-6,
    )
    output_mid = (processed[:, 0] + processed[:, 1]) * 0.5
    output_side = (processed[:, 0] - processed[:, 1]) * 0.5
    ratio_db = 20 * np.log10(np.sqrt(np.mean(output_side**2)) / np.sqrt(np.mean(output_mid**2)))

    assert ratio_db <= -5.99


def test_apply_lfo_gain_sine_modulates_amplitude_correctly():
    sample_rate = 1000
    duration_s = 1.0
    samples = int(sample_rate * duration_s)
    audio = np.ones((samples, 2), dtype=np.float32)

    output = apply_lfo_gain(audio, sample_rate, freq=2.0, depth=0.5, lfo_type="sine")

    assert np.isclose(np.max(output), 1.0, atol=1e-3)
    assert np.isclose(np.min(output), 0.5, atol=1e-3)


def test_apply_lfo_gain_returns_original_if_no_depth():
    sample_rate = 1000
    audio = np.ones((100, 2), dtype=np.float32)

    output = apply_lfo_gain(audio, sample_rate, freq=2.0, depth=0.0, lfo_type="sine")
    np.testing.assert_array_equal(output, audio)


def test_gain_automation_reaches_target_and_holds() -> None:
    audio = np.ones((2000, 2), dtype=np.float32)

    output = apply_gain_automation(audio, 1000, start_db=-20, end_db=-14, duration_s=1.0)

    assert np.isclose(output[0, 0], 1.0)
    assert np.isclose(output[999, 0], 10 ** (6 / 20), rtol=1e-3)
    assert np.isclose(output[-1, 0], 10 ** (6 / 20), rtol=1e-3)


def test_reverb_adds_delayed_energy_without_changing_duration() -> None:
    audio = np.zeros((1000, 2), dtype=np.float32)
    audio[0] = 1.0

    output = apply_reverb(audio, sample_rate=1000, amount=0.8)

    assert output.shape == audio.shape
    assert output[29, 0] > 0
    assert np.isfinite(output).all()
