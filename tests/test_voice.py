"""Tests for the read-aloud (Piper) feature of tutor.py.

Run from the repository root:

    pytest -q

The heavy application dependencies are stubbed in conftest.py, so these
tests only need the standard library and pytest. The Piper API and aplay
are faked at their boundary: only the glue code of tutor.py is exercised.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tutor


class FakeVoice:
    """In-memory double of a loaded Piper voice."""

    def __init__(self):
        self.synthesized = []

    def synthesize_wav(self, text, wav_file):
        self.synthesized.append(text)
        # The real synthesize_wav sets the WAV format itself.
        wav_file.setframerate(22050)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)


class FakePiperApi:
    """Double of the PiperVoice API surface used by tutor.py."""

    def __init__(self):
        self.voice = FakeVoice()
        self.load_calls = []

    def load(self, model_path):
        self.load_calls.append(model_path)
        return self.voice


@pytest.fixture
def fake_piper(monkeypatch):
    """Patch tutor's PiperVoice with an in-memory fake."""
    fake = FakePiperApi()
    monkeypatch.setattr(tutor, "PiperVoice", fake)
    return fake


@pytest.fixture
def fake_aplay(monkeypatch):
    """Record aplay invocations instead of playing sound."""
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return commands


@pytest.fixture
def make_voice_files(tmp_path):
    """Return a factory writing a voice file and its config side by side."""

    def _make(name="voice.onnx"):
        voice_path = tmp_path / name
        voice_path.write_bytes(b"model")
        Path(f"{voice_path}.json").write_text("{}", encoding="utf-8")
        return voice_path

    return _make


# --- clean_text_for_speech ---


def test_clean_text_for_speech_plain_text_is_returned_unchanged():
    assert tutor.clean_text_for_speech("Hello there!") == "Hello there!"


def test_clean_text_for_speech_emphasis_markers_are_removed():
    text = "You are **doing great** and *improving* fast __indeed__."

    assert (
        tutor.clean_text_for_speech(text)
        == "You are doing great and improving fast indeed."
    )


def test_clean_text_for_speech_heading_hashes_are_removed():
    assert tutor.clean_text_for_speech("## Great job!") == "Great job!"


def test_clean_text_for_speech_list_bullets_are_removed():
    assert tutor.clean_text_for_speech("- one\n- two") == "one two"


def test_clean_text_for_speech_links_keep_only_the_visible_label():
    text = "See [the docs](https://example.com) for details."

    assert tutor.clean_text_for_speech(text) == "See the docs for details."


def test_clean_text_for_speech_snake_case_underscores_are_kept():
    assert tutor.clean_text_for_speech("The int32_bug fix") == "The int32_bug fix"


def test_clean_text_for_speech_line_breaks_become_single_spaces():
    assert tutor.clean_text_for_speech("One.\n\n  Two.") == "One. Two."


def test_clean_text_for_speech_markers_only_become_empty_string():
    assert tutor.clean_text_for_speech("**_**") == ""


# --- resolve_piper_voice ---


def test_resolve_piper_voice_no_option_returns_language_default_voice():
    voice_path = tutor.resolve_piper_voice(None, "/models/piper", "en")

    assert voice_path == Path("/models/piper") / tutor.DEFAULT_PIPER_VOICES["en"]


def test_resolve_piper_voice_file_name_is_resolved_in_piper_directory():
    voice_path = tutor.resolve_piper_voice(
        "fr_FR-upmc-medium.onnx", "/models/piper", "en"
    )

    assert voice_path == Path("/models/piper/fr_FR-upmc-medium.onnx")


def test_resolve_piper_voice_absolute_path_is_used_as_is(tmp_path):
    custom_voice = tmp_path / "custom.onnx"

    voice_path = tutor.resolve_piper_voice(str(custom_voice), "/models/piper", "en")

    assert voice_path == custom_voice


def test_default_piper_voices_cover_every_practice_language():
    assert set(tutor.DEFAULT_PIPER_VOICES) == set(tutor.LANGUAGE_MAP)


# --- PiperSpeaker.load ---


def test_load_missing_voice_files_raises_file_not_found_error(tmp_path):
    speaker = tutor.PiperSpeaker(tmp_path / "missing.onnx")

    with pytest.raises(FileNotFoundError, match="missing.onnx"):
        speaker.load()


def test_load_voice_without_config_file_raises_file_not_found_error(tmp_path):
    voice_path = tmp_path / "voice.onnx"
    voice_path.write_bytes(b"model")

    speaker = tutor.PiperSpeaker(voice_path)

    with pytest.raises(FileNotFoundError, match=r"voice\.onnx\.json"):
        speaker.load()


def test_load_second_call_loads_the_voice_only_once(make_voice_files, fake_piper):
    voice_path = make_voice_files()
    speaker = tutor.PiperSpeaker(voice_path)

    speaker.load()
    speaker.load()

    assert fake_piper.load_calls == [str(voice_path)]


# --- PiperSpeaker.speak ---


def test_speak_markdown_answer_is_cleaned_then_synthesized_and_played(
    make_voice_files, fake_piper, fake_aplay
):
    speaker = tutor.PiperSpeaker(make_voice_files())
    speaker.load()

    speaker.speak("That was **great**, see [the docs](https://example.com)!")

    assert fake_piper.voice.synthesized == ["That was great, see the docs!"]
    assert len(fake_aplay) == 1
    assert fake_aplay[0][:2] == ["aplay", "-q"]


def test_speak_temporary_wav_is_removed_after_playing(
    make_voice_files, fake_piper, fake_aplay
):
    speaker = tutor.PiperSpeaker(make_voice_files())
    speaker.load()

    speaker.speak("Hello!")

    played_path = Path(fake_aplay[0][-1])
    assert played_path.suffix == ".wav"
    assert not played_path.exists()


def test_speak_answer_with_markers_only_skips_synthesis(
    make_voice_files, fake_piper, fake_aplay
):
    speaker = tutor.PiperSpeaker(make_voice_files())
    speaker.load()

    speaker.speak("**_**")

    assert fake_piper.voice.synthesized == []
    assert fake_aplay == []


def test_speak_before_load_raises_runtime_error(tmp_path):
    speaker = tutor.PiperSpeaker(tmp_path / "voice.onnx")

    with pytest.raises(RuntimeError, match="not loaded"):
        speaker.speak("Hello!")


def test_speak_aplay_failure_raises_runtime_error(
    make_voice_files, fake_piper, monkeypatch
):
    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=1, stderr="device busy")

    monkeypatch.setattr(subprocess, "run", fake_run)

    speaker = tutor.PiperSpeaker(make_voice_files())
    speaker.load()

    with pytest.raises(RuntimeError, match="device busy"):
        speaker.speak("Hello!")


def test_speak_keyboard_interrupt_stops_reading_without_raising(
    make_voice_files, fake_piper, monkeypatch
):
    def fake_run(command, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", fake_run)

    speaker = tutor.PiperSpeaker(make_voice_files())
    speaker.load()

    speaker.speak("A long answer read out loud.")


# --- parse_args ---


def test_parse_args_voice_flag_enables_reading_out_loud(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tutor.py", "--voice"])

    args = tutor.parse_args()

    assert args.voice is True


def test_parse_args_no_option_voice_disabled_by_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tutor.py"])

    args = tutor.parse_args()

    assert args.voice is False


def test_parse_args_piper_voice_option_is_read(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["tutor.py", "--piper_voice", "fr_FR-upmc-medium.onnx"]
    )

    args = tutor.parse_args()

    assert args.piper_voice == "fr_FR-upmc-medium.onnx"
