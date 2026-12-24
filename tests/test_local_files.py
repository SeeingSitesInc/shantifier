"""Shantifying a local WAV or MP3 file directly (no YouTube)."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from conftest import needs_fluidsynth

from shantifier import pipeline
from shantifier.download import content_id, fetch_audio, normalize_source
from shantifier.pipeline import PipelineOptions, run_pipeline
from shantifier.separate import stems_from_dir

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _fake_separate(demo):
    calls = []

    def separate(mix_wav, out_dir, model_name="htdemucs", device=None):
        calls.append(mix_wav)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("vocals", "accompaniment"):
            shutil.copy(demo / "stems" / f"{name}.wav", out_dir / f"{name}.wav")
        return {"vocals": out_dir / "vocals.wav", "accompaniment": out_dir / "accompaniment.wav"}

    return separate, calls


@needs_fluidsynth
@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp3", "wav"])
def test_local_file_end_to_end(demo_song, tmp_path, monkeypatch, ext):
    song = tmp_path / "music" / f"Harbour Lights.{ext}"
    song.parent.mkdir()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(demo_song / "song.wav"), str(song)], check=True)
    separate, calls = _fake_separate(demo_song)
    monkeypatch.setattr(pipeline, "separate", separate)
    monkeypatch.chdir(tmp_path)

    out = run_pipeline(PipelineOptions(source=str(song), lyrics_file=demo_song / "lyrics.lrc", mp3=False,
                                       work_dir=tmp_path / "work"))  # fmt: skip
    assert out.name == "Harbour-Lights-shanty.wav" and out.exists()
    src, sr = sf.read(tmp_path / "work" / "Harbour-Lights" / "source.wav")
    assert sr == 44100 and src.shape[1] == 2 and abs(len(src) / sr - sf.info(demo_song / "song.wav").duration) < 0.2
    assert (tmp_path / "Harbour-Lights-shanty-lyrics.txt").read_text().upper().startswith("HARBOUR LIGHTS (SHANTY)")

    # Same file again: everything comes from the cache.
    run_pipeline(PipelineOptions(source=str(song), lyrics_file=demo_song / "lyrics.lrc", mp3=False, work_dir=tmp_path / "work"))
    assert len(calls) == 1

    # A different recording under the same name is noticed by its contents.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(demo_song / "song.wav"), "-af", "volume=0.5", str(song)], check=True)
    run_pipeline(PipelineOptions(source=str(song), lyrics_file=demo_song / "lyrics.lrc", mp3=False, work_dir=tmp_path / "work"))
    assert len(calls) == 2


@needs_fluidsynth
@needs_ffmpeg
def test_a_stopped_run_does_not_lend_its_stems_to_the_next_song(demo_song, tmp_path, monkeypatch):
    """Song B under song A's name, stopped during separation, then run again: B's stems, not A's."""
    song = tmp_path / "song.wav"
    separate, calls = _fake_separate(demo_song)
    opts = {"source": str(song), "lyrics_file": demo_song / "lyrics.lrc", "mp3": False, "work_dir": tmp_path / "work"}
    monkeypatch.chdir(tmp_path)

    def stopped(*a, **k):
        raise KeyboardInterrupt

    shutil.copy(demo_song / "song.wav", song)
    monkeypatch.setattr(pipeline, "separate", separate)
    run_pipeline(PipelineOptions(**opts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(demo_song / "song.wav"), "-af", "volume=0.5", str(song)], check=True)
    monkeypatch.setattr(pipeline, "separate", stopped)
    with pytest.raises(KeyboardInterrupt):
        run_pipeline(PipelineOptions(**opts))
    monkeypatch.setattr(pipeline, "separate", separate)
    run_pipeline(PipelineOptions(**opts))
    assert len(calls) == 2


@pytest.mark.parametrize("song,out", [("song.wav", "song.wav"), ("song.mp3", "song.wav")])
def test_the_song_itself_is_never_the_output(tmp_path, song, out):
    (tmp_path / song).write_bytes(b"my song")
    with pytest.raises(ValueError, match="would replace the song itself"):
        run_pipeline(PipelineOptions(source=str(tmp_path / song), output=tmp_path / out, work_dir=tmp_path / "work"))
    assert (tmp_path / song).read_bytes() == b"my song"


def test_separate_stems_are_mixed_outside_the_users_folder(tmp_path):
    stems = tmp_path / "stems"
    stems.mkdir()
    for name in ("vocals", "drums", "bass"):
        sf.write(stems / f"{name}.wav", np.full((1000, 2), 0.1), 44100)
    got = stems_from_dir(stems, tmp_path)
    assert got["accompaniment"] == tmp_path / "accompaniment.wav"
    assert sf.read(got["accompaniment"])[0].max() == pytest.approx(0.2, abs=0.001)
    assert sorted(f.name for f in stems.iterdir()) == ["bass.wav", "drums.wav", "vocals.wav"]


@needs_ffmpeg
def test_unreadable_file_gets_a_clear_error(tmp_path):
    bad = tmp_path / "notes.mp3"
    bad.write_text("this is not audio")
    with pytest.raises(RuntimeError, match="Couldn't read notes.mp3 as audio"):
        fetch_audio(str(bad), tmp_path / "out.wav")
    with pytest.raises(FileNotFoundError):
        fetch_audio(str(tmp_path / "missing.wav"), tmp_path / "out.wav")
    with pytest.raises(IsADirectoryError, match="stems-dir"):
        fetch_audio(str(tmp_path), tmp_path / "out.wav")


def test_source_helpers(tmp_path):
    assert normalize_source("youtube.com/watch?v=abcdefghijk") == "https://youtube.com/watch?v=abcdefghijk"
    assert normalize_source("www.youtu.be/abcdefghijk") == "https://www.youtu.be/abcdefghijk"
    assert normalize_source("song.mp3") == "song.mp3"
    a = tmp_path / "a.wav"
    a.write_bytes(b"one")
    first = content_id(a)
    a.write_bytes(b"two")
    assert content_id(a) != first
