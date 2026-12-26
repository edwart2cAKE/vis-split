# pyright: reportPrivateUsage=false, reportUnusedParameter=false
"""Tests for autosplitter.capture.frame_source.

RawPipeReader is exercised purely through synthetic byte streams so partial-
read assembly needs no ffmpeg. The integration tests run a real decode over a
committed tiny MPEG-TS fixture and are skipped when ffmpeg is absent.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, override

import numpy as np
import pytest

from autosplitter.capture import MpegTsFrameSource, RawPipeReader

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

FIXTURES = Path(__file__).parent / "fixtures"
TS_FIXTURE = FIXTURES / "testsrc_64x64.ts"

WIDTH = 4
HEIGHT = 3


def solid_frames(count: int, width: int = WIDTH, height: int = HEIGHT) -> bytes:
    payload = bytearray()
    for index in range(count):
        frame = np.full((height, width, 3), index * 16 % 256, dtype=np.uint8)
        payload.extend(frame.tobytes())
    return bytes(payload)


class Trickle(io.BytesIO):
    """BytesIO that accepts at most 3 bytes per readinto call."""

    @override
    def readinto(self, b: WriteableBuffer, /) -> int:
        return super().readinto(memoryview(b)[:3])


class TestRawPipeReader:
    def test_reads_exact_frames_from_contiguous_stream(self) -> None:
        reader = RawPipeReader(WIDTH, HEIGHT, io.BytesIO(solid_frames(3)))

        first = reader.read_frame()
        assert first is not None
        assert first.shape == (HEIGHT, WIDTH, 3)
        assert first.dtype == np.uint8
        assert np.array_equal(first, np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))

        second = reader.read_frame()
        assert second is not None
        assert np.array_equal(second, np.full((HEIGHT, WIDTH, 3), 16, dtype=np.uint8))

        assert reader.read_frame() is not None

    def test_partial_reads_are_assembled_into_whole_frames(self) -> None:
        reader = RawPipeReader(WIDTH, HEIGHT, Trickle(solid_frames(4)))

        first = reader.read_frame()
        assert first is not None
        assert np.array_equal(first, np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))

        second = reader.read_frame()
        assert second is not None
        assert np.array_equal(second, np.full((HEIGHT, WIDTH, 3), 16, dtype=np.uint8))

    def test_frames_reuse_one_preallocated_buffer(self) -> None:
        """Contract pin: consecutive frames share storage — copy to retain."""
        reader = RawPipeReader(WIDTH, HEIGHT, io.BytesIO(solid_frames(2)))

        first = reader.read_frame()
        second = reader.read_frame()

        assert first is not None and second is not None
        assert first is second

    def test_clean_eof_returns_none(self) -> None:
        reader = RawPipeReader(WIDTH, HEIGHT, io.BytesIO(solid_frames(1)))

        assert reader.read_frame() is not None
        assert reader.read_frame() is None

    def test_truncated_final_frame_returns_none(self) -> None:
        payload = solid_frames(2)
        truncated = payload[: len(payload) - 7]
        reader = RawPipeReader(WIDTH, HEIGHT, io.BytesIO(truncated))

        assert reader.read_frame() is not None
        assert reader.read_frame() is None


class TestMpegTsFrameSource:
    def test_missing_binary_raises_at_construction(self) -> None:
        with pytest.raises(RuntimeError, match="not found on PATH"):
            MpegTsFrameSource(
                "udp://127.0.0.1:9733", WIDTH, HEIGHT, ffmpeg_bin="no-such-ffmpeg"
            )

    def test_spawn_command_shape(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Locks the ffmpeg invocation: input flags before -i, raw BGR24 out."""
        captured: list[list[str]] = []
        captured_kwargs: list[dict[str, object]] = []

        class FakeProc:
            stdout: object | None = None

            def kill(self) -> None:
                return None

        def fake_popen(cmd: list[str], **kwargs: object) -> FakeProc:
            captured.append(list(cmd))
            captured_kwargs.append(kwargs)
            return FakeProc()

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        url = "udp://127.0.0.1:9733"
        source = MpegTsFrameSource(url, 1920, 1080)
        assert source.read() is None

        (cmd,) = captured
        (popen_kwargs,) = captured_kwargs
        assert popen_kwargs == {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        i_index = cmd.index("-i")
        assert cmd[i_index + 1] == url
        for expected in (
            "-nostdin",
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
            "-fflags",
            "+nobuffer+discardcorrupt",
            "-flags",
            "low_delay",
            "-err_detect",
            "ignore_err",
        ):
            assert expected in cmd[1:i_index]
        assert cmd[i_index + 2 : i_index + 4] == ["-fps_mode", "passthrough"]
        assert cmd[i_index + 4 :] == ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_decodes_fixture_to_bgr_frames(self) -> None:
        """Frames arrive as (64, 64, 3) uint8 and are not all identical.

        Content is hashed per read because the reader reuses its buffer.
        """
        source = MpegTsFrameSource(str(TS_FIXTURE), 64, 64)

        try:
            count = 0
            distinct = 0
            first: bytes | None = None
            shapes_ok = True
            for _ in range(64):
                frame = source.read()
                if frame is None:
                    break
                count += 1
                shapes_ok &= frame.shape == (64, 64, 3) and frame.dtype == np.uint8
                data = frame.tobytes()
                if first is None:
                    first = data
                elif data != first:
                    distinct += 1

            assert count >= 20
            assert shapes_ok
            assert distinct > 0
        finally:
            source.close()

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_file_source_stops_after_eof_without_replaying(self) -> None:
        source = MpegTsFrameSource(str(TS_FIXTURE), 64, 64)

        try:
            while source.read() is not None:
                pass

            for _ in range(5):
                assert source.read() is None
        finally:
            source.close()

    def test_nonblocking_backoff_does_not_block(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After a spawn failure, subsequent reads return None without sleeping."""
        def fake_popen(cmd: list[str], **kwargs: object) -> object:
            raise OSError("no process")

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        source = MpegTsFrameSource("udp://127.0.0.1:9733", WIDTH, HEIGHT)

        t0 = time.monotonic()
        for _ in range(4):
            source.read()
        elapsed = time.monotonic() - t0

        assert elapsed < 0.5

    @pytest.mark.parametrize("scheme", ["udp", "tcp", "srt"])
    def test_network_schemes_are_live(
        self, monkeypatch: pytest.MonkeyPatch, scheme: str
    ) -> None:
        """Network URLs reconnect with backoff instead of ending after EOF."""
        spawns: list[int] = []

        def fake_popen(_cmd: list[str], **_kwargs: object) -> object:
            spawns.append(1)
            raise OSError("no process")

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        source = MpegTsFrameSource(f"{scheme}://127.0.0.1:9733", WIDTH, HEIGHT)

        assert source.read() is None
        assert source.read() is None
        assert not source.exhausted
        assert len(spawns) == 1

    def test_file_location_is_not_live(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A file location has no reconnect backoff: every read retries the spawn."""
        spawns: list[int] = []

        def fake_popen(_cmd: list[str], **_kwargs: object) -> object:
            spawns.append(1)
            raise OSError("no process")

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        source = MpegTsFrameSource("clip.ts", WIDTH, HEIGHT)

        assert source.read() is None
        assert source.read() is None
        assert len(spawns) == 2

    def test_spawn_failure_sets_next_spawn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After a failed spawn, _next_spawn is set so no re-attempt is made immediately."""
        def fake_popen(cmd: list[str], **kwargs: object) -> object:
            raise OSError("no process")

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        source = MpegTsFrameSource("udp://127.0.0.1:9733", WIDTH, HEIGHT)

        assert source.read() is None
        assert source._backoff >= 0.5
        assert source._next_spawn > time.monotonic()

    def test_successful_frame_resets_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A successful frame read resets the backoff counter."""
        import select as select_mod

        class FakeStream:
            def __init__(self) -> None:
                self._buf: bytes = solid_frames(2, WIDTH, HEIGHT)
                self._pos: int = 0

            def fileno(self) -> int:
                return 5

            def readinto(self, b: memoryview, /) -> int:
                chunk = self._buf[self._pos : self._pos + len(b)]
                self._pos += len(chunk)
                return len(chunk)

        class FakeProc:
            stdout: FakeStream = FakeStream()

            def kill(self) -> None:
                pass

        def fake_popen(cmd: list[str], **kwargs: object) -> FakeProc:
            return FakeProc()

        def fake_select(rlist: object, wlist: object, xlist: object, timeout: float = 0.0) -> tuple[list[int], list[int], list[int]]:
            return ([1], [], [])

        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        monkeypatch.setattr(select_mod, "select", fake_select)

        source = MpegTsFrameSource("udp://127.0.0.1:9733", WIDTH, HEIGHT)

        frame = source.read()
        assert frame is not None
        assert source._backoff == 0.0


class TestStallWatchdog:
    """The 2 s no-data watchdog must not kill an SRT listener awaiting its peer."""

    @staticmethod
    def _silent_source(
        monkeypatch: pytest.MonkeyPatch, url: str
    ) -> tuple[MpegTsFrameSource, list[str]]:
        import select as select_mod

        events: list[str] = []

        class FakeStream:
            def fileno(self) -> int:
                return 5

            def readinto(self, _b: memoryview, /) -> int:
                return 0

            def close(self) -> None:
                return None

        class FakeProc:
            stdout: FakeStream = FakeStream()
            stderr: object | None = None

            def terminate(self) -> None:
                events.append("terminate")

            def wait(self, *_args: object, **_kwargs: object) -> int:
                return 0

            def kill(self) -> None:
                events.append("kill")

        def fake_select(
            _rlist: object, _wlist: object, _xlist: object, _timeout: float = 0.0
        ) -> tuple[list[int], list[int], list[int]]:
            return ([], [], [])

        def fake_popen(_cmd: list[str], **_kwargs: object) -> FakeProc:
            return FakeProc()

        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        monkeypatch.setattr(select_mod, "select", fake_select)
        return MpegTsFrameSource(url, WIDTH, HEIGHT), events

    def test_srt_listener_survives_silence_before_first_frame(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, events = self._silent_source(
            monkeypatch, "srt://127.0.0.1:9733?mode=listener"
        )

        assert source.read() is None
        assert source.read() is None

        assert events == []

    def test_udp_stall_still_tears_down(self, monkeypatch: pytest.MonkeyPatch) -> None:
        source, events = self._silent_source(monkeypatch, "udp://127.0.0.1:9733")

        assert source.read() is None

        assert events == ["terminate"]

    def test_srt_caller_stall_still_tears_down(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, events = self._silent_source(monkeypatch, "srt://127.0.0.1:9733")

        assert source.read() is None

        assert events == ["terminate"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_recording_creates_missing_folder(tmp_path: Path) -> None:
    record = tmp_path / "new" / "deeper" / "run.mkv"
    source = MpegTsFrameSource(str(TS_FIXTURE), 64, 64, record_path=str(record))
    try:
        assert source.read() is not None
        while source.read() is not None:
            pass
    finally:
        source.close()
    assert record.stat().st_size > 0
