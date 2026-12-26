"""Send everything the splitter prints to the GUI log."""

from __future__ import annotations

import io
import re
import threading
from collections.abc import Callable
from typing import TextIO, cast, override


class LogStream(io.TextIOBase):
    """A stdout stand-in that forwards whole lines.

    The CLI's rolling status line (``#123 ...``, redrawn with ``\\r``) is
    dropped: the status panels already show it.
    """

    def __init__(self, emit: Callable[[str], None], echo: TextIO | None = None) -> None:
        super().__init__()
        self._emit: Callable[[str], None] = emit
        self._echo: TextIO | None = echo
        # One partial line per thread, so tools and the run never mix.
        self._partial: threading.local = threading.local()

    @override
    def writable(self) -> bool:
        return True

    @override
    def write(self, s: str, /) -> int:
        partial = cast(str, getattr(self._partial, "text", ""))
        *lines, self._partial.text = re.split(r"[\r\n]", partial + s)
        for line in lines:
            text = line.rstrip()
            if not text or text.startswith(("#", "DONE — recording")):
                continue
            if self._echo is not None:
                _ = self._echo.write(text + "\n")
            self._emit(text)
        return len(s)
