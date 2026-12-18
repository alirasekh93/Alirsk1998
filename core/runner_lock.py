"""Cross-platform single-instance lock for the local Paper runner."""
from __future__ import annotations

import os
from pathlib import Path


class RunnerAlreadyRunning(RuntimeError):
    pass


class RunnerLock:
    """Hold an OS advisory lock for the lifetime of the runner.

    The lock file may remain on disk after exit; the OS lock itself is released
    automatically if the process exits or crashes, so stale files are harmless.
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._handle = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open('a+', encoding='utf-8')
        try:
            if os.name == 'nt':
                import msvcrt
                self._handle.seek(0)
                # Ensure there is a byte to lock.
                if self._handle.read(1) == '':
                    self._handle.seek(0)
                    self._handle.write(' ')
                    self._handle.flush()
                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            self._handle.close()
            self._handle = None
            raise RunnerAlreadyRunning(
                f'Another Paper runner holds the lock: {self.path}. '
                'Stop the other runner before starting a second one.'
            ) from exc
        self._handle.seek(0)
        self._handle.truncate()
        self._handle.write(f'pid={os.getpid()}\n')
        self._handle.flush()
        return self

    def release(self):
        if self._handle is None:
            return
        try:
            if os.name == 'nt':
                import msvcrt
                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False
