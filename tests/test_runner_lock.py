import pytest
from core.runner_lock import RunnerAlreadyRunning, RunnerLock


def test_runner_lock_rejects_second_instance_and_releases(tmp_path):
    path = tmp_path / 'runner.lock'
    first = RunnerLock(path).acquire()
    try:
        with pytest.raises(RunnerAlreadyRunning):
            RunnerLock(path).acquire()
    finally:
        first.release()
    second = RunnerLock(path).acquire()
    second.release()


def test_runner_lock_context_manager_releases_on_exception(tmp_path):
    path = tmp_path / 'runner.lock'
    with pytest.raises(ValueError):
        with RunnerLock(path):
            raise ValueError('stop')
    with RunnerLock(path):
        pass
