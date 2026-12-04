from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from app.api import routes
from app.file_storage.local import LocalFileStorage


@pytest.fixture
def storage_probe(monkeypatch, tmp_path):
    storage = LocalFileStorage(tmp_path)
    monkeypatch.setattr(routes, "get_file_storage", lambda: storage)
    monkeypatch.setattr(routes.db, "connection", lambda: nullcontext(
        SimpleNamespace(execute=lambda _query: None)
    ))
    monkeypatch.setattr("redis.Redis.from_url", lambda *_a, **_k: SimpleNamespace(
        ping=lambda: True
    ))
    return storage


def test_overlapping_readiness_probes_use_independent_keys(monkeypatch, storage_probe):
    gate = Barrier(2, timeout=5)
    write = storage_probe.put_bytes

    def overlap(key, data):
        write(key, data)
        gate.wait()
        assert len(list((storage_probe.root / ".health").glob("ready-*"))) == 2
        gate.wait()

    monkeypatch.setattr(storage_probe, "put_bytes", overlap)
    with ThreadPoolExecutor(max_workers=2) as executor:
        probes = [executor.submit(routes.health) for _ in range(2)]
        assert [probe.result().status_code for probe in probes] == [200, 200]
    assert not list((storage_probe.root / ".health").iterdir())


def test_failed_readiness_write_still_removes_its_probe(monkeypatch, storage_probe):
    write = storage_probe.put_bytes

    def fail_after_write(key, data):
        write(key, data)
        raise OSError("simulated storage failure")

    monkeypatch.setattr(storage_probe, "put_bytes", fail_after_write)
    assert routes.health().status_code == 503
    assert not list((storage_probe.root / ".health").iterdir())


def test_same_destination_writers_do_not_share_atomic_temp_files(monkeypatch, tmp_path):
    storage = LocalFileStorage(tmp_path)
    gate = Barrier(2, timeout=5)
    rename_lock = Lock()
    replace = Path.replace

    def overlap(path, destination):
        gate.wait()
        assert len(list(tmp_path.glob("*.tmp"))) == 2
        gate.wait()
        # Windows can reject simultaneous renames to the same destination.
        with rename_lock:
            return replace(path, destination)

    monkeypatch.setattr(Path, "replace", overlap)
    with ThreadPoolExecutor(max_workers=2) as executor:
        writes = [executor.submit(storage.put_json, "record.json", value)
                  for value in ("alpha", "beta")]
        for completion in writes:
            completion.result()
    assert storage.read_json("record.json") in {"alpha", "beta"}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_cleans_up_temp_file_after_failed_replace(monkeypatch, tmp_path):
    storage = LocalFileStorage(tmp_path)
    storage.put_bytes("record", b"original")

    def fail(_source, _destination):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="simulated rename failure"):
        storage.put_bytes("record", b"new")
    assert (tmp_path / "record").read_bytes() == b"original"
    assert not list(tmp_path.glob("*.tmp"))
