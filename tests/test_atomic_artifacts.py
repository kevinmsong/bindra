import json
import pytest
from bindra.manuscript import artifacts

def test_onedrive_replacement_lock_is_retried_without_changing_payload(tmp_path,monkeypatch):
    original=artifacts.os.replace;calls=[]
    def sharing_lock(source,destination):
        calls.append((source,destination))
        if len(calls)<3:
            exc=PermissionError('temporary sharing lock');exc.winerror=5;raise exc
        return original(source,destination)
    monkeypatch.setattr(artifacts.os,'replace',sharing_lock);monkeypatch.setattr(artifacts.time,'sleep',lambda _:None)
    path=tmp_path/'state.json';artifacts.write_json(path,{'epoch':2})
    assert len(calls)==3 and json.loads(path.read_text())=={'epoch':2}
    assert not path.with_suffix('.json.tmp').exists()


def test_flush_failure_keeps_previous_valid_artifact(tmp_path,monkeypatch):
    path=tmp_path/'state.json';path.write_text('{"epoch": 4}')
    def fail_flush(_):raise OSError('simulated disk flush failure')
    monkeypatch.setattr(artifacts.os,'fsync',fail_flush)
    with pytest.raises(OSError,match='disk flush failure'):
        artifacts.write_json(path,{'epoch':5})
    assert json.loads(path.read_text())=={'epoch':4}
    assert json.loads(path.with_suffix('.json.tmp').read_text())=={'epoch':5}
