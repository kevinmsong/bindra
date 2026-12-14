"""Package gates reject corruption and reordered predictions."""
import pytest
from scripts.check_final_package import equal,validate_order,verify_record,evidence_files
from bindra.manuscript.artifacts import sha256


def test_prediction_order_gate_rejects_same_values_in_different_order():
    with pytest.raises(ValueError,match='order/identity'):
        validate_order([1,3,2],[1,2,3],'official test')
    with pytest.raises(ValueError,match='numeric disagreement'):
        equal([.1,.2],[.1,.21],'frozen predictions')


def test_package_hash_gate_detects_modified_or_missing_source(tmp_path):
    path=tmp_path/'source.csv';path.write_text('value\n1\n')
    record={'path':str(path),'sha256':sha256(path)}
    verify_record(record)
    path.write_text('value\n2\n')
    with pytest.raises(ValueError,match='changed evidence'):verify_record(record)
    path.unlink()
    with pytest.raises(ValueError,match='changed evidence'):verify_record(record)


def test_inventory_prunes_cache_payloads_and_mutable_ledgers(tmp_path):
    (tmp_path/'graph_cache').mkdir();(tmp_path/'graph_cache/best.pt').write_bytes(b'cache')
    (tmp_path/'evidence').mkdir();(tmp_path/'evidence/best.pt').write_bytes(b'checkpoint')
    (tmp_path/'status.json').write_text('{}')
    assert list(evidence_files(tmp_path))==[tmp_path/'evidence/best.pt']
