import json
from pathlib import Path
import threading
from urllib.request import urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer

import pytest

from bindra.manuscript import final_study,publication_dashboard as dashboard


def test_copy_input_rejects_mutation_without_overwriting_evidence(tmp_path):
    src=tmp_path/'source';src.write_bytes(b'frozen')
    dst=tmp_path/'copy';rows=[]
    final_study.copy_input(src,dst,rows)
    src.write_bytes(b'changed')
    with pytest.raises(ValueError,match='input changed'):final_study.copy_input(src,dst,rows)
    assert dst.read_bytes()==b'frozen'


def test_execution_resume_rejects_different_code_identity(tmp_path):
    final_study.freeze_execution(tmp_path)
    path=tmp_path/'execution_identity.json';data=json.loads(path.read_text())
    assert any('final_features.py' in key for key in data['implementation_sha256'])
    final_study.freeze_execution(tmp_path)
    data['implementation_sha256']['invented']='changed';path.write_text(json.dumps(data))
    with pytest.raises(ValueError):final_study.freeze_execution(tmp_path)


def test_new_dashboard_is_read_only_and_blocks_checkpoint_or_traversal(tmp_path):
    (tmp_path/'example.pdf').write_bytes(b'%PDF-test')
    (tmp_path/'best.pt').write_bytes(b'weights')
    server=ThreadingHTTPServer(('127.0.0.1',0),dashboard.handler(tmp_path))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        assert urlopen(base+'/artifact/example.pdf').read()==b'%PDF-test'
        for path in ('best.pt','../example.pdf'):
            with pytest.raises(HTTPError) as error:urlopen(base+'/artifact/'+path)
            assert error.value.code==404
        data=json.loads(urlopen(base+'/api/status').read())
        assert data['case_count_complete']==0 and not data['acceptance']
        assert data['state']=='preparing'
    finally:server.shutdown();server.server_close();thread.join()


def test_completed_research_dashboard_keeps_journal_readiness_separate(tmp_path):
    (tmp_path/'status.json').write_text(json.dumps({'state':'research_package_complete','steps':{}}))
    (tmp_path/'review_progress.json').write_text(json.dumps({'state':'research_package_complete',
        'figures_reviewed':76,'figures_expected':76,'tables_consolidated':9}))
    (tmp_path/'acceptance.json').write_text(json.dumps({'research_package_complete':True,'manuscript_ready':False}))
    tables=tmp_path/'tables';tables.mkdir()
    (tables/'docking_counts.csv').write_text('selected_compounds,preparation_failures,prepared_compounds,searches,PoseBusters_passes\n90,55,35,105,91\n')
    data=dashboard.snapshot(tmp_path)
    assert data['state']=='research_package_complete'
    assert data['review']['figures_reviewed']==76 and not data['acceptance']
    assert data['docking']['preparation_failures']==55 and data['docking']['searches']==105
    assert 'No GPU job remains' in data['eta']
