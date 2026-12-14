"""A stale figure/review or unfinished experiment must never pass submission QA."""
import json
from pathlib import Path

from bindra.manuscript.artifacts import sha256, write_json
from bindra.manuscript.submission_readiness import (
    REVIEW_ITEMS, audit_figures, audit_manual_reviews, audit_study, build, refresh_if_configured,
)


def _figure(root, workspace, *, font=9, reviewed=True):
    stem = root / 'figures/example'
    stem.parent.mkdir(parents=True, exist_ok=True)
    source = root / 'numeric.csv'
    source.write_text('n,mse\n5,0.2\n')
    artifacts = {}
    for ext in ('pdf', 'svg', 'png', 'tiff'):
        path = stem.with_suffix('.' + ext)
        path.write_text('SYNTHETIC TEST ONLY ' + ext)
        artifacts[ext] = sha256(path)
    meta = {'pdf_sha256': artifacts['pdf'], 'artifacts': artifacts, 'caption': 'Synthetic test, n=5.',
            'sources': [{'path': str(source.relative_to(workspace)), 'sha256': sha256(source)}],
            'export_qa': {'automatic_checks': 'passed', 'minimum_font_points': font,
                          'pdf_fonts': [{'embedded': True}],
                          'rasters': {ext: {'dpi': [600, 600]} for ext in ('png', 'tiff')}}}
    write_json(stem.with_suffix('.sources.json'), meta)
    if reviewed:
        write_json(root / 'figure_reviews.json', {str(stem.with_suffix('.pdf').resolve()): {
            'sha256': artifacts['pdf'], 'status': 'reviewed', 'reviewer': 'synthetic fixture',
            'reviewed_at': '2026-10-21'}})
    return stem, source


def test_source_and_every_export_must_match_current_bytes(tmp_path):
    root = tmp_path / 'study'
    stem, source = _figure(root, tmp_path)
    assert audit_figures(root, tmp_path)[0]['passed']
    stem.with_suffix('.svg').write_text('CHANGED')
    source.write_text('CHANGED')
    result = audit_figures(root, tmp_path)[0]
    assert not result['passed']
    assert 'svg checksum mismatch/missing' in result['issues']
    assert any('checksum mismatch:' in issue for issue in result['issues'])


def test_small_fonts_and_missing_visual_review_fail(tmp_path):
    root = tmp_path / 'study'
    _figure(root, tmp_path, font=5.6, reviewed=False)
    issues = audit_figures(root, tmp_path)[0]['issues']
    assert any('font below 8' in issue for issue in issues)
    assert any('visual review' in issue for issue in issues)


def test_superscripts_do_not_masquerade_as_undersized_body_labels(tmp_path):
    root = tmp_path / 'study'
    stem, _ = _figure(root, tmp_path, font=5.6)
    path = stem.with_suffix('.sources.json')
    meta = json.loads(path.read_text())
    meta['export_qa']['minimum_body_font_points'] = 8
    write_json(path, meta)
    assert audit_figures(root, tmp_path)[0]['passed']


def test_changed_pdf_invalidates_earlier_visual_review(tmp_path):
    root = tmp_path / 'study'
    stem, _ = _figure(root, tmp_path)
    stem.with_suffix('.pdf').write_text('CHANGED PDF')
    assert any('visual review' in issue for issue in audit_figures(root, tmp_path)[0]['issues'])


def test_changes_requested_does_not_count_as_pass(tmp_path):
    root = tmp_path / 'study'
    _figure(root, tmp_path)
    path = root / 'figure_reviews.json'
    review = json.loads(path.read_text())
    next(iter(review.values()))['status'] = 'changes_requested'
    write_json(path, review)
    assert not audit_figures(root, tmp_path)[0]['passed']


def test_scope_deferred_experiments_stay_deferred(tmp_path):
    root = tmp_path / 'study'
    _figure(root, tmp_path)
    write_json(root / 'acceptance.json', {'experiments_complete': True, 'manuscript_ready': True,
                                         'deferred_work': ['scaffold', 'expanded attribution']})
    result = audit_study(root, tmp_path)
    assert result['passed']
    assert result['deferred_work'] == ['scaffold', 'expanded attribution']
    write_json(root / 'acceptance.json', {'experiments_complete': False, 'manuscript_ready': True})
    assert not audit_study(root, tmp_path)['passed']


def test_eligible_unverified_literature_fails_but_withheld_entries_do_not(tmp_path):
    root = tmp_path / 'study'
    _figure(root, tmp_path)
    write_json(root / 'acceptance.json', {'experiments_complete': True, 'manuscript_ready': True})
    write_json(root / 'literature_registry.json', {'models': [
        {'name': 'WITHHELD', 'include_primary_numeric_comparison': False},
        {'name': 'UNVERIFIED', 'include_primary_numeric_comparison': True}]})
    result = audit_study(root, tmp_path)
    assert [x['name'] for x in result['literature_numeric_entries_unverified']] == ['UNVERIFIED']
    assert not result['passed']


def test_editorial_reviews_require_current_evidence_not_just_pass_checkbox(tmp_path):
    path = tmp_path / 'reviews.json'
    evidence = tmp_path / 'methods.md'
    evidence.write_text('SYNTHETIC METHODS')
    reviews = {item: {'status': 'passed', 'reviewer': 'fixture', 'reviewed_at': '2026-10-21',
                      'notes': 'Synthetic review', 'evidence': [{'path': 'methods.md', 'sha256': sha256(evidence)}]}
               for item in REVIEW_ITEMS}
    write_json(path, reviews)
    assert all(item['passed'] for item in audit_manual_reviews(path, tmp_path))
    evidence.write_text('NEW UNREVIEWED METHODS')
    assert not any(item['passed'] for item in audit_manual_reviews(path, tmp_path))


def test_build_fails_closed_and_writes_actionable_snapshot(tmp_path):
    out = tmp_path / 'readiness'
    result = build(tmp_path, [tmp_path / 'missing-study'], out)
    assert result['submission_ready'] is False
    assert result['architecture']['passed'] is False
    assert len(result['editorial_reviews']) == len(REVIEW_ITEMS)
    assert (out / 'SUBMISSION_READINESS.md').is_file()


def test_report_hook_is_opt_in_and_refreshes_only_declared_studies(tmp_path):
    root = tmp_path / 'study'
    assert refresh_if_configured(root) is None
    write_json(root / 'submission_audit.json', {
        'schema': 'bindra-submission-audit-config-v1', 'workspace': str(tmp_path),
        'studies': ['study'], 'out': str(tmp_path / 'readiness')})
    result = refresh_if_configured(root)
    assert len(result['studies']) == 1
    assert result['studies'][0]['path'] == str(root)
    assert result['submission_ready'] is False
