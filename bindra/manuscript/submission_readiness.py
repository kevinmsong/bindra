"""CPU-only submission audit; computation completion is not editorial readiness.

This module never imports training code, starts experiments, or edits evidence.
Reviews are bound to the exact files reviewed; missing checks fail closed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import sha256, timestamp, write_json


REVIEW_ITEMS = {
    'statistical_methods': 'Selection, metric definitions, dependency-aware intervals, seed variation, multiplicity and sample sizes',
    'claims_and_limitations': 'Claims supported by measured evidence, negative findings, historical test exposure and resource differences',
    'figure_semantics': 'Final-size labels, units, sample counts, color scales, captions and colorblind-safe categories',
    'table_semantics': 'Consistent precision, denominators, protocol footnotes, uncertainty definitions and machine-readable data',
    'architecture_accuracy': 'Production ensemble and frozen-encoder research arms distinguished; all bypasses and generator independence documented',
    'methods_reproducibility': 'Data versions, exclusions, split/checkpoint hashes, environment, seeds, optimizer, preprocessing and exact reproduction commands',
    'literature_comparability': 'Primary-source transcriptions, publication status, selection, inputs, pretraining and split equivalence qualified',
    'data_code_availability': 'Release inventory, persistent archive plan, licenses/access restrictions and reproducible environment',
    'submission_documents': 'Final manuscript, supplement, reporting checklist, author contributions, funding and competing-interest declarations',
    'venue_requirements': 'Selected journal instructions checked against final submission files',
}
EXCLUDED = {'history', 'export_history', 'preflight', 'cache', 'logs', 'sources'}
FORMATS = ('pdf', 'svg', 'png', 'tiff')


def _read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def _resolve(value, workspace):
    path = Path(value)
    return path if path.is_absolute() else workspace / path


def _verify_files(records, workspace, digest):
    errors = []
    for record in records:
        path = _resolve(record.get('path', ''), workspace)
        if not path.is_file():
            errors.append('missing: ' + str(path))
        elif not record.get('sha256') or digest(path) != record['sha256']:
            errors.append('checksum mismatch: ' + str(path))
    return errors


def audit_figures(root, workspace, *, minimum_font=8.0, deep=False, digest=sha256):
    """Check frozen export metadata and current bytes; deep also opens PDF/rasters."""
    from itertools import chain
    root, workspace = Path(root), Path(workspace)
    reviews = _read(root / 'figure_reviews.json', {})
    folders = [root / name for name in ('figures', 'structures', 'focal_fak1', 'fishing', 'docking')]
    output = []
    for path in sorted(chain.from_iterable(folder.rglob('*.sources.json') for folder in folders if folder.exists())):
        if EXCLUDED.intersection(path.relative_to(root).parts):
            continue
        meta = _read(path, {})
        if not meta.get('pdf_sha256'):
            continue  # Table provenance is not figure provenance.
        stem = path.with_name(path.name.removesuffix('.sources.json'))
        pdf = stem.with_suffix('.pdf')
        errors = []
        for extension in FORMATS:
            artifact = stem.with_suffix('.' + extension)
            if not artifact.is_file():
                errors.append('missing ' + extension)
            elif digest(artifact) != meta.get('artifacts', {}).get(extension):
                errors.append(extension + ' checksum mismatch/missing')
        if pdf.is_file() and digest(pdf) != meta['pdf_sha256']:
            errors.append('PDF identity mismatch')
        qa = meta.get('export_qa', {})
        if deep and all(stem.with_suffix('.' + ext).is_file() for ext in FORMATS):
            from .figures import inspect_exports
            try:
                qa = {**qa, **inspect_exports(stem)}
            except Exception as exc:
                errors.append('export inspection: ' + str(exc))
        if qa.get('automatic_checks') != 'passed':
            errors.append('automatic export checks missing/failed')
        for extension in ('png', 'tiff'):
            dpi = qa.get('rasters', {}).get(extension, {}).get('dpi', [])
            if len(dpi) != 2 or any(abs(float(value) - 600) > .1 for value in dpi):
                errors.append(extension + ' is not 600 dpi')
        if qa.get('overlapping_text') or qa.get('clipped_text'):
            errors.append('overlapping/clipped text')
        fonts = qa.get('pdf_fonts', [])
        if not fonts or any(not font.get('embedded') for font in fonts):
            errors.append('embedded PDF fonts missing')
        smallest = qa.get('minimum_body_font_points', qa.get('minimum_font_points'))
        if smallest is None or smallest < minimum_font - .01:
            errors.append(f'font below {minimum_font:g} pt or unspecified: {smallest}')
        if not meta.get('caption', '').strip():
            errors.append('caption missing')
        if not meta.get('sources'):
            errors.append('numeric/source provenance missing')
        errors.extend(_verify_files(meta.get('sources', []), workspace, digest))
        review = reviews.get(str(pdf.resolve()), {})
        if (not pdf.is_file() or review.get('sha256') != digest(pdf)
                or review.get('status') not in ('reviewed', 'passed')
                or not review.get('reviewer') or not review.get('reviewed_at')):
            errors.append('current visual review missing or changes requested')
        output.append({'path': str(pdf), 'minimum_font_points': smallest,
                       'passed': not errors, 'issues': errors})
    return output


def audit_study(root, workspace, *, deep=False, minimum_font=8.0, digest=sha256):
    root = Path(root)
    marker = root / ('study_acceptance.json' if (root / 'study_acceptance.json').exists() else 'acceptance.json')
    acceptance = _read(marker, {})
    blockers = []
    if acceptance.get('experiments_complete') is not True:
        blockers.append('Required experiments/evaluation are incomplete or unverified')
    if acceptance.get('manuscript_ready') is not True:
        blockers.append('Study-level acceptance has unresolved requirements')
    figures = audit_figures(root, workspace, minimum_font=minimum_font, deep=deep, digest=digest)
    if not figures:
        blockers.append('No source-linked publication figures')
    if any(not item['passed'] for item in figures):
        blockers.append('Figure integrity, typography or visual-review requirements failed')
    registry = _read(root / 'literature_registry.json', {})
    unverified = []
    for model in registry.get('models', []):
        if not model.get('include_primary_numeric_comparison'):
            continue
        missing = [key for key in ('source', 'publication_status', 'comparison_group',
                                   'selection_policy', 'pretraining', 'aggregation') if not model.get(key)]
        if model.get('primary_metric_review_complete') is not True or missing:
            unverified.append({'name': model.get('name'), 'missing': missing,
                               'primary_metric_review_complete': model.get('primary_metric_review_complete')})
    if unverified:
        blockers.append('Quantitative literature entries lack completed primary-source qualification')
    return {'path': str(root), 'acceptance_path': str(marker),
            'acceptance_sha256': digest(marker) if marker.is_file() else None,
            'experiments_complete': acceptance.get('experiments_complete') is True,
            'passed': not blockers, 'blockers': blockers, 'figures': figures,
            'literature_numeric_entries_unverified': unverified,
            'literature_review_pending': acceptance.get('literature_review_pending', []),
            'deferred_work': acceptance.get('deferred_work', [])}


def audit_manual_reviews(path, workspace, digest=sha256):
    reviews = _read(path, {})
    output = []
    for name, requirement in REVIEW_ITEMS.items():
        record = reviews.get(name, {})
        errors = []
        if record.get('status') != 'passed' or not record.get('reviewer') or not record.get('reviewed_at') or not record.get('notes'):
            errors.append('Documented review pending')
        if not record.get('evidence'):
            errors.append('Checksum-bound review evidence missing')
        errors.extend(_verify_files(record.get('evidence', []), workspace, digest))
        output.append({'item': name, 'requirement': requirement, 'passed': not errors, 'issues': errors})
    return output


def audit_architecture(workspace, digest=sha256, *, deep=False, minimum_font=8.0):
    folder = Path(workspace) / 'docs/architecture'
    provenance = _read(folder / 'bindra_architecture.provenance.json', {})
    qa = _read(folder / 'bindra_architecture.qa.json', {})
    errors = []
    if not provenance or not qa:
        errors.append('Architecture provenance/export checks missing')
    for name, expected in provenance.get('artifacts', {}).items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            errors.append('Architecture artifact missing/changed: ' + name)
    errors.extend(_verify_files([{'path': name, 'sha256': value}
                                for name, value in provenance.get('sources', {}).items()], workspace, digest))
    for extension in FORMATS:
        if 'bindra_architecture.' + extension not in provenance.get('artifacts', {}):
            errors.append('Architecture export unspecified: ' + extension)
    if deep and all((folder / ('bindra_architecture.' + ext)).is_file() for ext in FORMATS):
        from .figures import inspect_exports
        try:
            qa = {**qa, **inspect_exports(folder / 'bindra_architecture')}
        except Exception as exc:
            errors.append('Architecture export inspection: ' + str(exc))
    if qa.get('automatic_checks') != 'passed' or qa.get('clipped_text'):
        errors.append('Architecture export/geometry checks failed')
    if qa.get('minimum_font_points', 0) < minimum_font - .01:
        errors.append('Architecture typography below publication target')
    review = provenance.get('visual_review', {})
    expected = provenance.get('artifacts', {}).get('bindra_architecture.pdf')
    if not expected or review.get('pdf_sha256') != expected or not review.get('at'):
        errors.append('Architecture visual review missing/stale')
    return {'passed': not errors, 'issues': errors, 'path': str(folder / 'bindra_architecture.pdf')}


def build(workspace, roots, out, *, deep=False, minimum_font=8.0):
    workspace, out = Path(workspace).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Memoize immutable bytes within this snapshot, never across audits.
    hashes = {}
    def digest(path):
        key = str(Path(path).resolve())
        if key not in hashes:
            hashes[key] = sha256(path)
        return hashes[key]
    studies = [audit_study(_resolve(root, workspace), workspace, deep=deep,
                           minimum_font=minimum_font, digest=digest) for root in roots]
    manual = audit_manual_reviews(out / 'submission_reviews.json', workspace, digest)
    architecture = audit_architecture(workspace, digest, deep=deep, minimum_font=minimum_font)
    snapshot = {'schema': 'bindra-submission-readiness-v1', 'checked_at': timestamp(),
                'submission_ready': bool(studies) and all(s['passed'] for s in studies) and all(r['passed'] for r in manual) and architecture['passed'],
                'minimum_font_points': minimum_font, 'raster_dpi': 600, 'deep_export_inspection': deep,
                'studies': studies, 'editorial_reviews': manual, 'architecture': architecture,
                'scope_policy': 'Deferred experiments remain deferred; this audit schedules no additional GPU work.',
                'interpretation': 'Readiness is a quality gate, not a prediction of acceptance or experimental confirmation.'}
    write_json(out / 'submission_readiness.json', snapshot)
    lines = ['# BINDRA submission readiness', '',
             f"Submission ready: **{snapshot['submission_ready']}**. Checked {snapshot['checked_at']}.", '',
             'Training continues independently. This audit does not change models, results, or the reduced study scope.', '',
             '| Study | Experiments complete | Figures passing / audited |', '|---|---|---:|']
    for study in studies:
        lines.append(f"| {Path(study['path']).name} | {study['experiments_complete']} | {sum(f['passed'] for f in study['figures'])}/{len(study['figures'])} |")
    lines.extend(['', '## Required corrections', ''])
    lines.extend('- ' + issue for issue in architecture['issues'])
    for study in studies:
        lines.append('### ' + Path(study['path']).name)
        lines.append('')
        lines.extend('- ' + issue for issue in study['blockers'])
        lines.extend('- `' + figure['path'] + '`: ' + '; '.join(figure['issues'])
                     for figure in study['figures'] if not figure['passed'])
        lines.append('')
    lines.extend(['## Editorial review', ''])
    lines.extend(f"- {'PASS' if item['passed'] else 'PENDING'}: {item['requirement']}" for item in manual)
    lines.extend(['', 'See submission_readiness.json for exact integrity failures and literature gaps.',
                  'No unsupported SOTA, causal mechanism, potency-improvement or experimentally confirmed binding claims.', ''])
    (out / 'SUBMISSION_READINESS.md').write_text('\n'.join(lines), encoding='utf-8')
    return snapshot


def refresh_if_configured(root):
    """Optional report-stage hook; absent configuration has no side effects."""
    config = _read(Path(root) / 'submission_audit.json')
    if config is None:
        return None
    if config.get('schema') != 'bindra-submission-audit-config-v1':
        raise ValueError('Unsupported submission audit configuration')
    return build(config['workspace'], config['studies'], config['out'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--study', action='append')
    parser.add_argument('--out', default='runs/manuscript/20261021/submission-readiness')
    parser.add_argument('--deep', action='store_true', help='Reopen PDFs and raster exports for independent checks')
    args = parser.parse_args()
    roots = args.study or ['runs/manuscript/20261017/ensemble-case-studies',
                          'runs/manuscript/20261018/architecture-generalization']
    snapshot = build(args.workspace, roots, args.out, deep=args.deep)
    print(json.dumps({'submission_ready': snapshot['submission_ready'], 'studies': len(snapshot['studies']),
                      'report': str(Path(args.out) / 'SUBMISSION_READINESS.md')}))
    return 0 if snapshot['submission_ready'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
