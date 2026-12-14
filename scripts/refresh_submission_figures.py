"""CPU-only typography refresh from frozen evidence; archive prior presentation.

No predictions, attention matrices or scientific selection rules are changed.
Newly rendered figures require a fresh visual review against their PDF hashes.
"""
import json
import shutil
from pathlib import Path

from bindra.manuscript.artifacts import sha256, timestamp, write_json


def main():
    root = Path('runs/manuscript/20261017/ensemble-case-studies')
    output = Path('runs/manuscript/20261021/submission-readiness')
    archive = root / 'history/submission-layout-20261021'
    archive.mkdir(parents=True, exist_ok=True)
    evidence = [root / 'verification/ensemble_test_predictions.parquet',
                *sorted((root / 'structures').glob('*/ibam_matrices.npz')),
                *sorted((root / 'structures').glob('*/ensemble_bond_map.npz')),
                *sorted((root / 'fishing').glob('*/predictions.parquet')),
                root / 'focal_fak1/predictions.parquet']
    original = {str(path): sha256(path) for path in evidence}
    baseline = output / 'layout_evidence_before.json'
    if baseline.exists():
        original = json.loads(baseline.read_text())
    else:
        write_json(baseline, original)
    def refreshed(stem):
        path = Path(stem).with_suffix('.sources.json')
        if not path.is_file():
            return False
        metadata = json.loads(path.read_text())
        return metadata.get('export_qa', {}).get('minimum_body_font_points', 0) >= 7.99
    for folder in (root / 'figures', root / 'structures', root / 'fishing', root / 'focal_fak1'):
        for path in folder.rglob('*'):
            if path.is_file() and (path.suffix in ('.pdf', '.svg') or path.name.endswith('.sources.json')):
                target = archive / path.relative_to(root)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
    if not (archive / 'figure_reviews.json').exists():
        shutil.copy2(root / 'figure_reviews.json', archive / 'figure_reviews.json')
    from bindra.manuscript.ensemble_results import benchmark_results, generator_results, structural_results, bond_results
    for name, operation, figure in [('davis', benchmark_results, 'davis_prediction_errors'),
                                   ('generator', generator_results, 'generator_controls'),
                                   ('panel', structural_results, 'structural_panel'),
                                   ('bond_controls', bond_results, 'bond_map_controls')]:
        if refreshed(root / 'figures' / figure):
            continue
        operation(root)
        print('refreshed ' + name, flush=True)
    from scripts.audit_ensemble_figures import main as structural_figures
    if not all(refreshed(path.parent / 'ensemble_iBAM_contacts') for path in (root/'structures').glob('*/complete.json')):
        structural_figures()
    import pandas as pd
    from bindra.manuscript.ensemble_cases import _fishing_figure
    for folder in [*sorted((root / 'fishing').glob('*/metrics.json')), root / 'focal_fak1/metrics.json']:
        if not folder.exists():
            continue
        meta = json.loads(folder.read_text())
        directory = folder.parent
        if refreshed(directory / 'enrichment'):
            continue
        query = meta.get('query')
        if query is None:
            if directory.name != 'focal_fak1':
                raise ValueError('Missing frozen fishing query: ' + str(folder))
            query = {'case_label': 'FAK1–P4N | exploratory Kd retrieval; primary coverage threshold not met'}
        _fishing_figure(directory, pd.read_parquet(directory / 'predictions.parquet'), query)
        print('refreshed fishing ' + directory.name, flush=True)
    # The chemistry renderer has unchanged scientific content; add absent export hashes.
    molecular = root / 'structures/6YOJ_P4N/ensemble_molecular_maps.sources.json'
    metadata = json.loads(molecular.read_text())
    stem = molecular.with_name('ensemble_molecular_maps')
    metadata['artifacts'] = {ext: sha256(stem.with_suffix('.' + ext)) for ext in ('pdf', 'svg', 'png', 'tiff')}
    write_json(molecular, metadata)
    from bindra.manuscript.followup_report import _design_figure
    _design_figure(Path('runs/manuscript/20261018/architecture-generalization'))
    # Regenerate the preview from its authoritative unchanged PDF.
    from bindra.manuscript.figures import render_pdf
    directory = Path('docs/architecture')
    render_pdf(directory / 'bindra_architecture.pdf')
    path = directory / 'bindra_architecture.provenance.json'
    provenance = json.loads(path.read_text())
    provenance['artifacts']['bindra_architecture.preview.png'] = sha256(directory / 'bindra_architecture.preview.png')
    write_json(path, provenance)
    changed = [name for name, expected in original.items() if sha256(name) != expected]
    write_json(output / 'layout_refresh.json', {'at': timestamp(), 'archive': str(archive),
               'frozen_evidence_sha256': original, 'frozen_evidence_unchanged': not changed,
               'changed_frozen_evidence': changed, 'visual_review': 'pending for changed PDFs'})
    if changed:
        raise RuntimeError('Frozen evidence changed: ' + str(changed))


if __name__ == '__main__':
    main()
