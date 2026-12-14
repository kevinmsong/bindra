"""Source-linked review registry; historical numbers are never rerun results."""
from pathlib import Path
import json
import re
from bindra.manuscript.artifacts import write_json,sha256

OFFICIAL={"DeepDTA":"hkmztrk/DeepDTA","GraphDTA":"thinng/GraphDTA","MGraphDTA":"guaguabujianle/MGraphDTA",
    "SSM-DTA":"QizhiPei/SSM-DTA","DeepDTAGen":"CSUBioGroup/DeepDTAGen","WideDTA":"hkmztrk/WideDTA",
    "MT-DTI":"deargen/mt-dti","DGraphDTA":"595693085/DGraphDTA","FusionDTA":"yuanweining/FusionDTA"}
NEW=[
    {"name":"SSM-DTA","year":2023,"doi":"10.1093/bib/bbad386",
     "inputs":"SMILES and amino-acid sequence","pretraining":"10M PubChem molecules and 10M Pfam sequences; external chemistry/protein access",
     "davis":{"mse":.219,"mse_sd":.001,"ci":.890,"ci_sd":.002},"kiba":{"mse":.154,"mse_sd":.001,"ci":.895,"ci_sd":.001},
     "source":"https://arxiv.org/html/2206.09818","publication_status":"peer-reviewed, Briefings in Bioinformatics 2023; earlier arXiv version 2022",
     "split_note":"Primary paper section 4.1: random 70/10/20 train/validation/test through DeepPurpose. Different from the canonical fixed-test folds; Table 2 reports three runs.",
     "comparison_group":"different_random_70_10_20","metrics_verified":"primary Table 2"},
    {"name":"DeepDTAGen","year":2025,"doi":"10.1038/s41467-025-59917-6","source":"https://pmc.ncbi.nlm.nih.gov/articles/PMC12125237/",
     "inputs":"molecular graph and amino-acid sequence; joint prediction/generation",
     "davis":{"mse":.214,"mse_sd":.006,"ci":.890,"ci_sd":.004,"rm2":.705,"aupr":.772},
     "kiba":{"mse":.146,"mse_sd":.008,"ci":.897,"ci_sd":.003,"rm2":.765,"aupr":.843},
     "publication_status":"peer-reviewed, Nature Communications 2025","accepted_date":"2025-05-06",
     "metrics_verified":"primary Table 1, publisher PDF mirrored at https://d-nb.info/1372784411/34",
     "comparison_group":"claimed_fixed_folds_unverified_pair_hashes",
     "split_note":"Paper describes six folds with one fixed test fold; released processed pairs require hash comparison."},
    {"name":"BIND","year":2024,"source":"https://pmc.ncbi.nlm.nih.gov/articles/PMC11427677/",
     "inputs":"ESM2 protein sequence features and ligand graph","split_note":"Screening and affinity protocols are distinct; review as related work, not a default Davis/KIBA leaderboard row."},
    {"name":"HGTDP-DTA","year":2024,"source":"https://arxiv.org/abs/2406.17697","publication_status":"preprint; journal status requires verification",
     "davis":{"mse":.142,"ci":.910,"rm2":.809,"pearson":.905},
     "metrics_verified":"primary arXiv v1 Table 1; reviewed 2026-10-15",
     "inputs":"ligand graphs, label-derived affinity graph and HHblits/PconsC4 protein contacts",
     "comparison_group":"affinity_graph_and_predicted_contacts",
     "selection_policy":"five seeds and 2000 epochs reported; checkpoint selection and affinity-graph masking not independently verified",
     "split_note":"Claims 5010 test pairs, but reported training count 25746 conflicts with 30056 total; exact folds and label-graph masking require audit."},
    {"name":"HCAF-DTA","year":2025,"source":"https://arxiv.org/html/2504.02014v1",
     "publication_status":"preprint version reviewed; journal status unverified",
     "davis":{"mse":.198,"mse_sd":.002,"ci":.908,"ci_sd":.001,"rm2":.728},
     "metrics_verified":"primary Table 3, five-seed mean/SD; reviewed 2026-10-15",
     "inputs":"ligand molecular/substructure hypergraphs and ESM-predicted protein contact graphs",
     "comparison_group":"additional_structure_related_inputs",
     "split_note":"Canonical-style warm benchmark and separate cold settings; exact pair hashes unverified. Table 3 CI is .908; prose has a conflicting typo.",
     "selection_policy":"five random seeds; validation/checkpoint policy requires released-code review"},
    {"name":"MT-DiffGen","year":2026,"source":"https://www.sciencedirect.com/science/article/pii/S095070512600345X",
     "inputs":"multi-task affinity and target-aware diffusion","split_note":"Related joint prediction/generation method; verify released code and splits."},
    {"name":"CurvFlow-DTA","year":2026,"source":"https://arxiv.org/html/2609.22862v1","publication_status":"preprint",
     "davis":{"mse":.185,"mse_sd":.016,"ci":.902,"ci_sd":.004,"rm2":.711,"pearson":.861},
     "metrics_verified":"primary Table 1 and supplementary Table S2; five-seed mean/sample SD; reviewed 2026-10-15",
     "inputs":"SMILES, sequence, frozen ESM-2 residue features and predicted contacts; curvature flows",
     "comparison_group":"additional_structure_related_inputs",
     "selection_policy":"train folds 0-3, validate fold 4, refit folds 0-4, then held-out test; five seeds",
     "split_note":"Uses released DeepDTA folds per S2; exact pair hashes unverified. Single validation fold differs from BINDRA five-fold selection. Paper limits its SOTA statement to its compiled baseline set."},
    {"name":"DTA-OM","year":2026,"source":"https://www.sciencedirect.com/science/article/pii/S0223523426002850",
     "doi":"10.1016/j.ejmech.2026.118840","publication_status":"peer-reviewed, European Journal of Medicinal Chemistry 2026",
     "publication_date":"2026-07-05","official_code":"https://github.com/MiJia-ID/DTA-OM",
     "inputs":"ESM-2/PCA, protein CNN, molecular graphs and multiple fingerprints with attention fusion",
     "split_note":"Primary abstract reviewed 2026-10-15; novel-pair/drug protocols mentioned; numeric tables and exact folds still unverified. No numeric comparison yet."},
    {"name":"Co-Diffusion","year":2026,"source":"https://arxiv.org/abs/2603.11125","publication_status":"preprint",
     "split_note":"Review affinity-steered latent diffusion; verify protocol before numeric comparison."},
    {"name":"EGA-DTA","year":2026,"doi":"10.1109/TCBBIO.2026.3724188","source":"https://pubmed.ncbi.nlm.nih.gov/42599860/",
     "inputs":"ligand BDE/conformer features and sequence; additional input resources",
     "split_note":"Fixed KIBA cold-start comparisons reported; separate from setting-1 warm results."}]

def build_registry(out="runs/manuscript/20261012"):
    entries={};inputs=[]
    for p in Path("data/benchmarks/literature").glob("*.json"):
        inputs.append({"path":str(p),"sha256":sha256(p)})
        for item in json.loads(p.read_text()).get("models",[]):
            if item.get("year",0)<2018:continue
            key=item["name"]
            if key not in entries:entries[key]=dict(item,imported_from=str(p))
    for item in NEW:entries[item["name"]]={**entries.get(item["name"],{}),**item}
    from bindra.manuscript.literature_reviewed import apply
    entries=apply(entries)
    for entry in entries.values():
        name=entry["name"]
        if name=='DeepDTAGen':
            entry.update(selection_policy="Paper claims fixed-test/five-fold protocol. Released training.py evaluates the test loader every 20 epochs and saves improvements in test MSE; the exact training/selection provenance of the published table is not independently established.",
                selection_code_source="https://raw.githubusercontent.com/CSUBioGroup/DeepDTAGen/master/training.py",
                selection_code_review="2026-10-18; no external model executed",
                metric_definitions="Released training/test scripts use different AUPR call signatures; training script thresholds use strict >. Do not equate the published AUPR with BINDRA AP at >=7 without auditing utils.py and table provenance.")
        if name=="MGraphDTA":
            entry.update(source="https://pmc.ncbi.nlm.nih.gov/articles/PMC8768884/",metrics_verified="primary Table 3",
                publication_status="peer-reviewed, Chemical Science 2022",comparison_group="claimed_fixed_folds_unverified_pair_hashes",
                inputs="molecular graph and protein sequence",pretraining="no external pretrained encoder in original method",
                selection_policy="Paper: Optuna five-fold tuning and three independent runs. Released regression/train.py evaluates test_loader every 50 steps, saves improvements in test MSE and early-stops on that metric; reported historical checkpoint provenance remains qualified.",
                selection_code_source="https://raw.githubusercontent.com/guaguabujianle/MGraphDTA/master/regression/train.py",
                selection_code_review="2026-10-18; no external model executed",
                preprocessing="full Davis detection plateau retained; molecular graphs and multi-scale sequence CNN",
                davis={"mse":.207,"mse_sd":.001,"ci":.900,"ci_sd":.004,"rm2":.710},
                kiba={"mse":.128,"mse_sd":.001,"ci":.902,"ci_sd":.001,"rm2":.801})
        if name=="MT-DiffGen":entry.update(publication_status="peer-reviewed, Knowledge-Based Systems 2026",doi="10.1016/j.knosys.2026.115605",
            publication_date="2026-05-12",code_availability="publisher page promises release; current public assets not verified",pretraining="pretrained MolT5 decoder; joint affinity-guided latent generation")
        if name=="EGA-DTA":entry.update(publication_status="peer-reviewed, IEEE TCBB advance online publication",publication_date="2026-08-14",
            official_code="https://github.com/CSUBioGroup/EGA-DTA",pretraining="ESM-2 3B and pretrained ALFABET bond-dissociation energy predictor")
        if name=="CurvFlow-DTA":entry.update(publication_date="2026-09-19",pretraining="frozen ESM-2 features and predicted residue contacts")
        if name.startswith("DGraphDTA"):
            entry["inputs"]="ligand graph and predicted protein contact graph; additional structural predictor resources"
            entry["comparison_group"]="additional_structure_related_inputs"
        for dataset in ("davis","kiba"):
            entry.setdefault(dataset,{key:entry[f"{dataset}_{key}"] for key in ("mse","ci","rm2","aupr") if entry.get(f"{dataset}_{key}") is not None})
        if not entry.get("doi"):
            match=re.search(r"10\.\d{4,9}/[^\s]+",entry.get("citation",""))
            if match:entry["doi"]=match.group(0).rstrip(".,;")
        if "Structure-free" in name:
            entry["year"]=2026;entry["publication_date"]="2026-01-03"
            entry["source"]="https://link.springer.com/article/10.1186/s13321-025-01146-6"
            entry["split_note"]="Paper specifies seed-0 random five-fold CV, not verified canonical fixed-test folds."
        entry["evidence_kind"]="author_reported_primary_source" if entry.get('metrics_verified','').lower().startswith('primary') else "historical_transcription_unverified"
        entry["locally_reproduced"]=False
        entry["source"]=entry.get("source") or ("https://doi.org/"+entry["doi"] if entry.get("doi") else None)
        entry["split_identity_verified"]=False
        entry["legacy_claimed_standard_splits"]=entry.pop("used_standard_splits",None)
        entry.setdefault("selection_policy","not independently verified")
        entry.setdefault("pretraining","not independently verified")
        entry.setdefault("inputs","see primary paper; structural requirements must be verified")
        entry.setdefault("publication_status","journal/venue recorded in imported source; verify before submission")
        entry.setdefault("dataset_version","exact observation/entity content not independently verified")
        entry.setdefault("preprocessing","primary paper/code; not independently audited")
        entry.setdefault("exact_split_identifiers",None)
        entry.setdefault('aggregation','not independently verified; metric averaging is not prediction averaging')
        entry.setdefault('metric_definitions','MSE in Davis pKd squared; CI pair handling and AP/PR integration require source-specific verification')
        entry.setdefault("metrics_verified","historical transcription; primary table verification pending")
        entry.setdefault("comparison_group","protocol_unverified")
        entry["review_status"]="primary metrics/protocol reviewed" if entry["metrics_verified"]!="historical transcription; primary table verification pending" else "imported; review incomplete"
        for prefix,repo in OFFICIAL.items():
            if name.startswith(prefix):entry["official_code"]="https://github.com/"+repo
        if name.startswith(("DeepDTA (","GraphDTA (")) or name=="DeepDTA":
            entry["split_identity_verified"]=True
            entry["split_verification"]="Both Davis/KIBA train and test fold files were checked byte-for-byte against the official DeepDTA/GraphDTA releases on 2026-10-12."
            entry["inputs"]="SMILES/molecular graph and amino-acid sequence; no experimental 3D input"
            entry["pretraining"]="no external pretrained encoder in the original architecture"
            entry["comparison_group"]="official_fold_files_verified_selection_qualified"
            entry["exact_split_identifiers"]={"repository":"hkmztrk/DeepDTA","files":["data/{davis,kiba}/folds/train_fold_setting1.txt","data/{davis,kiba}/folds/test_fold_setting1.txt"]}
        if name.startswith("GraphDTA"):
            entry["selection_policy"]="Released training.py selects on test MSE; training_validation.py offers validation-only selection. Historical reported values require this qualification."
        if name=="BIND":entry["official_code"]="https://github.com/Chokyotager/BIND"
        entry['include_primary_numeric_comparison']=(entry.get('canonical_method',name)==name
            and entry['metrics_verified'].lower().startswith('primary'))
        entry['primary_metric_review_complete']=entry['metrics_verified'].lower().startswith('primary')
        entry['protocol_review_status']='qualified; exact protocol equivalence not established'
        if entry['comparison_group']=='protocol_unverified' or 'protocol review incomplete' in entry['metrics_verified']:
            entry['review_status']='primary metrics reviewed; protocol review incomplete' if entry['primary_metric_review_complete'] else 'imported; review incomplete'
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    # Preserve original imported files, but publish only Davis in the active study.
    for entry in entries.values():
        for key in list(entry):
            if key=='kiba' or key.startswith('kiba_'):entry.pop(key)
    registry={"cutoff":"2026-10-17","sources":inputs,"models":sorted(entries.values(),key=lambda x:(x["year"],x["name"])),
        "policy":"No pooled leaderboard across incompatible splits, labels, pretraining access or test-selection policies.",
        "metrics_note":"Comparable-pair CI; export both DeepDTA-code and conventional rm2; AP is not historical auc.jar PR integration."}
    write_json(root/"literature_registry.json",registry)
    lines=['# Literature review registry','','Cutoff: October 17, 2026. Entries include architecture variants; they are not all distinct methods.',
        '','Values are author-reported or historical transcriptions, never local reproductions. An unverified metric or protocol stays qualified; this review remains incomplete.',
        '','SSM-DTA uses random 70/10/20 splits. MGraphDTA and DeepDTAGen claim fixed-fold protocols, but their exact pair hashes are not verified. Released GraphDTA, MGraphDTA, and DeepDTAGen training scripts include test-based selection; this source-code observation does not establish the precise provenance of every published table. No pooled superiority claim is justified.','']
    for group in sorted({entry['comparison_group'] for entry in registry['models']}):
        lines += [f'## {group}','', '| Method | Year | Davis MSE / CI | Source and verification |',
            '|---|---:|---:|---|']
        for entry in registry['models']:
            if entry['comparison_group']!=group:continue
            def values(dataset):
                metrics=entry.get(dataset,{})
                return f"{metrics.get('mse','—')} / {metrics.get('ci','—')}"
            source=f"[Primary source]({entry['source']})" if entry.get('source') else 'Primary source link missing'
            lines.append(f"| {entry['name']} | {entry['year']} | {values('davis')} | {source}; {entry['metrics_verified']} |")
        lines += ['']
    lines += ['## Review gaps','','Each JSON entry records input requirements, external pretraining, selection policy, preprocessing, split evidence and publication status. Fields marked unverified require primary-paper or released-code review before submission. Numeric comparability cannot be established from dataset names or a split ratio.','']
    (root/'LITERATURE_REVIEW.md').write_text('\n'.join(lines),encoding='utf-8')
    return registry
