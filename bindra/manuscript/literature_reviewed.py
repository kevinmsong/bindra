"""Primary-source review amendments, cutoff 2026-10-17; never local reruns."""
CORE={
    'DeepDTA':dict(year=2018,source='https://arxiv.org/html/1801.10193',
        publication_status='peer-reviewed, Bioinformatics 2018',doi='10.1093/bioinformatics/bty593',
        metrics_verified='primary Table 4, CNN/CNN; CI SD is not an ensemble uncertainty',
        davis={'mse':.261,'ci':.878,'ci_sd':.004},
        selection_policy='five-fold training-pool tuning; published independent test; historical selection details not independently rerun',
        aggregation='author-reported test metric; independent runs/folds must not be interpreted as prediction averaging'),
    'WideDTA':dict(year=2019,source='https://arxiv.org/html/1902.04166',publication_status='arXiv preprint version reviewed; journal status unverified',
        metrics_verified='primary Table 2, all four inputs',davis={'mse':.262,'mse_sd':.009,'ci':.886,'ci_sd':.003,'pearson':.820,'pearson_sd':.006},
        inputs='protein sequence, PROSITE domains/motifs, ligand DeepSMILES words and maximum-common-substructure words',
        pretraining='no external learned encoder; external PROSITE annotations and MCS vocabulary',
        comparison_group='claimed_fixed_folds_unverified_pair_hashes',
        selection_policy='six parts, one fixed test and five-fold hyperparameter selection; feature combination discussed using test table',
        split_note='Same six-fold protocol claimed; exact released pair identity not independently verified.',
        aggregation='reported mean and SD of test metrics; no prediction ensemble established'),
    'DGraphDTA':dict(year=2020,source='https://pubs.rsc.org/en/content/articlehtml/2020/ra/d0ra02297g',
        publication_status='peer-reviewed, RSC Advances 2020',doi='10.1039/D0RA02297G',
        metrics_verified='primary Davis performance table, GCN & GCN',davis={'mse':.202,'ci':.904,'pearson':.867},
        pretraining='predicted protein contact maps require external structural predictor resources',
        comparison_group='additional_structure_related_inputs',
        split_note='Canonical-style benchmark; exact pair hashes and checkpoint selection unverified.'),
    'NHGNN-DTA':dict(year=2023,source='https://academic.oup.com/bioinformatics/article/39/6/btad355/7186502',
        doi='10.1093/bioinformatics/btad355',publication_status='peer-reviewed, Bioinformatics 2023',
        metrics_verified='primary random-split results; five random splits',
        comparison_group='different_random_80_10_10',
        split_note='TDC random 80/10/10, approximately 24044/3006/3006; not the canonical 5010-pair test.',
        aggregation='mean/SD across random splits; not a prediction ensemble'),
    'FusionDTA':dict(year=2022,source='https://academic.oup.com/bib/article/23/1/bbab506/6470967',
        doi='10.1093/bib/bbab506',publication_status='peer-reviewed, Briefings in Bioinformatics 2022; online 2021',
        metrics_verified='primary Table 1, vanilla large model; distilled model reported separately in Table 6',
        davis={'mse':.208,'ci':.913,'ci_sd':.002,'rm2':.743,'rm2_sd':.007},
        inputs='protein sequence with pretrained ESM-1b features and ligand SMILES; attention pooling',
        pretraining='external pretrained ESM-1b; pretrained-feature provenance requires full exposure audit',
        comparison_group='protocol_unverified',
        split_note='Exact folds, metric aggregation and selection code require full audit; do not substitute later-paper reruns for original results.',
        aggregation='author-reported vanilla-model metrics; knowledge-distillation variant is a separate model'),
}

ADDITIONAL=[
    dict(name='ProSmith',year=2024,doi='10.1371/journal.pcbi.1012100',
        source='https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012100',
        publication_status='peer-reviewed, PLOS Computational Biology; 2024-05-20',
        inputs='protein and molecule language-model representations, multimodal transformer and three gradient-boosting predictors',
        pretraining='BindingDB supervised IC50 pretraining: 1039565 entries before 95/5 split; ESM/chemical pretrained representations; Davis entities excluded by authors',
        comparison_group='different_random_80_10_10',
        metrics_verified='primary Table 1 and Methods; publisher printable PDF page 8',
        davis={'mse':.186,'mse_sd':.003,'ci':.911,'ci_sd':.004,'rm2':.760,'rm2_sd':.004},
        split_note='Five independently generated NHGNN-style 80/10/10 splits; authors explicitly state test sets differ from historical baselines.',
        selection_policy='validation selects boosting parameters and mixture weights; train+validation refit',
        aggregation='validation-weighted mean of three complementary boosting predictions; reported metrics across five splits'),
    dict(name='MDF-DTA',year=2024,doi='10.1021/acs.jcim.4c00310',
        source='https://pubs.acs.org/doi/10.1021/acs.jcim.4c00310',
        publication_status='peer-reviewed, Journal of Chemical Information and Modeling 2024',
        metrics_verified='primary publisher Davis performance table; protocol review incomplete',
        davis={'mse':.172,'ci':.912,'rm2':.763,'aupr':.792},comparison_group='protocol_unverified',
        split_note='Exact folds, inputs, pretraining and checkpoint selection require full protocol review; own result only, not its reproduced baselines.'),
    dict(name='MFR-DTA',year=2023,doi='10.1093/bioinformatics/btad056',
        source='https://academic.oup.com/bioinformatics/article/39/2/btad056/7008321',
        publication_status='peer-reviewed, Bioinformatics 2023',metrics_verified='primary Table 5, own MFR-DTA row; protocol review incomplete',
        davis={'mse':.221,'mse_sd':.001,'ci':.905,'ci_sd':.001,'rm2':.705,'rm2_sd':.003,'aupr':.751,'aupr_sd':.003},
        inputs='protein amino-acid/word embeddings, ligand FCFPs/GNN features, and supervised protein binding-site information',
        pretraining='binding-site supervision is an additional information source; word-embedding provenance and site-label exposure remain unverified',
        comparison_group='additional_binding_site_supervision',
        selection_policy='five-fold validation within 25046 training pairs, following DeepDTA; reported test metrics average five trained models; exact checkpoint-selection code not audited',
        aggregation='mean of test metrics from five trained models; prediction averaging is not established by the paper',
        split_note='Primary Table 4 gives 25046 training and 5010 test pairs. Exact pair hashes and site-label exposure remain unverified; protocol review incomplete.',
        protocol_sources=['https://pmc.ncbi.nlm.nih.gov/articles/PMC9900210/',
            'https://academic.oup.com/bioinformatics/article/39/2/btad056/7008321'],
        official_code='https://github.com/JU-HuaY/MFR'),
    dict(name='ADiT',year=2026,source='https://openreview.net/pdf/28a246f5e987ef6e4f50b521ea7f52d4878ea30d.pdf',
        publication_status='ICLR 2026 publication version',comparison_group='additional_experimental_3D_and_alternate_split',
        inputs='all-atom biomolecular structures',split_note='Primary paper describes random 24044/3005/3005 Davis split, five random splits; not the canonical fixed test.',
        metrics_verified='numeric Davis result not yet verified; intentionally withheld'),
    dict(name='FusionDTA (KD, large)',year=2022,doi='10.1093/bib/bbab506',
        source='https://academic.oup.com/bib/article/23/1/bbab506/6470967',
        publication_status='peer-reviewed, Briefings in Bioinformatics 2022',metrics_verified='primary Table 6, KD + FusionDTA large-scale',
        davis={'mse':.205,'ci':.914},inputs='sequence and ligand SMILES; attention with teacher knowledge distillation',
        pretraining='pretrained ESM-1b and teacher/student distillation; exposure requires separate audit',
        split_note='Separate model from vanilla FusionDTA; exact folds and selection unverified.',comparison_group='protocol_unverified'),
    dict(name='MLDTA',year=2026,doi='10.1007/s12539-026-00813-y',
        source='https://pubmed.ncbi.nlm.nih.gov/41784765/',publication_date='2026-03-05',
        publication_status='peer-reviewed, Interdisciplinary Sciences; online ahead of print',
        inputs='structural features, Geary autocorrelation, tripeptide composition and five auxiliary DTA predictive modules',
        aggregation='dynamic attention fusion of representations and auxiliary predictions; exact ensemble fitting protocol unverified',
        split_note='Primary abstract reviewed; full numeric tables and split/selection protocol not yet verified; no numerical comparison.'),
    dict(name='PCIM-DTA',year=2026,doi='10.1093/bioinformatics/btag646',publication_date='2026-08-31',
        source='https://academic.oup.com/bioinformatics/article/42/9/btag646/8776791',
        official_code='https://github.com/1322469934/PCIM-DTA',publication_status='peer-reviewed, Bioinformatics 2026',
        inputs='GIN ligand graph with RDKit ETKDG/MMFF94 3D conformer and ESM-2 protein features; conditional cross-attention/gating',
        pretraining='pretrained ESM-2 and drug encoder; exact corpus exposure unverified',
        selection_policy='validation-only tuning and early stopping, patience 10; five independent runs per primary section 3.3',
        split_note='Warm and several cold settings; exact warm split identity not verified; warm numeric result withheld pending extraction.',
        comparison_group='computed_3D_and_unverified_split'),
]


def apply(entries):
    for name,amendment in CORE.items():
        entries[name]={**entries.get(name,{}),**amendment,'name':name}
    for item in ADDITIONAL:entries[item['name']]={**entries.get(item['name'],{}),**item}
    graph_values={'GCN':(.254,.880),'GAT':(.232,.892),'GAT_GCN':(.245,.881),'GIN':(.229,.893)}
    for name,item in entries.items():
        if name.startswith('GraphDTA'):
            variant=next((v for v in graph_values if name==f'GraphDTA ({v})'),'GIN')
            mse,ci=graph_values[variant]
            item.update(source='https://academic.oup.com/bioinformatics/article/37/8/1140/5942970',
                metrics_verified='primary Table 2; own GraphDTA variant',davis={'mse':mse,'ci':ci},
                publication_status='peer-reviewed, Bioinformatics 2021; online 2020',
                aggregation='author-reported variant result; no prediction ensemble established')
        item['canonical_method']=('GraphDTA (GIN)' if name=='GraphDTA' else
            'DeepDTA' if name.startswith('DeepDTA (CNN + CNN') else
            'WideDTA' if name.startswith('WideDTA (') else
            'MT-DTI' if name.startswith('MT-DTI (') else name)
        item['include_primary_numeric_comparison']=item['canonical_method']==name and item.get('metrics_verified','').lower().startswith('primary')
        item['reviewed_at']='2026-10-17' if item.get('metrics_verified','').lower().startswith('primary') else None
    return entries
