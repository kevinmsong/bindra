"""Correct knowledge-mass aggregation without changing any bond-map attention."""
from pathlib import Path
import shutil
import json
import numpy as np
from bindra.manuscript.artifacts import sha256,write_json,timestamp


def main():
    root=Path('runs/manuscript/20261017/ensemble-case-studies');records=[]
    for folder in sorted((root/'structures').glob('*/validation.json')):
        folder=folder.parent;masses=[]
        for member in range(1,4):
            path=folder/f'member_{member}_bond_map.npz'
            history=folder/'export_history';history.mkdir(exist_ok=True)
            previous=history/path.name
            if previous.exists():raise ValueError('bond mass migration already recorded')
            shutil.copyfile(path,previous)
            data=dict(np.load(path));original=data['by_layer_head'].copy()
            last=original[-1].mean(0)
            if not np.array_equal(last,data['matrix']):raise ValueError('stored map is not the declared last-layer mean')
            data['knowledge_mass_all_layers_legacy']=data['knowledge_mass']
            data['knowledge_mass']=np.clip(1-last.sum(1),0,None)
            data['knowledge_mass_by_layer_head']=np.clip(1-original.sum(-1),0,None)
            temporary=path.with_suffix('.tmp.npz');np.savez_compressed(temporary,**data);temporary.replace(path)
            if not np.array_equal(np.load(path)['by_layer_head'],original):raise ValueError('attention changed during mass correction')
            masses.append(data['knowledge_mass'])
            records.append({'case':folder.name,'member':member,'previous_sha256':sha256(previous),'corrected_sha256':sha256(path)})
        np.savez_compressed(folder/'ensemble_bond_knowledge_mass.npz',last_layer_mean=np.stack(masses).mean(0),member_last_layer_means=np.stack(masses))
        control_path=folder/'bond_control_reaudit.json'
        if control_path.exists():
            control=json.loads(control_path.read_text())
            for record in control['members']:
                path=folder/f"member_{record['member']}_bond_map.npz"
                record['previous_source_sha256']=record['source_sha256'];record['source_sha256']=sha256(path)
                record['source_update']='knowledge-mass metadata corrected; native attention arrays unchanged'
            write_json(control_path,control)
    write_json(root/'structures/bond_mass_export_correction.json',{'at':timestamp(),'records':records,
        'correction':'member knowledge_mass now matches the exported last-layer/mean-head matrix; original all-layer summaries retained in export_history and explicit legacy keys',
        'unchanged':'all affinity predictions, attention matrices, contacts, randomization statistics and plotted values',
        'original_validation_json_note':'mean_knowledge_attention_mass fields there refer to the original all-layer summary; use corrected numeric exports for last-layer mass'})
    print(f'corrected {len(records)} member exports; original attention retained')


if __name__=='__main__':main()
