"""Training-only, architecture-specific GPU preflight before long DTA fits."""
from __future__ import annotations
import gc,json,time
from pathlib import Path
import torch
from bindra.features.types import sequence_digest
from bindra.manuscript.artifacts import write_json,sha256,timestamp
from bindra.manuscript.protocol import SEEDS


def acceleration_equivalence(model,batch,device,out):
    """Compare fresh eager and accelerated predictions/gradients without dropout."""
    from bindra.manuscript.speed import configure_acceleration,compilation_status,runtime_policy
    requested=runtime_policy(out)
    if not requested.get('compiled_segments'):
        return {'requested':False,'passed':True,'scope':'compiled segments not requested'}
    model.eval()
    def forward_grad():
        model.zero_grad(set_to_none=True)
        predictions=model(batch).float()
        predictions.square().mean().backward()
        return predictions.detach().clone(),{n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
    reference,gradients=forward_grad()
    cpu_rng=torch.get_rng_state().clone()
    cuda_rng=torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None
    configure_acceleration(out,device)
    accelerated,new_gradients=forward_grad()
    same_keys=gradients.keys()==new_gradients.keys()
    output_diff=float((reference-accelerated).abs().max())
    norm=torch.sqrt(sum(g.square().sum() for g in gradients.values()))
    relative=float(torch.sqrt(sum((gradients[n]-new_gradients[n]).square().sum() for n in gradients))/norm.clamp_min(1e-8)) if same_keys else float('inf')
    rng_unchanged=torch.equal(cpu_rng,torch.get_rng_state()) and (cuda_rng is None or torch.equal(cuda_rng,torch.cuda.get_rng_state(device)))
    statuses=compilation_status()
    fallbacks={k:v['fallback_reason'] for k,v in statuses.items() if not v['enabled']}
    model.zero_grad(set_to_none=True)
    return {'requested':True,'backend':'torch.compile Inductor; CUDA code generation through Triton',
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'prediction_max_absolute_difference':output_diff,'gradient_global_relative_l2_difference':relative,
        'gradient_parameter_names_match':same_keys,'deterministic_operations_preserve_rng':rng_unchanged,
        'criteria':{'prediction_atol':1e-4,'gradient_relative_l2':1e-3,'rng_unchanged':True},
        'compiler_status':statuses,'compiler_fallbacks':fallbacks,
        'passed':same_keys and output_diff<=1e-4 and relative<=1e-3 and rng_unchanged,
        'scope':'fp32 evaluation-mode predictions and gradients on official training pairs; no checkpoint or architecture selection'}


def profile_training_batch(benchmark,inputs,device,out,*,architecture,protein_last_initial,ligand_pretraining=None,batch_size=64):
    from bindra.manuscript.benchmark_training import build_model
    path=Path(out)/f'production_memory_profile-{architecture}-{benchmark.name}.json'
    from bindra.manuscript.speed import runtime_policy,compilation_status
    contract={'schema':'accelerated-wider-preflight-v3','architecture_profile':architecture,'dataset_manifest':benchmark.manifest,
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'protein_initial_sha256':sha256(protein_last_initial),
        'ligand_pretraining_sha256':sha256(ligand_pretraining) if ligand_pretraining else None,
        'batch_size':batch_size,'window_token_budget':8192,'acceleration_policy':runtime_policy(out)}
    if path.exists():
        previous=json.loads(path.read_text())
        if previous.get('contract')==contract and previous.get('passed'):return previous
    train,_=benchmark.inner(0)
    chunks=inputs.batches(train,batch_size,seed=SEEDS[0])
    def size(ids):
        seqs=benchmark.frame.sequence.to_numpy()[ids];unique=set(seqs)
        windows=sum(inputs.upstream_windows.index['sequences'][sequence_digest(s)]['windows'] for s in unique)
        return len(ids)*max(map(len,seqs))+windows*min(2048,max(map(len,unique))+2)
    ids=max(chunks,key=size)
    # Restore RNG so the preflight cannot influence supervised initializations.
    with torch.random.fork_rng(devices=[device.index if device.index is not None else torch.cuda.current_device()]):
        torch.manual_seed(SEEDS[0])
        model=build_model('bindra',.1,architecture=architecture,protein_last_initial=protein_last_initial).to(device)
        if ligand_pretraining:
            weights=torch.load(ligand_pretraining,map_location='cpu',weights_only=False)
            model.backbone.ligand_encoder.module.load_state_dict(weights['model_state_dict'],strict=True)
            del weights
        numeric=acceleration_equivalence(model,inputs.batch(ids[:8],device),device,out)
        if not numeric['passed']:
            write_json(path,{'timestamp':timestamp(),'contract':contract,'equivalence_training_pairs':ids[:8].tolist(),
                'acceleration_equivalence':numeric,'passed':False})
            raise RuntimeError(f'wide-model acceleration numerical gate failed: {path}')
        model.train();opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-5,fused=True)
        targets=torch.tensor(benchmark.frame.label.to_numpy()[ids],dtype=torch.float32,device=device)
        torch.cuda.reset_peak_memory_stats(device);started=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            predictions=model(inputs.batch(ids,device)).float();loss=(predictions-targets).square().mean()
        loss.backward()
        finite=bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
        last_grads=sum(p.grad is not None and bool((p.grad!=0).any()) for p in model.protein_last.block.parameters())
        score_grads=sum(p.grad is not None and bool((p.grad!=0).any()) for p in model.score.parameters())
        if finite:opt.step()
        torch.cuda.synchronize(device);peak=torch.cuda.max_memory_allocated(device)/1024**3
        result={'timestamp':timestamp(),'contract':contract,'training_pairs':ids.tolist(),'logical_pairs':len(ids),
            'shape_selection':'maximum estimated activation size from official training pairs only; no performance selection',
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'architecture_config':model.backbone.config.to_dict(),
            'acceleration_equivalence':numeric,'equivalence_training_pairs':ids[:8].tolist(),
            'compiler_status_after_training_step':compilation_status(),
            'peak_allocated_GiB':peak,'seconds_including_batch_preparation':time.perf_counter()-started,
            'last_block_parameters_receiving_nonzero_gradient':last_grads,'score_parameters_receiving_nonzero_gradient':score_grads,
            'finite_loss_and_gradients':finite,'passed':peak<14.5 and finite and last_grads>0 and score_grads>0,
            'scope':'representative training batch, not an exhaustive worst-case memory bound'}
        del model,opt,targets,predictions,loss
    gc.collect();torch.cuda.empty_cache();write_json(path,result)
    print(f"Architecture GPU preflight: {architecture}, {benchmark.name}, {peak:.3f} GiB, passed={result['passed']}",flush=True)
    if not result['passed']:raise RuntimeError(f'architecture GPU preflight failed: {path}')
    return result
