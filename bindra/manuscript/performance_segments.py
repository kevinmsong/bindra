"""Compile deterministic prefixes while leaving dropout and parameter names intact."""
import torch
from torch import nn


def _prefix(adapter, x):
    return adapter.projection(adapter.input_norm(x))


def _ff_prefix(sequence, x):
    return sequence[1](sequence[0](x))


def enable_segments(model, *, backend='inductor', device='cuda', validate=True):
    from bindra.fusion.adapters import FeatureAdapter
    original_names = tuple(model.state_dict())
    records = []
    restorers = []
    def gated(name, function, parameters, width, rank):
        compiled = torch.compile(function, backend=backend, fullgraph=True, dynamic=True)
        if validate:
            shape = (2, 17, width) if rank == 3 else (4, width)
            x = torch.randn(shape,device=device,requires_grad=True)
            variables = (x,)+tuple(p for p in parameters if p.requires_grad)
            # FP32 numerical gate, matching the existing score compiler.
            reference = function(x)
            expected = torch.autograd.grad(reference.sum(),variables)
            actual = compiled(x)
            received = torch.autograd.grad(actual.sum(),variables)
            torch.testing.assert_close(actual,reference,atol=1e-4,rtol=1e-4)
            for a,b in zip(received,expected):
                torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-4)
        records.append({'module':name,'passed':True})
        return compiled
    for name, module in list(model.named_modules()):
        original = module.forward
        try:
            if isinstance(module, FeatureAdapter):
                if not any(p.requires_grad for p in module.parameters()):
                    continue
                function = lambda x,m=module: _prefix(m,x)
                parameters = tuple(module.input_norm.parameters())+tuple(module.projection.parameters())
                compiled = gated(name,function,parameters,module.input_dim,3)
                def forward(x,m=module,f=compiled):
                    if x.shape[-1] != m.input_dim:
                        raise ValueError('adapter input width mismatch')
                    return m.output_norm(m.dropout(f(x)))
                module.forward = forward
            elif isinstance(module,nn.Sequential) and len(module)==5 and isinstance(module[0],nn.Linear) and isinstance(module[1],nn.GELU) and isinstance(module[2],nn.Dropout) and isinstance(module[3],nn.Linear) and isinstance(module[4],nn.Dropout):
                function = lambda x,m=module: _ff_prefix(m,x)
                compiled = gated(name,function,tuple(module[0].parameters()),module[0].in_features,3)
                def forward(x,m=module,f=compiled):
                    return m[4](m[3](m[2](f(x))))
                module.forward = forward
            else:
                continue
            restorers.append((module,original))
        except Exception as error:
            module.forward = original
            records.append({'module':name,'passed':False,'reason':f'{type(error).__name__}: {error}'})
    if tuple(model.state_dict()) != original_names:
        raise RuntimeError('compilation changed checkpoint parameter names')
    return records, restorers


def restore_segments(restorers):
    for module,original in restorers:
        module.forward = original
