"""Joint final categorical draw with explicit, conservative chemistry constraints.

This is a different sampling distribution, never a repair of decoded products.
Every requested draw is retained, including infeasible connectivity failures.
Scaffold aromatic bonds are fixed; new bonds use single/double/triple categories.
This limits editable aromatic chemistry and is disclosed in the revision policy.
"""
from __future__ import annotations
import numpy as np
import torch

# Conservative maximum bond-order-plus-explicit-H budgets. Unsupported editable
# element/charge combinations are masked, not silently neutralized.
VALENCES={('C',0):4,('C',1):3,('C',-1):3,('N',0):3,('N',1):4,('N',-1):2,
          ('O',0):2,('O',1):3,('O',-1):1,('S',0):6,('S',1):5,('S',-1):5,
          ('P',0):5,('P',1):4,('P',-1):6,('F',0):1,('Cl',0):1,
          ('Br',0):1,('I',0):1,('B',0):3,('B',-1):4,('B',1):2}
ORDERS=np.array([0.,1.,2.,3.,1.5])


class ValenceConnectedDraw:
    policy='valence-connected-v1'
    def __init__(self, atom_states, support,seed_graph=None):
        self.atom_states=atom_states
        self.support=np.asarray(support,dtype=bool)
        if self.support.shape!=(len(atom_states),):raise ValueError('atom support shape mismatch')
        self.cap=np.array([VALENCES.get((e,c),-1)-h for e,c,h in atom_states],float)
        self.allowed=self.support & (self.cap>=1)
        self.allowed[0]=False
        if not self.allowed.any():raise ValueError('no supported editable atom category has available valence')
        self.failures=[]
        self.core_residual=None;self.required_ports=None
        if seed_graph is not None:
            # Aromatic 1.5 bond orders are insufficient for pyrrolic nitrogens
            # and lactams. Derive integer valence budgets from a Kekule copy of
            # the seed; the graph returned to the sampler remains aromatic.
            from rdkit import Chem
            molecule=Chem.RWMol();count=seed_graph['count'];k=seed_graph['core_count']
            for category in seed_graph['atoms'][:count]:
                element,charge,hydrogens=atom_states[int(category)]
                atom=Chem.Atom(element);atom.SetFormalCharge(charge);atom.SetNumExplicitHs(hydrogens);molecule.AddAtom(atom)
            types=(None,Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC)
            for i in range(count):
                for j in range(i+1,count):
                    category=int(seed_graph['bonds'][i,j])
                    if category:molecule.AddBond(i,j,types[category])
            molecule=molecule.GetMol();Chem.SanitizeMol(molecule)
            aromatic=[a.GetIsAromatic() for a in molecule.GetAtoms()]
            Chem.Kekulize(molecule,clearAromaticFlags=True)
            internal=np.zeros(k)
            for bond in molecule.GetBonds():
                i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
                if i<k and j<k:internal[i]+=bond.GetBondTypeAsDouble();internal[j]+=bond.GetBondTypeAsDouble()
            self.core_residual=np.maximum(self.cap[np.asarray(seed_graph['atoms'][:k],int)]-internal,0)
            self.required_ports=np.zeros(k)
            for i in range(k):
                element,charge,hydrogens=atom_states[int(seed_graph['atoms'][i])]
                if aromatic[i] and element=='N' and charge==0:
                    self.required_ports[i]=max(0,3-internal[i]-hydrogens)
                elif aromatic[i] and element not in ('C','N'):self.core_residual[i]=0

    @staticmethod
    def choose(probabilities,rng):
        p=np.asarray(probabilities,float).clip(0)
        if not np.isfinite(p).all() or p.sum()<=0:raise ValueError('empty constrained categorical support')
        return int(rng.choice(len(p),p=p/p.sum()))

    def draw_one(self,ap,bp,keep,fixed_a,fixed_b,rng):
        n=len(ap);atoms=np.zeros(n,np.int64);bonds=np.zeros((n,n),np.int64)
        for i in range(n):
            atoms[i]=fixed_a[i] if keep[i] else self.choose(ap[i]*self.allowed,rng)
        internal=keep[:,None]&keep[None,:]
        bonds[internal]=fixed_b[internal]
        residual=self.cap[atoms]-ORDERS[bonds].sum(1)
        aromatic=(bonds==4).any(1)
        # Pyrrolic/aromatic heteroatoms must not gain extra neutral substituents.
        for i in np.flatnonzero(aromatic):
            element,charge,_=self.atom_states[atoms[i]]
            if element!='C' and not (element=='N' and charge==1):residual[i]=0
        residual=np.maximum(residual,0)
        if self.core_residual is not None:residual[:len(self.core_residual)]=self.core_residual
        parent=list(range(n))
        def find(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]];i=parent[i]
            return i
        def join(i,j):parent[find(i)]=find(j)
        for i,j in zip(*np.where(np.triu(bonds>0,1))):join(i,j)
        pairs=[(i,j) for i in range(n) for j in range(i+1,n) if not internal[i,j]]
        ii=np.array([p[0] for p in pairs],int);jj=np.array([p[1] for p in pairs],int)
        orders=np.array([1,2,3])
        scores=bp[ii,jj,1:4].clip(1e-30)/(bp[ii,jj,0,None]+1e-8)
        failure=None
        if self.required_ports is not None:
            for i in np.flatnonzero(self.required_ports):
                candidates=np.flatnonzero(~keep & (residual>=1))
                if not len(candidates):
                    failure='no editable atom for required aromatic nitrogen attachment';break
                j=candidates[self.choose(bp[i,candidates,1].clip(1e-30),rng)]
                bonds[i,j]=bonds[j,i]=1;residual[i]-=1;residual[j]-=1;join(i,j)
        # Model-weighted spanning connections first. Avoid saturating a merged
        # component while other components still require attachment.
        while len({find(i) for i in range(n)})>1:
            roots=np.array([find(i) for i in range(n)]);components=len(set(roots))
            capacities={r:sum(residual[i] for i in range(n) if roots[i]==r) for r in set(roots)}
            allowed=(roots[ii]!=roots[jj])[:,None] & (np.minimum(residual[ii],residual[jj])[:,None]+1e-8>=orders)
            if components>2:
                component_budget=np.array([capacities[roots[i]]+capacities[roots[j]] for i,j in pairs])
                allowed &= component_budget[:,None]-2*orders>=1-1e-8
            weights=(scores*allowed).ravel()
            if not weights.sum():
                failure='infeasible connected graph under sampled atom valence budgets';break
            selection=self.choose(weights,rng);edge,category=selection//3,selection%3+1
            i,j=pairs[edge]
            bonds[i,j]=bonds[j,i]=category;residual[i]-=category;residual[j]-=category;join(i,j)
        # Additional edges are sampled once, with no-bond explicitly available.
        # No aromatic categories are drawn outside the preserved scaffold.
        for index in rng.permutation(len(pairs)):
            i,j=pairs[index]
            if bonds[i,j]:continue
            if min(residual[i],residual[j])<1:continue
            p=bp[i,j].copy();p[4]=0
            for category in (1,2,3):
                if min(residual[i],residual[j])+1e-8<category:p[category]=0
            if p.sum()<=0:category=0
            else:category=self.choose(p,rng)
            bonds[i,j]=bonds[j,i]=category;residual[i]-=category;residual[j]-=category
        return atoms,bonds,failure

    def __call__(self,atom_p,bond_p,mask,constraint,generator):
        if constraint is None:raise ValueError('chemistry-constrained analog sampling requires scaffold constraints')
        seed=int(torch.randint(2**31-1,(1,),device=atom_p.device,generator=generator).item())
        rng=np.random.default_rng(seed)
        ap=atom_p.float().cpu().numpy();bp=bond_p.float().cpu().numpy()
        keep=constraint.keep.cpu().numpy();fa=constraint.atoms.argmax(-1).cpu().numpy();fb=constraint.bonds.argmax(-1).cpu().numpy()
        sizes=mask.sum(1).cpu().tolist();a=np.zeros(ap.shape[:-1],np.int64);b=np.zeros(bp.shape[:-1],np.int64)
        self.failures=[]
        for row,n in enumerate(sizes):
            aa,bb,failure=self.draw_one(ap[row,:n],bp[row,:n,:n],keep[row,:n],fa[row,:n],fb[row,:n,:n],rng)
            a[row,:n]=aa;b[row,:n,:n]=bb;self.failures.append(failure)
        return (torch.nn.functional.one_hot(torch.as_tensor(a,device=atom_p.device),ap.shape[-1]).to(atom_p.dtype),
                torch.nn.functional.one_hot(torch.as_tensor(b,device=bond_p.device),bp.shape[-1]).to(bond_p.dtype))
