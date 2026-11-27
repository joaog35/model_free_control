"""Check the constitutive tangent, adjoint, and FEM resolution sensitivity."""
from dataclasses import replace
import argparse

import numpy as np
import torch

from plantas import Plant, problem, reluctivity, K1, K2, K3
from protocolo import ROOT, pilot, test_profiles, dump, profile
from executar import verification, stem_for, save_npz


def tangent_check(model, cases):
    """The weak spatial operator and its adjoint use the same symmetric tangent."""
    rng = np.random.default_rng(5102)
    g = model.difference
    material = model.material
    a_s = model.config.potential_scale
    entries = []
    for case in cases:
        z = np.array(case['z0'])
        v = rng.normal(size=model.n)
        p = rng.normal(size=model.n)
        v /= np.linalg.norm(v)
        p /= np.linalg.norm(p)
        def weak(state):
            slope = g@state/model.h
            return -(g.T@(reluctivity(a_s*slope,material)*slope))/model.config.conductivity

        b = abs(model.field(z))
        differential = reluctivity(b, material)
        if material == 'brauer':
            differential += 2*K1*K2*b**2*np.exp(K2*b**2)
        matrix = -(g.T@(differential[:,None]*g))/(model.h*model.config.conductivity)
        eps = 1e-6
        numeric = (weak(z+eps*v)-weak(z-eps*v))/(2*eps)
        exact = matrix@v
        relative = np.linalg.norm(numeric-exact)/max(np.linalg.norm(exact),1e-14)
        adj = abs(p@numeric-(matrix@p)@v)/max(np.linalg.norm(exact),1e-14)
        if max(relative,adj) > 1e-7:
            raise AssertionError((material,case['case'],relative,adj))
        entries.append(dict(case=case['case'], peak_B_T=float(b.max()), epsilon=eps,
                            relative_tangent_error=float(relative), normalized_adjoint_error=float(adj)))
    return entries


def mesh_replay(root, model, cases):
    """Keep the original P0 action as a function of physical x and t."""
    directory = root/'verificacao'
    rows = []
    for elements, dt in ((48,.02),(48,.01),(24,.005)):
        finer = Plant(replace(model.config,n_elements=elements,dt=dt), model.material)
        space_factor = finer.m//model.m
        time_factor = round(model.config.dt/dt)
        for case in cases:
            def analytic(key):
                return profile(finer,{int(k): v for k,v in case[key].items()})

            finer.reference_states[:] = analytic('reference_modes')
            z0 = analytic('initial_modes')
            for method in ('IPOPT','OCP-PINN','MIONet','Sem controle'):
                stem = stem_for(root/'dados',case['case'],method)
                if not stem.with_suffix('.npz').exists():
                    continue
                with np.load(stem.with_suffix('.npz')) as original:
                    u = np.repeat(np.repeat(original['U'],time_factor,axis=0),space_factor,axis=1)
                    entry = dict(case=case['case'],method=method,elements=elements,dt_s=dt,
                                 coarse_peak_B_T=float(abs(original['magnetic_field']).max()))
                    try:
                        result = finer.replay(u,z0)
                        field = result['magnetic_field']
                        nodes = np.pad(result['X'],((0,0),(1,1)))[::time_factor,::space_factor][:,1:-1]
                        averaged = field[::time_factor].reshape(-1,model.m,space_factor).mean(-1)
                        cost = dt*result['J']
                        if not np.isfinite(cost) or not np.isfinite(field).all():
                            raise FloatingPointError('Replay refinado não finito')
                        original_cost = model.config.dt*original['cumulative_cost'][-1]
                        entry.update(valid=True, peak_B_T=float(abs(field).max()),
                                     max_delta_z=float(abs(nodes-original['X']).max()),
                                     max_delta_B_T=float(abs(averaged-original['magnetic_field']).max()),
                                     integrated_cost=float(cost),
                                     integrated_cost_delta_pct=float(100*(cost/original_cost-1)))
                        tag = f"{stem.name}_{elements}el_{dt:g}s.npz"
                        save_npz(directory/tag, X=result['X'], U=result['U'], B=field,
                                 x=finer.x, t=finer.t, cumulative_cost=result['cumulative_cost'])
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                        entry.update(valid=False,error=str(error))
                rows.append(entry)
                print(entry,flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('material',choices=('linear','brauer'))
    parser.add_argument('--operator-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    protocol=pilot()
    root=ROOT/args.material
    folder=root/'verificacao'
    folder.mkdir(parents=True,exist_ok=True)
    model=Plant(problem(protocol['selected']['a_s']),args.material)
    cases=test_profiles(model)
    selected=[r for r in cases if r['case'] in {'caso_1','caso_4','amplitude_006','amplitude_011'}]
    dump(folder/'adjunto.json',tangent_check(model,selected))
    if not args.operator_only:
        verification(root,model,cases)
        dump(folder/'refinamento_espaco_tempo.json',mesh_replay(root,model,selected))


if __name__ == '__main__':
    main()
