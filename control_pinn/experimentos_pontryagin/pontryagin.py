"""Continuous Hamiltonian OCP-PINN with a feasible FEM replay."""
from dataclasses import asdict, replace
from time import perf_counter
import argparse

import numpy as np
import torch

from plantas import Plant, problem, K1, K2, K3
from protocolo import ROOT, pilot, test_profiles, dump, sha
from executar import save_npz, stem_for
from magnetic_diffusion_ocp_pinn import OCPPINN, TrainingConfig, _control_grid, _grid_prediction

NAMES = ('state', 'adjoint', 'optimality', 'initial', 'terminal')
WEIGHTS = (1., 5., 2., 10., 10.)
SEED = 817
DIAGNOSTIC_SEED = 272097
SPATIAL = tuple(range(1, 7))
TEMPORAL_HZ = (.125, .25, .5)


def derivative(value, coordinates):
    return torch.autograd.grad(value, coordinates, torch.ones_like(value), create_graph=True)[0]


class HamiltonianPINN(OCPPINN):
    def __init__(self, problem, training, material):
        super().__init__(problem, training)
        self.material = material

    def _raw(self, coordinates):
        # Retain the established Fourier frequencies and raw coordinates.
        # Order the encoded columns as raw, cos(Omega), sin(Omega).
        features = self.feature_map(coordinates)
        n = len(SPATIAL)
        return self.network(torch.cat((features[:, :2], features[:, 2+n:2+2*n],
            features[:, 2+2*n+len(TEMPORAL_HZ):], features[:, 2:2+n],
            features[:, 2+2*n:2+2*n+len(TEMPORAL_HZ)]), dim=1))

    def residuals(self, points=None, initial_coordinates=None):
        points = self.training_points if points is None else points
        c = self.problem
        xt = points.coordinates.detach().requires_grad_(True)
        z, p, u = self(xt)
        dz = derivative(z, xt)
        dp = derivative(p, xt)
        zx = dz[:, :1]
        px = dp[:, :1]
        if self.material == 'brauer':
            kb2 = K2*(c.potential_scale*zx).square()
            exponential = K1*torch.exp(kb2)
            nu = exponential + K3
            differential = exponential*(1+2*kb2) + K3
            z_flux_x = derivative(nu*zx, xt)[:, :1]
            p_flux_x = derivative(differential*px, xt)[:, :1]
            zxx = derivative(zx, xt)[:, :1]
        else:
            zxx = derivative(zx, xt)[:, :1]
            z_flux_x = 400*zxx
            p_flux_x = 400*derivative(px, xt)[:, :1]
        target = self.reference_derivatives(xt)
        c_b = self.kappa*c.length**2
        state = dz[:, 1:] - z_flux_x/c.conductivity - self.input_rate*(u+points.forcing)
        adjoint = (-c.T*dp[:, 1:] - (c.T/c.conductivity)*p_flux_x
                   - 2*c.q_potential*(z-target['state']) + 2*c_b*(zxx-target['state_xx']))
        optimality = u-self.projected_control(p)
        x_end = points.terminal_x
        end = torch.stack((x_end, torch.full_like(x_end,c.T)), 1).requires_grad_(True)
        z_end, p_end = self.fields(end)
        z_end_xx = derivative(derivative(z_end, end)[:, :1], end)[:, :1]
        r_end = self.reference_derivatives(end)
        terminal = p_end - 2*self.terminal_factor*(
            c.q_potential*(z_end-r_end['state']) - c_b*(z_end_xx-r_end['state_xx']))
        if initial_coordinates is None:
            initial_coordinates, initial_values = self.initial_coordinates, self.initial_values
        else:
            modes = self._tensor(c.initial_mode_numbers)
            coefficients = self._tensor(c.initial_modes)
            initial_values = (torch.sin(initial_coordinates[:, :1]*modes*np.pi/c.length)
                              @ coefficients[:, None])
        initial = self.fields(initial_coordinates)[0]-initial_values
        return dict(zip(NAMES, (c.T*state/self.state_residual_scale,
            adjoint/self.adjoint_residual_scale, optimality/self.control_scale,
            initial/self.state_scale, terminal/self.adjoint_scale)), data=z.new_zeros(1))


def diagnostics(net, points, seed):
    c = net.problem
    initial_x = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed+2).draw(
        256, dtype=torch.float64).numpy()*c.length
    initial_grid = net._tensor(np.column_stack((initial_x, np.zeros_like(initial_x))))
    errors = net.residuals(points, initial_grid)
    scales = (net.state_residual_scale/c.T, net.adjoint_residual_scale, net.control_scale,
              net.state_scale, net.adjoint_scale)
    arrays, detail = {}, {}
    for name, scale in zip(NAMES, scales):
        value = errors[name].detach().cpu().numpy().ravel()
        arrays[name] = value
        detail[name] = dict(normalized_rmse=float(np.sqrt(np.mean(value**2))),
                            raw_rmse=float(scale*np.sqrt(np.mean(value**2))),
                            raw_linf=float(scale*abs(value).max()))
    boundary_t = net._tensor(np.linspace(0, c.T, 257))
    z, p = net.fields(torch.cat([torch.stack((torch.full_like(boundary_t, x), boundary_t),1)
                                 for x in (0.,c.length)]))
    detail['boundary'] = dict(z_linf=float(z.detach().abs().max()),
                              P_linf=float(p.detach().abs().max()))
    arrays.update(coordinates=points.coordinates.cpu().numpy(), terminal_x=points.terminal_x.cpu().numpy(),
                  initial_coordinates=initial_grid.cpu().numpy())
    return detail, arrays


def train(net, stem):
    cfg = net.training_config
    parameters = tuple(net.parameters())
    started = perf_counter()
    hist, best_score, best, selected = [], float('inf'), None, None

    def snapshot():
        return {k: v.detach().cpu().clone() for k,v in net.state_dict().items()}

    def record(phase, step, gradient=None):
        nonlocal best_score, best, selected
        loss, pieces = net.loss()
        val, terms = net.loss(net.validation_points)
        row = dict(phase=phase, step=step, elapsed_s=perf_counter()-started,
                   loss=float(loss.detach()), validation_loss=float(val.detach()),
                   gradient_linf=gradient)
        row.update({k:float(v.detach()) for k,v in pieces.items()})
        row.update({f'validation_{k}':float(v.detach()) for k,v in terms.items()})
        if not np.isfinite(row['validation_loss']):
            raise FloatingPointError('Perda de seleção PINN não finita')
        hist.append(row)
        if row['validation_loss'] < best_score:
            best_score, best, selected = row['validation_loss'], snapshot(), row
            torch.save(best, stem.with_suffix('.pt'))
        print(stem.name, row, flush=True)
        dump(stem.with_name(stem.name+'_historico.json'), hist)

    def gradient():
        return float(torch.stack([p.grad.detach().abs().max() for p in parameters]).max())

    adam = torch.optim.Adam(parameters, lr=cfg.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        adam, T_max=cfg.adam_epochs, eta_min=cfg.final_learning_rate)
    record('initial',0)
    for epoch in range(1,cfg.adam_epochs+1):
        if epoch > 1 and (epoch-1)%cfg.resample_every == 0:
            net.resample(cfg.seed+epoch)
        adam.zero_grad(set_to_none=True)
        loss, _ = net.loss()
        loss.backward()
        adam.step()
        schedule.step()
        if epoch % cfg.log_every == 0 or epoch == cfg.adam_epochs:
            record('adam',epoch,gradient())
    net.load_state_dict(best)
    net.resample(cfg.seed+50000)
    # Periodic accepted-iterate checkpoints. Each chunk keeps one L-BFGS history.
    chunk = 150
    solver = torch.optim.LBFGS(parameters, lr=1., max_iter=chunk, max_eval=2*chunk,
                               history_size=cfg.lbfgs_history, tolerance_grad=1e-10,
                               tolerance_change=1e-14, line_search_fn='strong_wolfe')

    def closure():
        solver.zero_grad(set_to_none=True)
        loss, _ = net.loss()
        loss.backward()
        return loss

    reason = 'limite_iteracoes'
    state = solver.state[parameters[0]]
    for _ in range(cfg.lbfgs_steps//chunk):
        before = state.get('n_iter',0)
        evaluations = state.get('func_evals',0)
        solver.step(closure)
        final = float(closure().detach())
        current_grad = gradient()
        if not np.isfinite(final) or not np.isfinite(current_grad):
            reason = 'parada_nao_finita'
            break
        record('lbfgs', state['n_iter'], current_grad)
        if current_grad <= 1e-10:
            reason = 'gradiente_atingido'
            break
        if state['n_iter']-before < chunk and state['func_evals']-evaluations < 2*chunk:
            reason = 'parada_lbfgs'
            break
    if state.get('n_iter',0) < cfg.lbfgs_steps and reason == 'limite_iteracoes':
        reason = 'limite_avaliacoes'
    net.load_state_dict(best)
    return dict(status=reason, iterations=state.get('n_iter',0), closure_calls=state.get('func_evals',0),
                training_s=perf_counter()-started, selected=selected, grad_linf=current_grad)


def run_case(model, case, device, destination):
    stem = stem_for(destination, case['case'], 'OCP-PINN')
    marker = stem.with_suffix('.json')
    if marker.exists() and stem.with_suffix('.npz').exists():
        return
    c = model.config
    initial = {int(k):v for k,v in case['initial_modes'].items()} or {1:0.}
    ref = {int(k):v for k,v in case['reference_modes'].items()}
    c = replace(c, initial_modes=tuple(initial.values()), initial_mode_numbers=tuple(initial),
                reference_modes=tuple(ref.values()), reference_mode_numbers=tuple(ref))
    cfg = TrainingConfig(adam_epochs=3000, lbfgs_steps=900, n_physics=1024, n_terminal=64,
        n_initial=128, validation_physics=2048, validation_terminal=128, log_every=100,
        device=device, seed=SEED, state_weight=WEIGHTS[0], adjoint_weight=WEIGHTS[1],
        optimality_weight=WEIGHTS[2], initial_weight=WEIGHTS[3], terminal_weight=WEIGHTS[4],
        fourier_spatial_modes=SPATIAL, fourier_temporal_frequencies=TEMPORAL_HZ)
    torch.manual_seed(cfg.seed)
    net = HamiltonianPINN(c,cfg,model.material)
    physical = dict(s_z=net.state_scale,s_P=net.adjoint_scale,s_u=net.control_scale,
                    s_state=net.state_residual_scale,s_adjoint=net.adjoint_residual_scale,
                    alpha_D=net.alpha,kappa=net.kappa,beta=net.beta)
    config = dict(problem=asdict(c), training=asdict(cfg), scales=physical,
                  omega=[[j/2,0] for j in SPATIAL]+[[0,f*c.T] for f in TEMPORAL_HZ],
                  parameter_count=sum(p.numel() for p in net.parameters()),
                  diagnostic_seed=DIAGNOSTIC_SEED, material=model.material,
                  gpu=torch.cuda.get_device_name(net.reference.device) if net.reference.is_cuda else None)
    dump(stem.with_name(stem.name+'_config.json'), config)
    status = train(net, stem)
    diagnostic, residual_arrays = diagnostics(net, net.make_points(DIAGNOSTIC_SEED, validation=True), DIAGNOSTIC_SEED)
    save_npz(stem.with_name(stem.name+'_residuos.npz'), **residual_arrays)
    net.eval()
    model.reference_states[:] = case['ref']
    started = perf_counter()
    control = _control_grid(net,model.x_control,model.t[:-1])
    full_prediction, adjoint = _grid_prediction(net,model.x,model.t)
    inference = perf_counter()-started
    started = perf_counter()
    result = model.replay(control,np.array(case['z0']))
    replay_s = perf_counter()-started
    arrays = {key:result[key] for key in ('X','U','magnetic_field',
        'reference_magnetic_field','cumulative_cost','reference_states')}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise FloatingPointError('Replay não finito')
    from plantas import reluctivity
    field = arrays['magnetic_field']
    nu = reluctivity(field,model.material)
    save_npz(stem.with_suffix('.npz'), **arrays, pinn_prediction=full_prediction[:,1:-1],
             pinn_adjoint=adjoint)
    status.update(case=case['case'], group=case['group'], method='OCP-PINN', valid=True,
                  J=result['J'], B_min_T=float(field.min()), B_max_T=float(field.max()),
                  abs_B_min_T=float(abs(field).min()), abs_B_max_T=float(abs(field).max()),
                  nu_min=float(nu.min()),nu_max=float(nu.max()),diagnostic=diagnostic,
                  training_device=str(net.reference.device),gpu=config['gpu'],inference_s=inference,
                  evaluation_s=replay_s, weights_sha256=sha(stem.with_suffix('.pt')))
    dump(marker,status)
    print(case['case'], 'completed', status, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('material',choices=('linear','brauer'))
    parser.add_argument('--device',default='auto')
    args = parser.parse_args()
    model = Plant(problem(pilot()['selected']['a_s']),args.material)
    destination = ROOT/args.material/'dados'
    destination.mkdir(parents=True,exist_ok=True)
    for case in test_profiles(model)[:4]:
        try:
            run_case(model,case,args.device,destination)
        except (RuntimeError, FloatingPointError, ValueError) as failure:
            stem = stem_for(destination,case['case'],'OCP-PINN')
            dump(stem.with_suffix('.json'), dict(case=case['case'], group=case['group'],
                 method='OCP-PINN', valid=False, status='falha', error=str(failure)))
            print(case['case'],type(failure).__name__,str(failure),flush=True)


if __name__ == '__main__':
    main()
