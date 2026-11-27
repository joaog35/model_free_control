import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from magnetic_diffusion_numeric import ProblemConfig, LinearMagneticModel, solve_magnetic_ipopt
from nonlinear_magnetic_model import (NonlinearMagneticModel,DifferentiableNonlinearMagneticModel,
                                      solve_nonlinear_ipopt,stationarity)
from magnetic_diffusion_feedback_nonlinear import (NonlinearFeedbackDeepONet,train,load_checkpoint)


class NonlinearFeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(10)
        self.problem=ProblemConfig(n_elements=4,T=.06,dt=.02,action_limit=None,
            terminal_weight=.03,gamma=.97,reference_modes=(.3,),reference_mode_numbers=(1,),
            reference_frequencies=(1.,),reference_phases=(.4,))
        self.model=NonlinearMagneticModel(self.problem,.5)
        self.plant=DifferentiableNonlinearMagneticModel(self.model)

    def test_shared_map_cost_and_linear_limit(self):
        z=self.model.initial_state()
        u=np.linspace(-.1,.2,self.model.m)
        numerical=self.model.transition(z,u,1)
        differentiable=self.plant.step(torch.tensor(z[None]),torch.tensor(u[None]),1)
        np.testing.assert_allclose(differentiable.detach().numpy()[0],numerical,atol=1e-12)
        linear=LinearMagneticModel(self.problem)
        limit=NonlinearMagneticModel(self.problem,0.)
        np.testing.assert_allclose(limit.transition(z,u,1),linear.transition(z,u,1),atol=1e-12)
        controls=np.tile(u,(self.problem.n_steps,1))
        replay=self.model.replay(controls,z)
        states=self.plant.replay(torch.tensor(z[None]),torch.tensor(controls[None]))
        np.testing.assert_allclose(states.numpy()[0],replay['X'],atol=1e-12)
        self.assertAlmostEqual(self.plant.cost(states,torch.tensor(controls[None])).item(),replay['J'],places=12)
        solution=solve_nonlinear_ipopt(self.model,z,start=1)
        self.assertLess(solution['max_dynamics_residual'],1e-9)
        self.assertAlmostEqual(solution['solver_objective'],solution['J'],places=10)
        base=solve_magnetic_ipopt(self.problem,z,start=1)
        zero=solve_nonlinear_ipopt(limit,z,start=1)
        np.testing.assert_allclose(base['U'],zero['U'],atol=1e-10)

    def test_costate_finite_difference_and_outer_gradient(self):
        initial=torch.tensor(self.model.initial_state()[None])
        controls=torch.randn(1,self.problem.n_steps,self.model.m,dtype=torch.float64)*.1
        controls.requires_grad_()
        states=self.plant.replay(initial,controls)
        direct=torch.autograd.grad(self.plant.cost(states,controls).sum(),controls)[0]
        _,g=stationarity(self.plant,states.detach(),controls.detach(),create_graph=False)
        torch.testing.assert_close(g,direct,atol=1e-11,rtol=1e-10)
        finite=np.zeros_like(g.numpy()); eps=1e-6
        for k in range(self.problem.n_steps):
            for j in range(self.model.m):
                plus=controls.detach().clone(); minus=controls.detach().clone()
                plus[0,k,j]+=eps;minus[0,k,j]-=eps
                cp=self.plant.cost(self.plant.replay(initial,plus),plus)
                cm=self.plant.cost(self.plant.replay(initial,minus),minus)
                finite[0,k,j]=float((cp-cm)/(2*eps))
        np.testing.assert_allclose(g.numpy(),finite,atol=2e-9,rtol=2e-7)
        c=json.loads(Path('config_deeponet_nonlinear_smoke.json').read_text())
        net=NonlinearFeedbackDeepONet(self.problem,c['model']).double()
        states,actions=net.feedback(self.plant,initial)
        residual,_=stationarity(self.plant,states,actions,create_graph=True)
        loss=residual.square().mean()
        gradients=torch.autograd.grad(loss,tuple(net.parameters()))
        self.assertTrue(all(torch.isfinite(v).all() for v in gradients))
        self.assertGreater(sum(v.square().sum().item() for v in gradients),1e-12)
        # Check the EXTERNAL derivative too, including nonlinear plant Hessians.
        parameter=next(net.parameters()); analytical=gradients[0][0,0].item()
        saved=parameter[0,0].item()
        values=[]
        for sign in (1,-1):
            with torch.no_grad(): parameter[0,0]=saved+sign*eps
            zz,uu=net.feedback(self.plant,initial)
            rr,_=stationarity(self.plant,zz.detach(),uu.detach(),create_graph=False)
            values.append(rr.square().mean().item())
        with torch.no_grad(): parameter[0,0]=saved
        self.assertAlmostEqual(analytical,(values[0]-values[1])/(2*eps),delta=2e-8)
        print('VERIFICATION',json.dumps(dict(max_adjoint_fd_error=float(np.max(np.abs(g.numpy()-finite))),
            max_adjoint_autograd_error=float((g-direct).abs().max()),
            outer_gradient_analytical=analytical,outer_gradient_fd=(values[0]-values[1])/(2*eps))),flush=True)

    def test_cpu_pipeline_positive_weight_dagger_reload_map(self):
        config=json.loads(Path('config_deeponet_nonlinear_smoke.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            result=train(config,directory)
            net,plant,model,saved=load_checkpoint(Path(directory)/'best.pt','cpu')
            self.assertEqual(saved['config']['training']['stationarity_weight'],10.)
            self.assertTrue((Path(directory)/'evaluation/test_control_map.png').exists())
            log=json.loads((Path(directory)/'training_metrics.json').read_text())
            self.assertEqual(log['aggregation'],[dict(round=1,before=6,collected=6,after=12)])
            self.assertTrue(np.isfinite(result['mean_network_cost']))
            # Box projected residual, including saturation at either bound.
            z=torch.zeros(1,plant.problem.n_steps+1,model.n,dtype=torch.float64)
            u=torch.full((1,plant.problem.n_steps,model.m),.9,dtype=torch.float64)
            residual,g=stationarity(plant,z,u,.2)
            expected=(u-(u-.2*g).clamp(-1,1))/.2
            torch.testing.assert_close(residual,expected)


if __name__=='__main__': unittest.main()
