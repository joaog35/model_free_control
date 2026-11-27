import unittest
import torch
from mionet_hamiltonian import improvement, discrete_scores, returns_to_go
from mionet_config import resolve_mionet_config, load_mionet_config
from magnetic_diffusion_numeric import ProblemConfig, rollout_controls
from mionet_model import FeedbackPlant
import numpy as np

class HamiltonianTests(unittest.TestCase):
    def test_zero_worsening_relu_and_frozen_nonlinear_gradient(self):
        actor = torch.nn.Linear(1,1,bias=False).double()
        actor.weight.data.fill_(.4)
        critic = torch.nn.Linear(1,1,bias=False).double().requires_grad_(False)
        critic.weight.data.fill_(2.)
        z = torch.tensor([[.3],[.6]],dtype=torch.float64)
        k = torch.tensor([0,0]); u = actor(z)
        transition = lambda z,u,k: z.square()+u.square()+z*u
        stage = lambda z,u,k: u[:,0]*0 # isolate path through F and V
        value = lambda z,k: critic(z).squeeze(-1)
        terminal = lambda z,k: z.square().sum(-1)
        args = (k,transition,stage,value,terminal,3,.9)
        mean, penalty, fraction = improvement(z,u,u.detach(),*args)
        self.assertEqual(float(penalty.detach()),0.); self.assertEqual(float(mean.detach()),0.)
        mean, penalty, fraction = improvement(z,u,torch.zeros_like(u),*args)
        self.assertGreater(float(penalty.detach()),0.)
        (mean+penalty).backward()
        expected = 2*.9*2*((2*u.detach()+z)*z).mean()
        torch.testing.assert_close(actor.weight.grad.squeeze(),expected)
        self.assertIsNone(critic.weight.grad)
        # Mixed signs must be rectified BEFORE averaging.
        u = torch.tensor([[.1],[.9]],dtype=torch.float64,requires_grad=True)
        old = torch.tensor([[.9],[.1]],dtype=torch.float64,requires_grad=True)
        _,penalty,_ = improvement(z,u,old,k,lambda z,u,k:u,lambda z,u,k:u[:,0]*0,lambda z,k:z[:,0],terminal,3,1.)
        self.assertAlmostEqual(float(penalty.detach()),.4)
        penalty.backward(); self.assertIsNone(old.grad)

    def test_terminal_bypasses_critic(self):
        z = torch.ones(2,1); u = torch.ones(2,1,requires_grad=True); k = torch.tensor([2,2])
        def forbidden(*args):
            raise AssertionError('critic evaluated at terminal')
        score = discrete_scores(z,u,k,lambda z,u,k:z+u,lambda z,u,k:u.square().sum(-1),forbidden,lambda z,k:3*z.square().sum(-1),3,.8)
        torch.testing.assert_close(score,torch.full((2,),10.6))
        score.sum().backward(); torch.testing.assert_close(u.grad,torch.full((2,1),11.6))

    def test_context_preserves_reference_for_mixed_terminal_batch(self):
        z = torch.zeros(3,1,dtype=torch.float64)
        u = torch.tensor([[.1],[.2],[.3]],dtype=torch.float64,requires_grad=True)
        k = torch.tensor([0,2,1]); ids = torch.arange(3)
        refs = torch.tensor([2.,3.,5.],dtype=torch.float64)
        score = discrete_scores(z,u,k,lambda z,u,k:u.square(),lambda z,u,k:u[:,0]*0,
            lambda z,k,ix:refs[ix]*z[:,0],lambda z,k,ix:10*refs[ix]*z[:,0],3,.9,context=ids)
        torch.testing.assert_close(score,torch.tensor([.018,1.08,.405],dtype=torch.float64))
        score.sum().backward()
        torch.testing.assert_close(u.grad[:,0],torch.tensor([.36,10.8,2.7],dtype=torch.float64))

    def test_returns_match_simulator_discount_and_terminal(self):
        for convention in ('sum','integral'):
            p = ProblemConfig(n_elements=6,T=.1,dt=.02,gamma=.91,cost_convention=convention,terminal_weight=.3)
            plant = FeedbackPlant(p,{'initial_points':7,'reference_points':7,'reference_times':3}).double()
            result = rollout_controls(p,np.full((p.n_steps,p.n_elements),.12))
            stage = torch.tensor(result['stage_cost'][None]*p.stage_multiplier)
            terminal = torch.tensor([plant.terminal_multiplier*plant.numerical.state_cost(result['X'][-1],p.n_steps)],dtype=torch.float64)
            values = returns_to_go(stage,terminal,p.gamma)
            self.assertAlmostEqual(float(values[0,0]),result['J'],places=10)
            for k in range(p.n_steps):
                torch.testing.assert_close(values[:,k],stage[:,k]+p.gamma*values[:,k+1])

    def test_defaults(self):
        cfg = load_mionet_config('config_mionet_full_additive.json')
        self.assertEqual(cfg['hamiltonian']['alpha'],0)
        self.assertEqual(cfg['hamiltonian']['beta'],0)
        cfg['hamiltonian']['beta']=-1
        with self.assertRaises(ValueError): resolve_mionet_config(cfg)

if __name__ == '__main__': unittest.main()
