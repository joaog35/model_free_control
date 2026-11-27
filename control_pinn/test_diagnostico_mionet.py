"""General nonlinear continuation diagnostic: time, discount, terminal and gradient."""
import unittest
import torch
from diagnostico_mionet import continuation_comparison

class DiagnosticTests(unittest.TestCase):
    def test_nonlinear_window_and_relative_discount(self):
        z=torch.tensor([[.2],[.4]],dtype=torch.float64)
        F=lambda z,u,k:.2*z.square()+u.square()+.1*z*u+.01*k
        stage=lambda z,u,k:z.square().sum(-1)+.1*u.square().sum(-1)+.03*k
        terminal=lambda z:2*z.square().sum(-1)
        old=lambda z,k:.2*z
        weight=torch.tensor(.3,dtype=torch.float64,requires_grad=True)
        new=lambda z,k:weight*z
        delta,totals,end,prefix=continuation_comparison(z,2,6,.91,F,stage,terminal,old,new,2)
        expected=[]
        for branch in (0,1):
            state=z;cost=z.new_zeros(2)
            for k in range(2,6):
                u=(new if branch and k<4 else old)(state,k)
                cost=cost+.91**(k-2)*stage(state,u,k);state=F(state,u,k)
            expected.append(cost+.91**4*terminal(state))
        torch.testing.assert_close(delta,expected[1]-expected[0])
        self.assertGreater(float(torch.autograd.grad(delta.sum(),weight)[0].abs()),0)
        same,*_=continuation_comparison(z,2,6,.91,F,stage,terminal,old,old,2)
        torch.testing.assert_close(same,torch.zeros_like(same))
        last,totals,end,prefix=continuation_comparison(z,5,6,.91,F,stage,terminal,old,new,8)
        expected=prefix[1]+.91*terminal(end[1])-prefix[0]-.91*terminal(end[0])
        torch.testing.assert_close(last,expected)

if __name__=='__main__':unittest.main()
