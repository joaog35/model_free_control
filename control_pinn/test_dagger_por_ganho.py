import unittest
import numpy as np
import torch
from dagger_por_ganho import matched_select,intervention_cost

class GainDaggerTests(unittest.TestCase):
    def test_equal_budgets_caps_and_maximum_gain(self):
        cases=np.tile(np.arange(8),4);bands=np.repeat(np.arange(4),8)
        gains=(cases+1)*(bands+1)*.01
        selected,info=matched_select(cases,bands,gains,quotas=(2,4,2,2),cap=2,seed=19)
        for indices in selected.values():
            self.assertEqual(len(set(indices.tolist())),10)
            self.assertEqual(np.bincount(bands[indices],minlength=4).tolist(),[2,4,2,2])
            self.assertLessEqual(np.bincount(cases[indices]).max(),2)
        self.assertGreaterEqual(gains[selected['gain']].sum(),gains[selected['uniform']].sum()-1e-10)
        again,_=matched_select(cases,bands,gains,quotas=(2,4,2,2),cap=2,seed=19)
        np.testing.assert_array_equal(selected['uniform'],again['uniform'])
        self.assertGreaterEqual(info['uniform_attempts'],1)

    def test_general_nonlinear_intervention_discount_terminal(self):
        z=torch.tensor([[.2],[.3]],dtype=torch.float64)
        sequence=torch.full((2,8,1),.15,dtype=torch.float64,requires_grad=True)
        F=lambda z,u,k:.2*z.square()+u.pow(3)+.01*k
        stage=lambda z,u,k:z.square().sum(-1)+.1*u.square().sum(-1)+.01*k
        terminal=lambda z:.3*z.square().sum(-1)
        calls=[]
        def policy(z,k):calls.append(k);return .2*z
        observed=intervention_cost(z,1,12,.93,F,stage,terminal,policy,sequence)
        self.assertEqual(calls,[9,10,11])
        expected=z.new_zeros(2);state=z
        for k in range(1,12):
            action=sequence[:,k-1] if k<9 else .2*state
            expected=expected+.93**(k-1)*stage(state,action,k);state=F(state,action,k)
        expected=expected+.93**11*terminal(state)
        torch.testing.assert_close(observed,expected)
        observed.sum().backward();self.assertGreater(float(sequence.grad.abs().sum()),0.)

if __name__=='__main__':unittest.main()
