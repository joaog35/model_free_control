import tempfile
import unittest
from pathlib import Path
import torch
from intervencoes_mionet import intervention_returns
from mionet_hamiltonian import HamiltonianRound,ScalarValue
from mionet_dagger import checkpoint_sha

class CurrentExperimentsTests(unittest.TestCase):
    def test_blocks_nonlinear_absolute_time_relative_discount_terminal(self):
        state=torch.tensor([[.2],[.4]],dtype=torch.float64)
        F=lambda z,u,k:.2*z.square()+u.pow(3)+.01*k
        ell=lambda z,u,k:z.square().sum(-1)+.1*u.square().sum(-1)+.02*k
        terminal=lambda z:2*z.square().sum(-1)
        policy=lambda z,k:.1*z
        controls=torch.full((2,7,1),.3,dtype=torch.float64)
        result=intervention_returns(state,3,10,.91,F,ell,terminal,policy,controls)
        expected=[]
        for branch in (0,1,2):
            z=state;cost=z.new_zeros(2)
            for k in range(3,10):
                u=controls[:,k-3] if (branch==2 or branch==1 and k==3) else policy(z,k)
                cost=cost+.91**(k-3)*ell(z,u,k);z=F(z,u,k)
            expected.append(cost+.91**7*terminal(z))
        torch.testing.assert_close(result,torch.stack(expected))
        # The same start is used independently; one-step is not added to eight-step.
        self.assertFalse(torch.allclose(result[1],result[2]))
        identical=[];z=state
        for k in range(3,10):
            action=policy(z,k);identical.append(action);z=F(z,action,k)
        reference_sequence=torch.stack(identical,1)
        same=intervention_returns(state,3,10,.91,F,ell,terminal,policy,reference_sequence)
        torch.testing.assert_close(same[0],same[1]);torch.testing.assert_close(same[0],same[2])

    def test_selected_critic_does_not_follow_last_critic(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);actor=root/'mionet.pt';torch.save({'best_epoch':130},actor)
            round_=HamiltonianRound.__new__(HamiltonianRound)
            round_.directory=root;round_.source_sha='reference_sha';round_.settings={'width':4}
            round_.value=ScalarValue(2,3,4);round_.logs=[{'epoch':130}]
            round_.save_selected(actor,130,130)
            saved=torch.load(root/'value_critic_selected.pt',weights_only=True)
            with torch.no_grad():
                for p in round_.value.parameters():p.add_(5.)
            reloaded=torch.load(root/'value_critic_selected.pt',weights_only=True)
            self.assertEqual(reloaded['actor_sha'],checkpoint_sha(actor))
            self.assertEqual(reloaded['actor_epoch'],130)
            for name,tensor in saved['state_dict'].items():torch.testing.assert_close(tensor,reloaded['state_dict'][name])
            self.assertFalse(torch.equal(next(round_.value.parameters()),saved['state_dict']['net.0.weight']))

if __name__=='__main__':unittest.main()
