import numpy as np
import jax.numpy as jnp
from pymdp.agent import Agent
from pymdp import utils
# Compare exact one-step EFE risk expression with pymdp 1.0.5
reward=jnp.array([3.,1.,4.,2.])
B=jnp.zeros((4,4,2)).at[:2,:,0].set(.5).at[2:,:,1].set(.5).at[0,0,0].set(.9).at[1,0,0].set(.1).at[2,0,1].set(.2).at[3,0,1].set(.8)
agent=Agent(A=[jnp.eye(4)],B=[B],C=[reward],policy_len=1,batch_size=1)
belief=agent.infer_states([jnp.array([0])],empirical_prior=agent.D)
q,neg_efe=agent.infer_policies(belief)
p=np.asarray(B[:,0,:]); expected=(np.asarray(reward)@p)-np.sum(p*np.log(np.maximum(p,1e-30)),axis=0)
print('pymdp policy scores',np.asarray(neg_efe))
print('analytic score utility + entropy',expected)
print('relative score difference',np.asarray(neg_efe).reshape(-1)[0]-np.asarray(neg_efe).reshape(-1)[1],expected[0]-expected[1])
np.testing.assert_allclose(np.diff(np.asarray(neg_efe).reshape(-1)),np.diff(expected),atol=2e-5)
# Verify Bayesian joint-state filtering for the toy warning model, one episode.
prior=np.array([.425,.075,.425,.075]); warn=np.array([.15,.85,.85,.85])
obs=np.stack([1-warn,warn]); d=prior*warn;d/=d.sum()
toy=Agent(A=[jnp.array(obs)],B=[jnp.eye(4)[:,:,None]],D=[jnp.array(prior)],batch_size=1)
qs=toy.infer_states([jnp.array([1])],empirical_prior=toy.D)
actual=np.asarray(qs[0]).reshape(-1,4)[-1]
print('pymdp four-state warning posterior',actual,'analytic',d)
np.testing.assert_allclose(actual,d,atol=1e-5)
print('Both numerical parity checks passed.')
