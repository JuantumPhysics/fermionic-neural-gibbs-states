"""Compare minSR to a directly assembled weighted real-parameter QGT.

Run on CPU with the package environment and NETKET_SHARDING=0 or 1.
The residual is assumed already centered, matching the optimizer's contract.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from fidelity.src.optimizer.minsr import srt_onthefly


def model(v,x):
    w=v['params']['w']
    return (x @ w[:2] + 0.2*jnp.sin(x @ w[2:])) + 1j*(x @ w[2:] + 0.1*jnp.cos(x @ w[:2]))

def solve(a,b): return jnp.linalg.solve(a,b)

def main():
    x=jnp.array([[1.,0.],[0.,1.],[1.,1.],[-1.,1.],[0.5,-1.],[1.5,1.],[-0.3,1.2],[0.2,0.8]])
    de=jnp.array([0.2+0.1j,-0.3+0.05j,0.1-0.2j,0+0.05j,0.12+0.11j,0.2-0.02j,-0.05+0.1j,-0.27-0.19j])
    w=jnp.array([0.2,-0.1,0.15,0.3]);p={'w':w};old=jnp.array([0.01,-0.02,0.03,0.04])
    for mode in ('real','complex'):
      for weighted in (False,True):
       for momentum in (None,0.7):
        for chunk in (None,4):
         for store in (False,):
          weights=np.arange(1,9,dtype=float) if weighted else np.ones(8)
          weights/=weights.sum()
          def components(z):
              val=model({'params':{'w':z}},x)
              return jnp.stack([val.real,val.imag],axis=-1) if mode=='complex' else val.real[:,None]
          jac=np.asarray(jax.jacrev(components)(w))
          centered=jac-np.einsum('i,icp->cp',weights,jac)[None,:,:]
          design=(np.sqrt(weights)[:,None,None]*centered).reshape(-1,w.size)
          target=np.stack([np.asarray(de.real),np.asarray(de.imag)],axis=-1) if mode=='complex' else np.asarray(de.real)[:,None]
          rhs=(2*np.sqrt(weights)[:,None]*target).reshape(-1)
          mu=0 if momentum is None else momentum
          rhs-=mu*design@np.asarray(old)
          expected=design.T@np.linalg.solve(design@design.T+0.1*np.eye(len(rhs)),rhs)+mu*np.asarray(old)
          out=srt_onthefly(model,de,p,{},x,diag_shift=0.1,solver_fn=solve,mode=mode,chunk_size=chunk,log_w=jnp.log(jnp.asarray(weights)) if weighted else None,momentum=momentum,old_updates={'w':old} if momentum else None,store=store)
          actual=np.asarray(out[0]['w'])
          np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-9,err_msg=f'{mode=} {weighted=} {momentum=} {chunk=}')
    # Holomorphic complex parameters: the real-coordinate QGT must be
    # repacked into the same complex gradient convention as NetKet.
    complex_w = jnp.array([0.2+0.15j, -0.1+0.3j])
    def complex_model(v, samples):
        return samples @ v['params']['w']
    def components_complex(z):
        val = complex_model({'params': {'w': z[:2]+1j*z[2:]}}, x)
        return jnp.stack([val.real,val.imag],axis=-1)
    z=jnp.concatenate([complex_w.real,complex_w.imag])
    jac=np.asarray(jax.jacrev(components_complex)(z))
    weights=np.arange(1,9,dtype=float); weights/=weights.sum()
    design=(np.sqrt(weights)[:,None,None]*(jac-np.einsum('i,icp->cp',weights,jac)[None,:,:])).reshape(-1,4)
    target=np.stack([np.asarray(de.real),np.asarray(de.imag)],axis=-1)
    rhs=(2*np.sqrt(weights)[:,None]*target).reshape(-1)
    expected=design.T@np.linalg.solve(design@design.T+0.1*np.eye(len(rhs)),rhs)
    for store in (False,):
        out=srt_onthefly(complex_model,de,{'w':complex_w},{},x,diag_shift=0.1,solver_fn=solve,mode='complex',log_w=jnp.log(jnp.asarray(weights)),store=store)
        np.testing.assert_allclose(out[0]['w'],expected[:2]+1j*expected[2:],rtol=1e-9,atol=1e-9)
    # Check momentum feedback across successive complex-parameter updates.
    for store in (False,):
        previous = np.zeros_like(expected)
        stored_updates = None
        for iteration in range(3):
            momentum_rhs = rhs - 0.7 * design @ previous
            reference = (design.T @ np.linalg.solve(
                design @ design.T + 0.1 * np.eye(len(rhs)), momentum_rhs
            ) + 0.7 * previous)
            out = srt_onthefly(
                complex_model, de, {'w': complex_w}, {}, x,
                diag_shift=0.1, solver_fn=solve, mode='complex',
                log_w=jnp.log(jnp.asarray(weights)), momentum=0.7,
                old_updates=stored_updates, store=store,
            )
            np.testing.assert_allclose(
                out[0]['w'], reference[:2] + 1j * reference[2:],
                rtol=1e-9, atol=1e-9,
                err_msg=f'complex parameters: {store=} {iteration=}',
            )
            previous = reference
            stored_updates = out[1]
    try:
        srt_onthefly(model, de, p, {}, x, diag_shift=0.1, solver_fn=solve,
                     mode='complex', store=True)
    except NotImplementedError:
        pass
    else:
        raise AssertionError('unsupported stored variant must be rejected')
    print('Complex-parameter minSR cases match independently assembled weighted QGT')
    print('Complex-parameter momentum recurrence matches independent reference')
    print('16 minSR cases match independently assembled weighted QGT')
if __name__=='__main__': main()
