import netket as nk
import numpy as np
import jax.numpy as jnp
import numpy as np
import jax
from functools import partial
import functools
from typing import Sequence, Optional
import netket.jax as nkjax 
from netket.utils import mpi
import tqdm
import matplotlib.pyplot as plt
from flax.traverse_util import flatten_dict
try:
    from netket.jax import sharding
except ImportError:
    pass
import json
import os, sys

def jax_has_gpu():
    try:
        _ = jax.device_put(jax.numpy.ones(1), device=jax.devices('gpu')[0])
        return True
    except:
        return False

def is_root_node():
    return jax.process_index() == 0
    
def printr(*args, **kwargs):
    is_root = is_root_node()
    if is_root:
        print(*args, **kwargs)

# def tqdm_mp(x):
#     if is_root_node():
#         return tqdm.tqdm(x)
#     else:
#         return x

# @partial(jax.jit, static_argnames=("check_leafs",))
def check_same_tree_structure(tree1, tree2, check_leafs=False):
    tree1_flat = flatten_dict(tree1)
    tree2_flat = flatten_dict(tree2)
    for k, v1 in tree1_flat.items():
        if k not in tree2_flat.keys():
            return False
        if check_leafs:
            v2 = tree2_flat[k]
            if v1 is None and v2 is not None:
                return False
            if v2 is None and v1 is not None:
                return False
            if v1 is not None and v2 is not None:
                if v1.shape != v2.shape:
                    return False
                if v1.dtype != v2.dtype:
                    return False
    return True


def info_on_grads(grads, name="grads", debug=True, indent=4):
    grad_abs = jax.tree_map(lambda x: jnp.abs(x), grads)
    grad_min = jax.tree_map(lambda x: jnp.min(x), grad_abs)
    grad_max = jax.tree_map(lambda x: jnp.max(x), grad_abs)
    grad_str = jax.tree_map(lambda xmin, xmax: f"{xmin} < {xmax}", grad_min, grad_max)
    grad_str = json.dumps(grad_str, indent=indent)
    if debug:
        jax.debug.print("{name} = \n{grads}", name=name, grads=grad_str)
    else:
        printr(f"{name} = \n{grad_str}", flush=True)

def pytree_def_string(tree, indent=4):
    # td = jax.tree_util.tree_structure(tree)
    td = jax.tree_map(lambda _: "*", tree)
    return json.dumps(td, indent=indent)

def pytree_array_string(tree, indent=4):
    def _to_str(x):
        if x is None:
            return "(NONE!)"
        else:
            return f"{x.shape}=({x.size}) -> {x.dtype}"
    td = jax.tree_map(_to_str, tree)
    return json.dumps(td, indent=indent)


def driver_info(obj, depth=None):
    if hasattr(obj, "info") and callable(obj.info):
        return obj.info(depth)
    else:
        return str(obj)

# @jax.jit 
def promote_dtypes_list(objs):
    if hasattr(objs, "dtype"):
        return objs.dtype
    else:
        dtype = objs[0].dtype
        for obj in objs[1:]:
            dtype = jnp.promote_dtypes(dtype, obj.dtype)
        return dtype

def to_tuple(maybe_iterable):
    """
    to_tuple(maybe_iterable)

    Ensure the result is iterable. If the input is not iterable, it is wrapped into a tuple.
    """
    if hasattr(maybe_iterable, "__iter__"):
        surely_iterable = tuple(maybe_iterable)
    else:
        surely_iterable = (maybe_iterable,)

    return surely_iterable

def to_list(maybe_iterable):
    """
    to_list(maybe_iterable)

    Ensure the result is iterable. If the input is not iterable, it is wrapped into a list.
    """
    if maybe_iterable is None:
        surely_iterable = []
    elif hasattr(maybe_iterable, "__iter__"):
        surely_iterable = list(maybe_iterable)
    else:
        surely_iterable = [maybe_iterable]

    return surely_iterable


def device_count():
    return sharding.device_count()

@partial(jax.jit, static_argnums=(1, 2))
def insert_and_broadcast_axis(x, axis=0, size=1):
    new_shape = (*x.shape[:axis], size, *x.shape[axis:])
    x = jnp.expand_dims(x, axis=axis)
    return jnp.broadcast_to(x, new_shape)

def print_state(vs, n=3, cutoff=None, grid=False, graph=None):
    if not vs.hilbert.is_indexable:
        return None
    psi = vs.to_array()
    return print_state_array(psi, vs.hilbert, n=n, cutoff=cutoff, grid=grid, graph=graph)

def print_state_array(psi, hilbert, n=3, cutoff=None, grid=False, graph=None):
    psi_abs = np.abs(psi)
    basis = hilbert.all_states()
    if cutoff:
        mask = psi_abs >= cutoff
        psi = psi[mask]
        psi_abs = psi_abs[mask]
        basis = basis[mask]  
    idxs = np.argsort(psi_abs)[::-1]
    idxs = idxs[:n]
    printr("-"*25, f"n_states = {hilbert.n_states}")
    for i in idxs:
        s = np.array(basis[i])
        if grid:
            assert graph is not None
            s = configuration_string(s, hilbert, graph, sep=" | ")
        printr(f"{s} : {psi[i]}   --> Psi2 = {psi_abs[i]**2}", flush=True)
        if grid:
            printr("--")
    n_rest = hilbert.n_states - idxs.size
    if n_rest > 0:
        printr(f"*({n_rest}) : cutoff = {cutoff}")
    printr("-"*25)

def configuration_string(s, hilbert, graph, sep=" | "):
    s = s.ravel()
    assert s.size == hilbert.size
    s_spin = np.split(s, hilbert.n_spin_subsectors)
    outs = _configuration_string_spinless(s_spin[0], graph)
    for si in s_spin[1:]:
        o = _configuration_string_spinless(si, graph)
        assert len(outs) == len(o)
        outs = [(f"{x}{sep}{y}") for x,y in zip(outs, o)]
    return "\n".join(outs)

def _configuration_string_spinless(s, graph):
    assert s.size == graph.n_nodes    
    s = np.rint(s.ravel()).astype(int)
    if len(graph.extent) == 1:
        return "".join(list(map(str, s)))
    elif len(graph.extent) > 2:
        raise Exception("only <=2d")
    positions = graph.positions.astype(int)
    mat = np.zeros(tuple(graph.extent), dtype=int)
    mat[positions[:,0], positions[:,1]] = s
    mat = mat.astype(str)
    mat = mat.tolist()
    out = []
    for x in mat:
        x = "".join(x)
        out.append(x)
    return out

def sparse_matrix_equal(a1, a2, eliminate_zeros=True):
    # choose a format
    if not isinstance(a1, jax.experimental.sparse.BCOO):
        a1 = a1.tocsc()
        a1.sort_indices()
    if not isinstance(a2, jax.experimental.sparse.BCOO):
        a2 = a2.tocsc()
        a2.sort_indices()
    if eliminate_zeros:
        a1.eliminate_zeros()
        a2.eliminate_zeros()
    return all((np.array_equal(a1.indptr, a2.indptr),
                np.array_equal(a1.indices, a2.indices),
                np.array_equal(a1.data, a2.data)))


def mcstate_to_fullsum(vs):
    if isinstance(vs, nk.vqs.FullSumState):
        return vs
    fs = nk.vqs.FullSumState(vs.hilbert, init_fun=vs._init_fun, apply_fun=vs._apply_fun, variables=vs.variables)
    return fs

def timer_to_dict(timer, _root=True):
    d = {}
    if _root:
        d["total_overview"] = str(timer)
    for k, v in timer.sub_timers.items():
        if len(v.sub_timers) == 0:
            v = v.total
        else:
            v = timer_to_dict(v, _root=False)
        d[k] = v
    return d

def timer_to_json(timer, path, indent=4):
    printr("Outputting timer dict to:", path, flush=True)
    if is_root_node():
        dir_name = os.path.dirname(path)
        if dir_name != "":
            os.makedirs(dir_name, exist_ok=True)
        timer_dict = timer_to_dict(timer)
        with open(path, "w") as f:
            json.dump(timer_dict, f, indent=indent)

@jax.jit 
def safe_log(x):
    is_finite = x != 0
    x = jnp.where(is_finite, x, 1)
    inf_add = jnp.where(is_finite, 0, -jnp.inf)
    if not jnp.iscomplexobj(x): # save an addition or casting
        x = x + 0j
    return jnp.log(x+0j) + inf_add    

def list_along_axis(a, axis=0):
    if axis != 0:
        a = jnp.moveaxis(a, axis, 0)
    return list(a)

@jax.jit
def reim_to_complex_array(x):
    assert x.shape[-1] == 2, f"reim_to_complex_array requires last axis to be 2 = (re, im), but got {x.shape}"
    return jax.lax.complex(x[...,0], x[...,1])

@jax.jit
def dtype_double(x):
    """Promote floats to float64 and complex to complex128 across any pytree."""
    def _promote_leaf(leaf):
        arr = jnp.asarray(leaf)
        dt = arr.dtype
        if jnp.issubdtype(dt, jnp.floating):
            return arr.astype(jnp.float64)
        if jnp.issubdtype(dt, jnp.complexfloating):
            return arr.astype(jnp.complex128)
        return leaf  # keep ints/bools/others as-is
    return jax.tree_util.tree_map(_promote_leaf, x)
