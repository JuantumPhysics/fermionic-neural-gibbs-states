import numpy as np
import numbers
import json
import sys, os
from .utils import printr
import warnings
import jax.numpy as jnp
import numpy as np
import jax
import flax

import netket as nk
from netket.stats import Stats
from .utils import sanitize_for_json


def history_to_dict(history_obj):
    """
    Recursively converts a NetKet HistoryDict or History object 
    into a plain nested dictionary of numerical values.
    """
    if hasattr(history_obj, "to_dict"):
        return history_to_dict(history_obj.to_dict())
    elif isinstance(history_obj, dict):
        return {k: history_to_dict(v) for k, v in history_obj.items()}
    elif isinstance(history_obj, (list, tuple)):
        return [history_to_dict(v) for v in history_obj]
    else:
        return history_obj



class FidelityJsonLog(nk.logging.JsonLog):
    """
    A custom JSON logger that automatically sanitizes data to prevent 
    orjson recursion errors in complex environments like Daint.
    """
    def __init__(self, *args, verbose=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._verbose = verbose

    def __call__(self, step, item, vstate=None):
        # Sanitize the item before it enters the HistoryDict
        # This ensures all history is stored as clean, unique Python primitives
        if self._verbose:
            # Convert to plain dict for readable printing
            print(f"INPUT DATA TO CALL (Step {step}):", history_to_dict(item), flush=True)
        clean_item = sanitize_for_json(item, verbose=self._verbose)
        super().__call__(step, clean_item, vstate)


    def _serialize(self, io):
        # The crash is often triggered by the 'parameters' tree in the log
        # which can be very deep. We sanitize the entire blob once here.
        # We use self._data which is the internal HistoryDict
        if self._verbose:
            # We print the raw data converted to a dict for readability
            print("INPUT DATA TO SERIALIZE:", history_to_dict(self._data), flush=True)
        
        clean_data = sanitize_for_json(self._data, verbose=self._verbose)
        
        # Write using standard json to avoid orjson environment bugs
        io.write(json.dumps(clean_data).encode('utf-8'))







def get_all_tree_iters(d):
    iters = []
    if isinstance(d, dict):
        for k, v in d.items():
            if k == "iters":
                iters.append(np.array(v))
            else:
                iters += get_all_tree_iters(v)
        return iters
    else:
        return []

def get_index_from_leafs(d, *, index):
    if isinstance(d, dict):
        # Detect a leaf time-series node: {"iters": [...], "value": [...]}
        # Index directly into "value" rather than recursing, so callers
        # get a plain scalar instead of a {"value": scalar} wrapper dict.
        if "value" in d and "iters" in d:
            return d["value"][index]
        res = {}
        for k, v in d.items():
            if k == "iters":
                continue
            res[k] = get_index_from_leafs(v, index=index)
        return res
    else:
        return d[index]
        
def get_iters_and_data_from_filename(filename, iter_max=None):
    with open(filename, 'r') as f:
        old_data = json.load(f)
    if len(old_data) == 0:
        warnings.warn("NO DATA FOUND!!!")
        return None, None
    
    all_iters = get_all_tree_iters(old_data)
    all_iters = np.concatenate(all_iters)
    all_iters = np.unique(all_iters)
    printr("Detected iters = ", all_iters, flush=True)
    if iter_max is not None:
        all_iters = all_iters[all_iters <= iter_max + 1e-8]
        printr("Cutoff iters = ", all_iters, flush=True)
    return all_iters, old_data
        
def load_and_update_dynamics_json_logger(logger, other_path=None, iter_max=None):
    """ This works only in the case when it's been passed as an actual logger in dynamics, such that iters are the time steps """
    if other_path is None:
        # take the same path, it's a restart in the same folder
        filename = logger._prefix + ".log"
    else:
        filename = other_path
        if not filename.endswith((".log", ".json")):
            filename = filename + ".log"
    printr("Loading json logger from filename = ", filename, flush=True)
    
    if not os.path.isfile(filename):
        printr("File does not exist, skip loading", flush=True)
        return logger, 0
    runtime_log = nk.logging.RuntimeLog()
    
    if not isinstance(logger, nk.logging.JsonLog):
        warnings.warn("Passed a non-jsonlogger, so this will give BS output and crash probably.")
    
    all_iters, old_data = get_iters_and_data_from_filename(filename, iter_max=iter_max)
    if all_iters is None:
        printr("No data found inside the old log file", flush=True)
        return logger, None
    else:
        print("Found data", flush=True)

    _NaN = float("NaN")
    def _maybe_item(x):
        if x is None:
            return _NaN
        elif hasattr(x, "shape") and x.shape == ():
            x = x.item()
            if x is None:
                return _NaN
            else:
                return x
        else:
            return x

    for i, it in enumerate(all_iters):
        # collect all
        it_dict = {}
        for k, v in old_data.items():
            if k == "iters":
                continue
            it_iters = get_all_tree_iters(v)
            if len(it_iters) == 0:
                continue
            it_iters = np.concatenate(it_iters)# should be just 1 term
            itemindex = np.where(np.isclose(it_iters, it))[0]
            if len(itemindex) == 0:
                continue
            else:
                itemindex = itemindex[0]
            d = get_index_from_leafs(v, index=itemindex)
            it_dict[k] = d

        for k, v in it_dict.items():
            if isinstance(v, dict):
                if "Mean" in v:
                    mean = v["Mean"]
                    if isinstance(mean, numbers.Number):
                        pass
                    elif isinstance(mean, dict) and "real" in mean:
                        mean = mean["real"] + 1j*mean["imag"]
                    else:
                        mean = mean["value"]
                    v = Stats(
                        mean=_maybe_item(mean),
                        variance=_maybe_item(v.get("Variance", _NaN)),
                        error_of_mean=_maybe_item(v.get("Sigma", _NaN)),
                        R_hat=_maybe_item(v.get("R_hat", _NaN)),
                        tau_corr=_maybe_item(v.get("TauCorr", _NaN)),
                        tau_corr_max=_maybe_item(v.get("TauCorrMax", _NaN)),
                    )
                elif "value" in v:
                    v = v["value"]
                else:
                    raise NotImplementedError(f"Todo: {v}")
            else:
                # Keep any other types (numbers, strings, None) as-is
                pass
            it_dict[k] = v
            
        if isinstance(logger, FidelityJsonLog):
            clean_it_dict = sanitize_for_json(it_dict)
            runtime_log(it, clean_it_dict)
        else:
            runtime_log(it, it_dict)
        
    # now use this to update the logger
    logger._old_step = runtime_log._old_step
    logger._data = runtime_log._data
    # logger._flush_log() # the parameters we can't do much about here, just overwrites every time
    last_iter = np.max(all_iters)
    return logger, last_iter