import numpy as np
import netket as nk
import jax
import tqdm
import scipy
import jax.numpy as jnp
import matplotlib.pyplot as plt
from src.operator import FermiHubbardJax
import os, sys
import pandas as pd
import scienceplots
import json

plt.style.use('science')

plt.rcParams['text.usetex'] = True

from cycler import cycler
from matplotlib import pyplot as plt

plt.rcParams['axes.prop_cycle'] = cycler('color', plt.get_cmap('tab20').colors)

folder = "hpc-runs/thermal"


markersize = 1


def all_eq(*args):
    args = [("" if a is None else a) for a in args]
    return all(a == args[0] for a in args)

def diff_str(*args):
    args = [str(a) for a in args]
    return r"         ***" + " <-> ".join(args) + " ***"

def make_str(*args):
    if all_eq(*args):
        return ""
    else:
        print("NOT THE SAME")
        return diff_str(*args)

def none_to_nan(x):
    return np.array([(np.nan if a is None else a) for a in x])

def weighted_avg_and_std(values, weights):
    """
    Return the weighted average and standard deviation.

    They weights are in effect first normalized so that they 
    sum to 1 (and so they must not all be 0).

    values, weights -- NumPy ndarrays with the same shape.
    """
    average = np.average(values, weights=weights)
    # Fast and numerically precise:
    variance = np.average((values-average)**2, weights=weights)
    return (average, np.sqrt(variance))


def _unravel(x, to_array=True, cplx=False):
    if isinstance(x, dict):
        if "real" in x:
            if cplx and "imag" in x:
                r = _unravel(x["real"])
                i = _unravel(x["imag"])
                return [x + 1j*y for x,y in zip(r,i)]
            else:
                return _unravel(x["real"])
        elif "value" in x:
            return _unravel(x["value"])
    else:
        return np.array(x) if to_array else x
        

def compute_thermal_O(df):
    Es = np.array(df["E"].values)
    Ns = np.array(df["N"].values)
    # return (Es*Ns**2).mean() / (Ns**2).mean()
    weights = np.abs(Ns)**2
    weights /= np.mean(weights)
    return weighted_avg_and_std(Es, weights)

def energy_scale(U, t=1):
    return 4*t**2/U


def plot_specific_heat(exp_name, use_variance=True):
    exp_config, _, data = load_exp_data(exp_name, verbose=False)
    df = []
    # ONLY DATA2 HAS MEANING!
    # for data in [data1, data2]:
    if data is None:
        return
    E = np.array(data["ham_t"]["Mean"]["real"])
    varH = np.array(data["ham_t"]["Variance"])
    t = np.array(data["ham_t"]["iters"])
    df.append(pd.DataFrame({
        "t" : t,
        "beta" : 2*t,
        "Temp" : 1/(2*t),
        "varH" :  varH,
        "E" : E,
    }))
    df = pd.concat(df)
    df = df.sort_values("beta")
    df = df.reset_index(drop=True)

    if use_variance:
        plt.scatter(df.Temp, df.beta*df.varH, s=10)
    else:
        dE = df.E.values[1:] - df.E.values[:-1]
        dT = df.Temp.values[1:] - df.Temp.values[:-1]
        C = dE / dT
        plt.scatter(df.Temp, C)
    plt.show()
    

def load_qmc(L=6, n_per_spin=15, U=6.5, dt=0.01, folder="references/data", verbose=True):
    import pandas as pd
    import glob
    Nsites = L*L
    filling = n_per_spin*2/Nsites
    patt = f"complete_hubbard_square_U{U:.2f}_tp0.00_n{filling:.2}_L{L}_b*_dt{dt:.4f}-*"
    n_tot = n_per_spin*2
    if verbose:
        print(patt)
    data = []
    for exp_folder_name in glob.glob(os.path.join(folder, patt)):
        if verbose:
            print("Loading QMC =", exp_folder_name)
        # path = os.path.join(folder, exp_folder_name)
        path = exp_folder_name
        id_nr = exp_folder_name.split("-")[-1]
        path_glob = os.path.join(path, "global_stats.csv")
        df_global = pd.read_csv(path_glob, sep=" ")
        path_local = os.path.join(path, "local_stats.csv")
        df_local = pd.read_csv(path_local, sep=" ")
    
        path_meta = os.path.join(path, "model_summary.toml")
        import tomllib
        with open(path_meta, "rb") as f:
            metadata = tomllib.load(f)
        metadata_beta = metadata["beta"]
    
        def get_value_from_df(df, key):
            d = df.loc[df["MEASUREMENT"] == key]
            # if d.shape[0] > 1:
            #     print("Warning, more than one line matches:", d)
            d = d.iloc[0].to_dict()
            # print(d)
            assert d["MEASUREMENT"] == key, f"{d}"
            value = d["MEAN_R"]
            return value

        # display(df_local)
        density = get_value_from_df(df_global, "density")
        n_up = get_value_from_df(df_local, "density_up")
        # print("density = ", density, n_up)
        chemical_potential = get_value_from_df(df_global, "chemical_potential")
        onsite_energy = get_value_from_df(df_local, "onsite_energy")
        bare_hopping_energy = get_value_from_df(df_local, "bare_hopping_energy")
        hubbard_energy = get_value_from_df(df_local, "hubbard_energy")
        double_occ = get_value_from_df(df_local, "double_occ")
    
        Nparticles = density*L*L

        hopping_energy = bare_hopping_energy*Nsites*2 # two directions
        interaction_energy = hubbard_energy*Nsites

        Eshift = 0.5*U*Nparticles - 0.25*U*Nsites
        
        # energy = (onsite_energy+chemical_potential)*L*L
        # energy = onsite_energy*Nsites + chemical_potential*Nparticles
        # energy = onsite_energy*Nsites + chemical_potential*Nparticles 
        energy = hopping_energy + interaction_energy + Eshift
        # energy = (hopping_energy - interaction_energy)*2
        # print(onsite_energy, chemical_potential, Nparticles, bare_hopping_energy, hopping_energy, interaction_energy, energy)
        # print("result = ", (onsite_energy+chemical_potential)*L*L)
        data.append(
            {
                "beta" : metadata_beta,
                "energy" : energy,
                "bare_hopping_energy" : bare_hopping_energy,
                "hubbard_energy" : hubbard_energy,
                "onsite_energy" : onsite_energy,
                "Eshift" : Eshift,
                "double_occ" : double_occ,
                "E_int" : interaction_energy,
                "E_hop" : hopping_energy,
                "chemical_potential" :chemical_potential,
                "Nsites" : Nsites,
                "L" :  L,
                "U" : U,
                "filling" : filling,
                "filling_est" : density,
                "ntot" : n_tot,
                "ntot_est" : Nparticles,
                "id_nr" : id_nr,
                "filename" : exp_folder_name.split("/")[-1],
                "dt" : dt,
            }
        )
    data = pd.DataFrame(data)
    if len(data) > 0:
        data = data.sort_values("beta").reset_index(drop=True)
    return data

def load_metts(L=4, n_per_spin=7, U=6.5, folder="metts/data", verbose=True):
    # L4_Y4_N7_7_U6.5_t1.0_beta0p5_summary
    import pandas as pd
    import glob
    Nsites = L*L
    filling = n_per_spin*2/Nsites
    patt = f"L{L}_Y{L}_N{n_per_spin}_{n_per_spin}_U{U:.1f}_t1.0_beta*_summary.csv"
    n_tot = n_per_spin*2
    if verbose:
        print(patt)
    data = []
    for exp_folder_name in glob.glob(os.path.join(folder, patt)):
        if verbose:
            print("Loading METTS =", exp_folder_name)
        # path = os.path.join(folder, exp_folder_name)
        path = exp_folder_name
        df = pd.read_csv(exp_folder_name)

        data.append(df)
        # return
    df = pd.concat(data, axis=0)
    df = df.sort_values("beta")
    df = df.reset_index(drop=True)
    return df

# load_metts()

def load_tpq_quspin(L=4, n_per_spin=7, U=6.5, folder="tpq/", verbose=True):
    # L4_Y4_N7_7_U6.5_t1.0_beta0p5_summary
    import pandas as pd
    import glob
    Nsites = L*L
    filling = n_per_spin*2/Nsites
    # tpq_hubbard_L4x4_N7x7_U6.5
    patt = f"tpq_hubbard_L{L}x{L}_N{n_per_spin}x{n_per_spin}_U{U:.1f}.csv"
    n_tot = n_per_spin*2
    if verbose:
        print(patt)
    data = []
    for exp_folder_name in glob.glob(os.path.join(folder, patt)):
        if verbose:
            print("Loading METTS =", exp_folder_name)
        # path = os.path.join(folder, exp_folder_name)
        path = exp_folder_name
        df = pd.read_csv(exp_folder_name)

        data.append(df)
        # return
    df = pd.concat(data, axis=0)
    df = df.sort_values("beta")
    df = df.reset_index(drop=True)
    return df

def load_tpq_data(filename):
    df_tpq = pd.read_csv(filename)
    df_tpq = df_tpq.drop("Unnamed: 0", axis=1)
    df_tpq["E"] = df_tpq["E"].apply(lambda x: complex(x).real)
    df_tpq["N"] = df_tpq["N"].apply(lambda x: complex(x).real)
    return df_tpq

def compute_tpq_means(df_tpq):
    df_tpq_mean = []

    for b, g in df_tpq.groupby("beta"):
        Eb, sEb = compute_thermal_O(g)
        df_tpq_mean.append(
            {
                "beta" : b,
                "E" : Eb,
                "Sigma" : sEb,
            }
        )
    df_tpq_mean = pd.DataFrame(df_tpq_mean)
    return df_tpq_mean

def load_exp_config(exp_name, folder="hpc-runs/thermal", verbose=True):
    import yaml
    with open(f"{folder}/{exp_name}/config.yaml", 'r') as f:
        exp_config = yaml.safe_load(f)
        if verbose:
            print(json.dumps(exp_config, indent=4))
        prev_job_id = exp_config.get("previous_job_id", None)
        if prev_job_id is not None:
            print("Had a previous job id:", prev_job_id)
    return exp_config

def load_exp_data(exp_name, folder="hpc-runs/thermal", verbose=True, base='tevo'):
    print("Loading exp_name = ", exp_name)

    exp_config = load_exp_config(exp_name, folder=folder, verbose=verbose)

    with open(f"{folder}/{exp_name}/{base}.log", 'r') as f:
        exp_data_pt1 = json.load(f)
    
    # print(exp_data_pt1["t"]["iters"])
    
    p = f"{folder}/{exp_name}/{base}_part2.log"
    if os.path.isfile(p):
        with open(p, 'r') as f:
            exp_data_pt2 = json.load(f)
    else:
        exp_data_pt2 = None
    return exp_config, exp_data_pt1, exp_data_pt2

def load_exact(L, D, V, nf=None):
    if nf is None:
        nf = (L**D) // 2
    
    filename_exact = f"paper_data/benchmark_results_L{L}_D{D}_V{V:.1f}_nf{nf}_exact.csv"
    df_exact = pd.read_csv(filename_exact)
    df_exact = df_exact.drop("Unnamed: 0", axis=1)
    E0 = df_exact[df_exact["beta"] == -1]["E"].values[0]
    df_exact = df_exact[df_exact["beta"] != -1]
    return df_exact, E0

def load_eigvals(L, D, V, nf=None):
    if nf is None:
        nf = (L**D) // 2
    
    filename_exact = f"paper_data/benchmark_results_L{L}_D{D}_V{V:.1f}_nf{nf}_exact_eigvals.csv"
    df_exact = pd.read_csv(filename_exact)
    df_exact = df_exact.drop("Unnamed: 0", axis=1)
    return df_exact["eigvals"].values

def loop_inner(exp_name, folder, skip0=False, only0=False):
    for filename in os.listdir(f"{folder}/{exp_name}/tevo"):
        # print(filename)
        if not filename.startswith("inner"):
            continue
        t = filename.split("_")[1].replace("t","")
        t = float(t)
        if skip0 and np.isclose(t, 0):
            continue
        if only0 and not np.isclose(t, 0):
            continue
        op = int(filename.split("_")[2].replace("op","").replace(".log",""))
        with open(f"{folder}/{exp_name}/tevo/{filename}", 'r') as f:
            datainner = json.load(f)
        yield datainner, t, op
        
import numpy as np
import plotly.graph_objects as go
from collections.abc import Mapping

def plot_lines_plotly(
    series,
    x=None,
    title="Interactive lines",
    xaxis_title="x",
    yaxis_title="y",
    use_gl=True,            # use WebGL for large series
    add_log_toggle=True,    # add Linear/Log buttons
):
    """
    series:
      - dict: {label: y} or {label: (x, y)}
      - or iterable of (label, y) / (label, (x, y))
    x:
      - optional global x used for any series that only provided y
    """
    fig = go.Figure()
    Trace = go.Scattergl if use_gl else go.Scatter

    # Normalize input into an iterable of (label, x, y)
    if isinstance(series, Mapping):
        items = series.items()
    else:
        items = series

    for label, arr in items:
        if isinstance(arr, tuple) and len(arr) == 2:
            xs, ys = arr
        else:
            ys = arr
            xs = x if x is not None else np.arange(len(ys))

        fig.add_trace(
            Trace(
                x=xs,
                y=np.asarray(ys),
                mode="lines",
                name=str(label),
                hovertemplate="<b>%{fullData.name}</b><br>x=%{x}<br>y=%{y}<extra></extra>",
            )
        )

    # Layout: legend toggling, range slider, etc.
    fig.update_layout(
        title=title,
        template="plotly_white",
        hovermode="closest",  # vertical hover line shared along x
        legend=dict(orientation="h", y=1.02, x=0),
        margin=dict(l=60, r=20, t=60, b=40),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
    )
    fig.update_xaxes(rangeslider_visible=True)

    # Buttons to switch y-axis scale
    if add_log_toggle:
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    showactive=True,
                    x=0.5, xanchor="center",
                    y=1.18, yanchor="top",
                    buttons=[
                        dict(label="Linear", method="relayout", args=[{"yaxis.type": "linear"}]),
                        dict(label="Log",    method="relayout", args=[{"yaxis.type": "log"}]),
                    ],
                )
            ]
        )

    return fig

def hoover_plot_params(exp_name, op_nr=None, print_list=False, nobias=False, plot_grads=False, take_keys=None, t_range=None):
    df = []
    if take_keys is None:
        take_keys = []
    elif isinstance(take_keys, str):
        take_keys = [take_keys]

    t_min = -np.inf
    t_max = +np.inf
    if t_range is not None:
        t_min, t_max = tuple(t_range)
        
    for datainner, t, op in loop_inner(exp_name, folder, skip0=False):
        if op_nr is not None and op != op_nr:
            continue
        if t < t_min or t > t_max:
            continue
        for k in datainner.keys():
            if not plot_grads:
                if not k.startswith("vars_norms"):
                    continue
                label = k.replace("vars_norms_params/", "")
            else:
                if not k.startswith("grad_norms"):
                    continue
                label = k.replace("grad_norms_", "")    

            if len(take_keys) > 0 and all((sel not in label) for sel in take_keys):
                continue
            
            values = datainner[k]["value"]
            iters = datainner[k]["iters"]
            if isinstance(values, dict):
                values = values["real"]
            nvals = len(values)
            df.append(pd.DataFrame({
                "label" : [label]*nvals,
                "op" : [op]*nvals,
                "t": [t]*nvals,
                "iters" : iters,
                "data" : values,
            }))

    df = pd.concat(df, axis=0)
    df = df.sort_values(["t", "op", "iters"]).reset_index(drop=True)

    dataset = {}
    for k, g in df.groupby("label"):
        if nobias and k.endswith("bias"):
            continue
        dataset[k] = (np.arange(g.shape[0]), g["data"])

    fig = plot_lines_plotly(dataset, title=exp_name)
    fig.update_layout(width=800, height=2500)

    fig.show()
    
    if print_list:
        return df

# hoover_plot_params(exp_name, op_nr=None, nobias=True, plot_grads=False)

from scipy.signal import savgol_filter

def smooth_data_savgol_1(arr, span):  
    return savgol_filter(arr, span * 2 + 1, 1)

def smoothen_data(x, y):
    return smooth_data_savgol_1(y, 5)

def plot_all_infidels(exp_name, ylim=(1e-8, None), min_t=None):
    max_k = (0, 0, -np.inf)
    for datainner, t, op in loop_inner(exp_name, folder, skip0=False, only0=False):
        if min_t is not None and t < min_t:
            continue
        iters = np.array(datainner["Infidelity"]["iters"])
        values = datainner["Infidelity"]["Mean"]
        if isinstance(values, dict):
            values = values["real"]
        values = none_to_nan(values)
        plt.plot(iters / iters[-1], values)
        if np.min(values) > max_k[-1]:
            max_k = (t, op, np.min(values))
        # plt.text(1, datainner["Infidelity"]["Mean"][-1], filename)
    plt.yscale('log')
    # plt.xlim(0, 200)
    
    # last one will be highest
    plt.ylim(*ylim)
    plt.xlabel("steps")
    plt.show()
    print(max_k)
    
def plot_all_cuttings(exp_name, plot_min_values=False):
    
    shift = 0
    for k in ['x', 'y', None]:
        has_key = False
        if k is None:
            k = "n_clipped"
        else:
            k = f"n_clipped_{k}"
        for datainner, t, op in loop_inner(exp_name, folder):
            # print(datainner.keys())
            # print([a for a in datainner.keys() if "clip" in a])
            # break
            if k in datainner.keys():
                has_key = True
            else:
                continue
            # print(datainner["n_clipped"].keys())
            iters = np.array(datainner[k]["iters"])
            values = datainner[k]["value"]
            if isinstance(values, dict):
                values = values["real"]
            plt.scatter(iters / iters[-1] + shift, values)
            shift += 1
            # plt.text(1, datainner["Infidelity"]["Mean"][-1], filename)
        if has_key:
            # plt.yscale('log')
            # plt.xlim(0, 200)
            
            # last one will be highest
            # plt.ylim(1e-8, None)
            plt.xlabel("steps -- time")
            plt.ylabel(k)
            plt.show()

    if plot_min_values:
        for k in ["x", "y"]:
            has_key = False
            k = f"min_{k}_sprob"
            for datainner, t, op in loop_inner(exp_name, folder):
                # print(datainner.keys())
                if k in datainner.keys():
                    has_key = True
                else:
                    continue
                # print(datainner["n_clipped"].keys())
                iters = np.array(datainner[k]["iters"])
                values = datainner[k]["value"]
                if isinstance(values, dict):
                    values = values["real"]
                plt.scatter(iters / iters[-1] + shift, values)
                shift += 1
                # plt.text(1, datainner["Infidelity"]["Mean"][-1], filename)
            if has_key:
                plt.yscale('log')
                # plt.xlim(0, 200)
                
                # last one will be highest
                # plt.ylim(1e-8, None)
                plt.xlabel("steps -- time")
                plt.ylabel(k)
                plt.show()


def plot_dt(exp_name):
    for datainner, t, op in loop_inner(exp_name, folder):
        # print(datainner.keys())
        if "n_clipped" in datainner.keys():
            has_key = True
        else:
            continue
        # print(datainner["n_clipped"].keys())
        iters = np.array(datainner["n_clipped"]["iters"])
        values = datainner["n_clipped"]["value"]
        if isinstance(values, dict):
            values = values["real"]
        plt.scatter(iters / iters[-1] + shift, values)
        shift += 1
        # plt.text(1, datainner["Infidelity"]["Mean"][-1], filename)
    if has_key:
        # plt.yscale('log')
        # plt.xlim(0, 200)
        
        # last one will be highest
        # plt.ylim(1e-8, None)
        plt.xlabel("steps -- time")
        plt.ylabel("n_clipped")
        plt.show()
        
def plot_first_infidel(exp_name, op_nr=None):
    for datainner, t, op in loop_inner(exp_name, folder, only0=True):
        if op_nr is not None and op != op_nr:
            continue
        iters = np.array(datainner["Infidelity"]["iters"])
        values = datainner["Infidelity"]["Mean"]
        if isinstance(values, dict):
            values = values["real"]
        plt.plot(iters, values, label=f"op={op}")
        # plt.text(1, datainner["Infidelity"]["Mean"][-1], filename)
    plt.yscale('log')
    # plt.xlim(0, 200)
    plt.xlabel("Steps")
    plt.legend()
    
    # last one will be highest
    plt.show()
    
def plot_difference_infidels(exp_name):
    for datainner, t, op in loop_inner(exp_name, folder, skip0=False):
        values = datainner["Infidelity"]["Mean"]
        if isinstance(values, dict):
            values = values["real"]
        values = none_to_nan(values)
        firstI = values[0]
        # marker = 'x' if 
        plt.scatter([2*t],[firstI], c=['green', 'purple'][op])
        # interI = np.min(values[:100])
        # plt.scatter([t],[interI], c=['blue', 'red'][op], marker='x')
        minI = np.min(values)
        # print(t, op, np.min(values))
        plt.scatter([2*t],[minI], c=['blue', 'red'][op])
    plt.yscale('log')
    plt.xlabel("2*Time")
    # plt.xlim(0, 150)
    plt.xlim(0, None)
    plt.show()
    
def plot_all_difference_infidels(*exp_names, n=15, show_legend=True, final_only=False):
    df_exp = []
    for exp_name in exp_names:
        print("process = ", exp_name)
        for datainner, t, op in loop_inner(exp_name, folder, skip0=True):
            values = datainner["Infidelity"]["Mean"]
            if isinstance(values, dict):
                values = values["real"]
            values = none_to_nan(values)
            firstI = values[0]
            minI = np.min(values)
            df_exp.append({
                "exp_name" :  exp_name,
                "t" : float(t),
                "firstI" : float(firstI),
                "minI" : float(minI),
                "op" : op,
            })
    df_exp = pd.DataFrame(df_exp)
    for exp_name, g in df_exp.groupby("exp_name"):
        t = g["t"]
        firstI = g["firstI"]
        minI = g["minI"]
        if final_only:
            I = minI.values
        else:
            I = np.concatenate([firstI.values, minI.values])
            t = np.concatenate([t, t])
        plt.scatter([2*t],[I], label=exp_name[-n:], s=1)

    if show_legend:
        plt.legend()
    plt.yscale('log')
    plt.xlabel("2*Time")
    plt.ylabel("Infidel")
    # plt.xlim(0, 150)
    plt.show()
    
def plot_final_infidels(*exp_names, xlim=(0, None), include_first=False, cum=False, div_dt=False):
    for exp_name in exp_names:
        exp_config, data1, data2 = load_exp_data(exp_name, verbose=False)
        label = exp_name[-5:]
        color = None
        from collections import defaultdict
        tot_value = defaultdict(float)
        for data in [data1, data2]:
            if data is None:
                continue
            for op_nr in range(2):
                k = f"inner_loss{op_nr}"
                if k not in data:
                    continue                
                values = data[k]
                iters = values.get("iters", None)
                values = values["Mean"]
                if iters is None:
                    # print(values.keys())
                    iters = values["iters"]

                values = _unravel(values)
                # if isinstance(values, dict) and "real" in values:
                #     values = values["real"]

                iters = np.array(iters)
                dt_iters = np.array(data["dt"]["iters"])
                dt_vals = np.array(data["dt"]["value"])
                dt = np.array([dt_vals[np.argmin(np.abs(dt_iters + dt_vals - it))] for it in iters])

                keep = []
                for i, it in enumerate(iters):
                    while keep and iters[keep[-1]] >= it - 1e-9:
                        keep.pop()
                    keep.append(i)
                iters = iters[keep]
                values = values[keep]
                dt = dt[keep]

                if div_dt:
                    values = np.array(values)
                    values /= dt**2
                
                if cum:
                    values *= dt # integration
                    values = np.cumsum(values) + tot_value[(op_nr, 1)] # is zero for data1
                    tot_value[(op_nr, 1)] = values[-1]
                    
                    

                p = plt.scatter(iters*2, values, s=1, color=color, label=label)

                if color is None:
                    color = p.get_facecolors()[-1].tolist()
                if label is not None:
                    label = None

                if include_first and f"inits_inner_loss{op_nr}" in data.keys():
                    values = data[f"inits_inner_loss{op_nr}"]
                    iters = values.get("iters", None)
                    values = values["Mean"]
                    if iters is None:
                        iters = values["iters"]

                    values = _unravel(values)
                    iters = np.array(iters)
                        
                    dt_iters = np.array(data["dt"]["iters"])
                    dt_vals = np.array(data["dt"]["value"])
                    dt = np.array([dt_vals[np.argmin(np.abs(dt_iters + dt_vals - it))] for it in iters])

                    keep = []
                    for i, it in enumerate(iters):
                        while keep and iters[keep[-1]] >= it - 1e-9:
                            keep.pop()
                        keep.append(i)
                    iters = iters[keep]
                    values = np.array(values)[keep]
                    dt = dt[keep]
                    
                    if div_dt:
                        values = np.array(values)
                        values /= dt**2
                    if cum:
                        values *= dt # integration
                        values = np.cumsum(values) + tot_value[(op_nr, 0)] # is zero for data1
                        tot_value[(op_nr, 0)] = values[-1]
                    plt.scatter(iters*2, values, s=1, color=color, marker='x', alpha=0.3)

                    
    plt.xlim(*xlim)
    plt.legend()
    plt.xlabel("2*Time")
    plt.yscale('log')
    plt.show()
    
def plot_vstate_sampler_acceptance(exp_name):
    for datainner, t, op in loop_inner(exp_name, folder, skip0=True):
        if "vstate_sampler_acceptance" not in datainner:
            continue
        values = datainner["vstate_sampler_acceptance"]["value"]
        if isinstance(values, dict):
            values = values["real"]
        meanB = np.mean(values)
        # marker = 'x' if 
        plt.scatter([2*t],[meanB], c=['green', 'purple'][op])
    # plt.yscale('log')
    plt.xlabel("2*Time")
    plt.ylabel("Acceptance")
    # plt.xlim(0, 150)
    plt.show()

def plot_sample_overlap(exp_name):
    for datainner, t, op in loop_inner(exp_name, folder, skip0=True):
        if "overlap_mean" not in datainner:
            continue
        values = datainner["overlap_mean"]["value"]
        if isinstance(values, dict):
            values = values["real"]
        meanB = np.mean(values)
        # marker = 'x' if 
        plt.scatter([2*t],[meanB], c=['green', 'purple'][op])
    # plt.yscale('log')
    plt.xlabel("2*Time")
    # plt.xlim(0, 150)
    plt.show()
    
def plot_backtracks(exp_name):
    for datainner, t, op in loop_inner(exp_name, folder, skip0=True):
        values = datainner["backtrack"]["value"]
        if isinstance(values, dict):
            values = values["real"]
        meanB = np.mean(values)
        # marker = 'x' if 
        plt.scatter([2*t],[meanB], c=['green', 'purple'][op])
    # plt.yscale('log')
    plt.xlabel("2*Time")
    # plt.xlim(0, 150)
    plt.show()
    
def plot_worst_infidels(exp_name, dt_range=3e-2, lower=True):
    max_idx = (0, 0) # (time, op)
    max_infid = 0
    for datainner, t, op in loop_inner(exp_name, folder, skip0=True):
        values = datainner["Infidelity"]["Mean"]
        if isinstance(values, dict):
            values = values["real"]
        values = none_to_nan(values)
        minI = np.min(values)
        if minI > max_infid:
            max_idx = (t, op)
            max_infid = minI

    for datainner, t, op in loop_inner(exp_name, folder, skip0=True):
        if t > max_idx[0] + dt_range or t < max_idx[0] - dt_range:
            continue
        if lower and max_idx[0] > t:
            continue
        values = datainner["Infidelity"]["Mean"]
        iters = datainner["Infidelity"]["iters"]
        if isinstance(values, dict):
            values = values["real"]
        values = none_to_nan(values)
        plt.plot(iters, values)
    
    plt.title(f"t = {max_idx[0]} ({max_idx[1]})")
    plt.yscale('log')
    plt.xlabel("Time")
    # plt.xlim(0, 150)
    plt.show()

def plot_infidels_at_t(exp_name, t_target, dt_range=1e-2, lower=True, skip0=False):
    for datainner, t, op in loop_inner(exp_name, folder, skip0=skip0):
        if t > t_target + dt_range or t < t_target - dt_range:
            continue
        if lower and t > t_target:
            continue
        values = datainner["Infidelity"]["Mean"]
        iters = datainner["Infidelity"]["iters"]
        if isinstance(values, dict):
            values = values["real"]
        plt.plot(iters, values)    
    plt.yscale('log')
    plt.xlabel("Time")
    plt.title(str(t_target))
    # plt.xlim(0, 150)
    plt.show()
    
def plot_global_grad(exp_name, op_nr=None, simplify=False):
    plt.figure()
    for datainner, t, op in loop_inner(exp_name, folder, skip0=False, only0=False):
        if op_nr is not None and op != op_nr:
            continue
        values = datainner["global_dp"]["value"]
        iters = datainner["global_dp"]["iters"]
    
        if not simplify:
            iters = np.array(iters) / iters[-1]
            plt.plot(iters, values)
        else:
            p = plt.plot([t, t], [np.min(values), np.max(values)], color='blue')
            p = plt.scatter([t], [values[0]], color='red')
            # p = plt.scatter([t], [np.max(values)], color='blue')
    
    plt.yscale('log')
    plt.xlabel("Time")
    plt.ylabel("Norm")
    plt.show()
    
def plot_grads_at_t(exp_name, t_target, dt_range=1e-2, lower=True, skip0=False, ratio=False, print_list=False, op_nr=None):
    fig, axes = plt.subplots(ncols=2, figsize=(10, 4))
    max_k = ("", -np.inf)
    min_k = ("", +np.inf)
    df = []
    for datainner, t, op in loop_inner(exp_name, folder, skip0=skip0):
        if op_nr is not None and op != op_nr:
            continue

        if t > t_target + dt_range or t < t_target - dt_range:
            continue
        if lower and t > t_target:
            continue

        # for k in datainner.keys():
        #     if k.startswith("vars"):
        #         print(k)
        for k in datainner.keys():
            if not k.startswith("grad_norms"):
                continue
            vars_values = datainner[k.replace("grad_norms_", "vars_norms_params/")]["value"] 
            values = datainner[k]["value"]
            if ratio:
                values = np.array(values) / np.array(vars_values)
            iters = datainner[k]["iters"]
            p = axes[0].plot(iters, values)
            k2 = k.replace("grad_norms", "dp_norms")
            df.append({
                "k" : k,
                "op" : op,
                "min" : np.min(values),
                "max" : np.max(values),
                "t": t,
            })
            # print(k, k2, k2 in datainner.keys(), datainner.keys())
            if k2 in datainner.keys():
                values = datainner[k2]["value"]
                if ratio:
                    values = np.array(values) / np.array(vars_values)
                iters = datainner[k2]["iters"]
                axes[1].plot(iters, values, linestyle='--', color=p[-1].get_color())
                if np.max(values) > max_k[1]:
                    max_k = (k2, np.max(values))
                if np.min(values) < min_k[1]:
                    min_k = (k2, np.min(values))
                df.append({
                    "k" : k2,
                    "op" : op,
                    "min" : np.min(values),
                    "max" : np.max(values),
                    "t": t,
                })

    df = pd.DataFrame(df)
    if df.shape[0] > 0:
        df["diff"] = df["max"] - df["min"]
        df["rel_diff"] = df["diff"] / df["max"]

    for ax in axes:
        ax.set_yscale('log')
        ax.set_xlabel("Time")
        ax.set_ylabel("Norm")
        ax.set_title("t = "+ str(t_target))
        # plt.xlim(0, 150)
    plt.show()
    print("max = ", max_k[0], max_k[1])
    print("min = ", min_k[0], min_k[1])
    if print_list:
        return df
    
def plot_params_at_t(exp_name, t_target, dt_range=1e-2, lower=True, skip0=False, print_list=False, op_nr=None):
    max_k = ("", -jnp.inf)
    min_k = ("", +jnp.inf)
    df = []
    for datainner, t, op in loop_inner(exp_name, folder, skip0=skip0):
        if op_nr is not None and op != op_nr:
            continue
        if t > t_target + dt_range or t < t_target - dt_range:
            continue
        if lower and t > t_target:
            continue
        for k in datainner.keys():
            if not k.startswith("vars_norms"):
                continue
            values = datainner[k]["value"]
            iters = datainner[k]["iters"]
            if isinstance(values, dict):
                values = values["real"]
            plt.plot(iters, values)    
            if np.max(values) > max_k[1]:
                max_k = (k, np.max(values))
            if np.min(values) < min_k[1]:
                min_k = (k, np.min(values))
            df.append({
                "k" : k,
                "op" : op,
                "min" : np.min(values),
                "max" : np.max(values),
                "t": t,
            })

    df = pd.DataFrame(df)
    if df.shape[0] > 0:
        df["diff"] = df["max"] - df["min"]
        df["rel_diff"] = df["diff"] / df["max"]

    plt.yscale('log')
    plt.xlabel("Time")
    plt.title(str(t_target))
    # plt.xlim(0, 150)
    plt.show()
    print("max_k = ", max_k[0], max_k[1])
    print("min_k = ", min_k[0], min_k[1])
    if print_list:
        return df
    
def plot_key_at_t(exp_name, t_target, key, dt_range=1e-2, lower=True, skip0=False, logspace=True):
    for datainner, t, op in loop_inner(exp_name, folder, skip0=skip0):
        if t > t_target + dt_range or t < t_target - dt_range:
            continue
        if lower and t > t_target:
            continue
        if key not in datainner.keys():
            return
        values = datainner[key]
        iters = datainner[key]["iters"]
        if isinstance(values, dict) and "Mean" in values.keys():
            values = values["Mean"]
        if isinstance(values, dict) and "value" in values.keys():
            values = values["value"]
        if isinstance(values, dict) and "real" in values.keys():
            values = values["real"]
        plt.plot(iters, values)    
    if logspace:
        plt.yscale('log')
    plt.xlabel("Time")
    plt.title(str(t_target))
    plt.ylabel(key)
    # plt.xlim(0, 150)
    plt.show()
    
def plot_mean_acceptance(exp_name):
    for datainner, t, op in loop_inner(exp_name, folder):
        values = datainner["acceptance"]["value"]
        plt.scatter([2*t], [np.mean(values)])
    plt.ylim(0, None)
    plt.ylabel("Acceptance")
    plt.xlabel("2*time")
    plt.show()
    

def plot_occupations(*exp_names, double_occ=False):
    # PLOT THE EXPERIMENTAL RESULTS
    betas = []
    max_k = ("", -np.inf)
    exp_markers = ['o', 'x', 'v', 'd', '<', '>', '1', '2', '3', '4']
    exp_configs_V0 = []
    for exp_name in exp_names:
        # continue
        try:
            exp_config, exp_data_pt1, exp_data_pt2 = load_exp_data(exp_name, folder="hpc-runs/thermal", verbose=False)
            marker = exp_markers.pop(0)
            beta = exp_config["thermal"]["beta"]
            V0 = exp_config["vmc"]["V0"]
            
            Ntot = exp_config["Lx"]*exp_config["Ly"]
            Nf = exp_config["n_per_spin"]
        
            for edata in [exp_data_pt1, exp_data_pt2]:
                if edata is None:
                    continue
                for i in range(Ntot):
                    if double_occ:
                        D = np.zeros((Ntot,), dtype=float)
                        k = f"n{i}_Doublon"
                        if k not in edata:
                            continue
                        ts = np.array(edata[k]["iters"])*2
                        ns = np.array(edata[k]["Mean"])
                        if np.max(ns) > max_k[1]:
                            max_k = (exp_name, np.max(ns))
                        plt.plot(ts, ns)
                    else:
                        for a in ["", "_u", "_d"]:
                            k = f"n{i}{a}"
                            if k not in edata:
                                continue
                            ts = np.array(edata[k]["iters"])*2
                            ns = np.array(edata[k]["Mean"])
                            if np.max(ns) > max_k[1]:
                                max_k = (exp_name, np.max(ns))
                            plt.plot(ts, ns)
        except Exception as e:
            print(e)

    if Nf is None:
        Nf = Ntot // 2
    plt.axhline(Nf / Ntot, color='black', zorder=1000)
            
    
    plt.legend()
    plt.xlim(0, 2.0)
    plt.xlabel(r"$2 \tau$")
    plt.ylabel(r"$<ni>$")
    # plt.yscale('log')
    plt.ylim(0, 1)
    plt.show()
    print("max = ", *max_k)
    

def plot_dt(*exp_names):
    # PLOT THE EXPERIMENTAL RESULTS
    exp_markers = ['o', 'x', 'v', 'd', '<', '>', '1', '2', '3', '4']
    for exp_name in exp_names:
        # continue
        try:
            exp_config, exp_data_pt1, exp_data_pt2 = load_exp_data(exp_name, folder="hpc-runs/thermal", verbose=False)
            marker = exp_markers.pop(0)
            beta = exp_config["thermal"]["beta"]
            if "dt" not in exp_data_pt1:
                continue
    
            
            Ntot = exp_config["Lx"]*exp_config["Ly"]
        
            for ie, edata in enumerate([exp_data_pt1, exp_data_pt2]):
                if edata is None:
                    continue
                label = None
                if ie == 1:
                    label = exp_name[-10:]
                ts = np.array(edata[f"dt"]["iters"])*2
                ns = np.array(edata[f"dt"]["value"])
                plt.plot(ts, ns, label=label)
        except Exception as e:
            print(e)
            
        
    plt.legend()
    # plt.xlim(0, 2.0)
    plt.xlabel(r"$2 \tau$")
    plt.ylabel(r"$dt$")
    plt.yscale('log')
    # plt.ylim(0, 1)
    plt.show()
    
def inspect_difference_from_filenames(*exp_names, folder="hpc-runs/thermal", drop_if_same=False):
    exp_configs = []
    for exp_name in exp_names:
        exp_config = load_exp_config(exp_name, folder=folder, verbose=False)
        exp_configs.append(exp_config)
    return inspect_difference(*exp_configs, exp_names=exp_names, drop_if_same=drop_if_same)

def inspect_difference(*trees, exp_names=None, drop_if_same=False):
    last_tree = trees[-1]
    out = {}
    if isinstance(last_tree, dict):
        for k, v in last_tree.items():
            all_v = [t.get(k, None) for t in trees]
            diff = inspect_difference(*all_v, drop_if_same=drop_if_same)
            if isinstance(diff, str) and diff == "" and drop_if_same:
                continue
            out[k] = diff
        if exp_names is not None:
            print(make_str(*exp_names))
            out["exp_name"] = make_str(*exp_names)
        return out
    else:
        return make_str(*trees)
    
def plot_variances(*exp_datas):
    # for k in ['inner_loss0', 'inner_loss1', 'inits_inner_loss0', 'inits_inner_loss1']:
    for e in exp_datas:
        if e is None:
            continue
        print(e.keys())
        ts = e["Generator"]["iters"]
        dt = ts[1] - ts[0]
        dt2 = dt**2
        varH = np.array(e["Generator"]["Variance"])
        E = np.array(e["Generator"]["Mean"]["real"])
        vs = dt2*varH
        plt.plot(ts, vs, label="Estimated Infidel")
        vs = dt2*varH / (1 + dt2*(E**2  + varH))
        plt.plot(ts, vs, label="Estimated Infidel 2")
        plt.plot(ts, varH, label="Variance")
    plt.legend()
    plt.yscale('log')
    plt.show()
    
def plot_inits_losses(*exp_datas):
    for k in ['inits_inner_loss0', 'inits_inner_loss1']:
        for e in exp_datas:
            if e is None:
                continue
            ts = e[k]["iters"]
            vs = e[k]["Mean"]
            plt.plot(ts, vs)
    plt.legend()
    plt.ylabel("Initial inner loss (before anything)")
    plt.yscale('log')
    plt.show()
    for e in exp_datas:
        if e is None:
            continue
        ts = e["t"]["value"]
        if "dt" in e:            
            dt = e["dt"]["value"]
        else:
            dt = np.array(ts[1:]) - np.array(ts[:-1])
            # dt = np.repeat(dt, len(ts))
            ts = ts[:dt.size]
        plt.plot(ts, dt)
    plt.ylabel("DT")
    plt.show()