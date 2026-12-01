# git_meta.py
import os, sys, json, subprocess, shlex, platform, datetime, pathlib
from src.utils import printr

def _run_git(args, cwd=None):
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return None

def get_git_info(path=None):
    """Return dict with git metadata or {} if not in a repo."""
    printr("Getting git info", flush=True)
    path = pathlib.Path(path or __file__).resolve().parent
    # Try GitPython first (nice API, optional)
    try:
        import git  # pip install GitPython
        repo = git.Repo(path, search_parent_directories=True)
        head = repo.head.commit
        branch = None
        try:
            branch = repo.active_branch.name
        except Exception:
            # detached HEAD
            branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo.working_tree_dir)
        return {
            "root": str(repo.working_tree_dir),
            "commit": head.hexsha,
            "short": head.hexsha[:7],
            "describe": _run_git(["describe", "--tags", "--dirty", "--always"], cwd=repo.working_tree_dir),
            "branch": branch,
            "dirty": repo.is_dirty(untracked_files=True),
            "commit_date": head.committed_datetime.isoformat(),
            "remote": next(iter(repo.remotes[0].urls), None) if repo.remotes else None,
        }
    except Exception:
        # Fallback to subprocess git
        root = _run_git(["rev-parse", "--show-toplevel"], cwd=path)
        if not root:
            # Not a git repo (maybe running from a wheel); try CI env vars as best-effort
            ci = {
                "commit": os.getenv("GITHUB_SHA") or os.getenv("CI_COMMIT_SHA"),
                "branch": os.getenv("GITHUB_REF_NAME") or os.getenv("CI_COMMIT_REF_NAME"),
                "remote": os.getenv("GITHUB_SERVER_URL"),
            }
            return {k: v for k, v in ci.items() if v}
        commit = _run_git(["rev-parse", "HEAD"], cwd=root)
        return {
            "root": root,
            "commit": commit,
            "short": _run_git(["rev-parse", "--short", "HEAD"], cwd=root),
            "describe": _run_git(["describe", "--tags", "--dirty", "--always"], cwd=root),
            "branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=root),
            "dirty": bool(_run_git(["status", "--porcelain"], cwd=root)),
            "commit_date": _run_git(["show", "-s", "--format=%cI", "HEAD"], cwd=root),
            "remote": _run_git(["config", "--get", "remote.origin.url"], cwd=root),
        }

def collect_run_metadata(extra=None, packages=("numpy", "scipy", "quspin")):
    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "argv": " ".join(shlex.quote(a) for a in sys.argv),
        "git": get_git_info(),
        "packages": {},
    }
    for name in packages:
        try:
            mod = __import__(name)
            ver = getattr(mod, "__version__", None)
        except Exception:
            ver = None
        meta["packages"][name] = ver
    if extra:
        meta["extra"] = extra
    return meta

def dump_metadata_json(path, extra=None, **kwargs):
    """Write metadata JSON next to your output."""
    meta = collect_run_metadata(extra=extra, **kwargs)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return str(path)