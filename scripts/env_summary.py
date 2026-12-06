"""Write a compact hardware/software summary: tables/environment.{json,txt}.

    python -m scripts.env_summary
"""
import ctypes
import json
import os
import platform
import sys
from importlib import metadata

from src import config


def ram_gb():
    try:
        if os.name == "nt":
            class MEM(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("p", ctypes.c_ulong), ("tp", ctypes.c_ulonglong),
                            ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            m = MEM(); m.l = ctypes.sizeof(MEM); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.tp / 2**30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        return None


def main():
    pk = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "matplotlib", "seaborn", "joblib", "jinja2"]
    ver = {}
    for p in pk:
        try:
            ver[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            ver[p] = "not installed"
    env = {"os": platform.platform(), "processor": platform.processor(), "logical_cpu_cores": os.cpu_count(),
           "ram_gb": ram_gb(), "python": sys.version.split()[0], "packages": ver, "global_seed": config.SEED}
    config.TABLES.mkdir(exist_ok=True)
    json.dump(env, open(config.TABLES / "environment.json", "w"), indent=2)
    txt = "\n".join([f"OS: {env['os']}", f"CPU: {env['processor']} ({env['logical_cpu_cores']} logical cores)",
                     f"RAM: {env['ram_gb']} GB", f"Python: {env['python']}", f"Seed: {env['global_seed']}",
                     "Packages: " + ", ".join(f"{k}=={v}" for k, v in ver.items())])
    (config.TABLES / "environment.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
