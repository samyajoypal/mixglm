"""Run the entire single-start study sequentially on one Linux logical CPU."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from reproduction.software import grid as g, report


def pin():
    allowed = os.sched_getaffinity(0)
    job = os.getenv("SLURM_JOB_ID")
    cpu = min(allowed)
    if job:
        # Some Slurm nodes expose all CPUs even with --cpu-bind=threads.
        allocation = subprocess.check_output(["scontrol","show","job","-d",job],text=True)
        ids = re.findall(r"Nodes=(\S+) CPU_IDs=(\S+)",allocation)
        if (len(ids)!=1 or not ids[0][1].isdigit() or
                ids[0][0]!=socket.gethostname().split(".")[0]):
            raise RuntimeError(f"Expected a single local CPU assignment: {ids}")
        cpu = int(ids[0][1])
        topology = subprocess.check_output(["lscpu","-p=CPU,CORE,SOCKET"],text=True)
        logical = [line.split(",") for line in topology.splitlines() if not line.startswith("#")]
        if cpu not in allowed or any(c!=k or int(c)!=i for i,(c,k,_) in enumerate(logical)):
            raise RuntimeError("Need one logical CPU per Slurm core in CPU ID order")
        sockets = [int(s) for _,_,s in logical]
        if sockets != sorted(sockets):
            raise RuntimeError("Unexpected socket numbering")
    os.sched_setaffinity(0, {cpu})
    os.environ["PAIRED_CPU"] = str(cpu)
    topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    info = Path("/proc/cpuinfo").read_text().split("\n\n")
    model = next(a.split(":",1)[1].strip() for block in info
                 if block and int(block.splitlines()[0].split(":")[1]) == cpu
                 for a in block.splitlines() if a.startswith("model name"))
    confirm(cpu)
    if any(p["num_threads"]!=1 for p in threadpool_info()):
        raise RuntimeError("Multithreaded library")
    return dict(cpu=cpu, node=socket.gethostname(), model=model, allocated_cpu=cpu if job else None,
                job=job, python=platform.python_version(),
                pools=threadpool_info(), **{a:(topo/a).read_text().strip() for a in
                ("physical_package_id","core_id","thread_siblings_list")})


def confirm(cpu):
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("CPU binding changed")


def invoke(worker, method, folder, cpu):
    confirm(cpu)
    print(method, folder, sep="\t", file=worker.stdin, flush=True)
    for line in worker.stdout:
        if line.startswith("PAIRED "):
            if line.split() != ["PAIRED", method, str(cpu), str(cpu)]:
                raise RuntimeError(line)
            confirm(cpu)
            return
        print(line, end="")
    raise RuntimeError("R worker exited before confirming CPU affinity")


def evaluate_extra(key, folder, x, y, comps, sc, cfg):
    v = report.read(folder/f"{key}.json")
    if v.get("error"):
        return v
    if not v["initial_error"] < 1e-8:
        raise ValueError(f"{key} start mismatch")
    params = g.state(v["theta"], comps, x.shape[1])
    out = g.assess(x,y,comps,sc,params,v["ll"],v["converged"],v["cpu"],
                   (*g.dataset(cfg,True),None))
    return dict(out,initial_error=v["initial_error"])


def measure(worker, folder, cpu):
    cfg = report.read(folder/"task.json")
    invoke(worker, "start", folder, cpu)
    if not (folder/"initial.bin").exists():
        return dict(g.compare(folder),cpu_id=cpu,order=[])
    start = report.read(folder/"R.json")["initial"]
    x,y,comps,sc = g.dataset(cfg)
    init = g.state(start,comps,x.shape[1])
    w,_ = g.compute_responsibilities(y=y,X=x,components=comps,**init)
    if not np.max(abs(w[:,0]-np.fromfile(folder/"initial.bin"))) < 1e-8:
        return dict(g.compare(folder),cpu_id=cpu,order=[])
    methods = [*report.PROGRAMS,"flex"]
    if cfg["name"]=="poisson_nb2" and os.environ["WITH_FCR"]=="1":
        methods.append("count")
    order = np.random.default_rng(g.seed_for("cpu-order-1",cfg["id"])).permutation(methods).tolist()
    for key in order:
        confirm(cpu)
        if key == "mixglm":
            g.fit_python(folder,cfg,x,y,comps,init)
        else:
            invoke(worker,key,folder,cpu)
        confirm(cpu)
    row = dict(g.compare(folder),cpu_id=cpu,order=order)
    for key in set(order).intersection({"flex","count"}):
        try:
            row[key] = evaluate_extra(key,folder,x,y,comps,sc,cfg)
        except (AssertionError,FloatingPointError,ValueError,RuntimeError,OverflowError,
                np.linalg.LinAlgError) as exc:
            row[key] = dict(error=str(exc))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--without-count",action="store_true",help="local smoke test only")
    opt = parser.parse_args()
    if opt.without_count and not opt.pilot:
        parser.error("flexCountReg is mandatory for the full study")
    os.umask(0o077)
    os.environ["WITH_FLEX"] = "1"
    os.environ["WITH_FCR"] = "0" if opt.without_count else "1"
    g.ROOT = opt.output
    g.ROOT.mkdir(parents=True,exist_ok=False)
    machine = pin()
    cpu = machine["cpu"]
    g.write_once(g.ROOT/"python.json",g.encoded(machine))
    plan = [(i,j,False) for j in range(10) for i in range(len(list(g.cells())))]
    np.random.default_rng(12801).shuffle(plan)
    rows = []
    with subprocess.Popen(["Rscript","--vanilla",str(Path(__file__).with_name("paired.R")),
                           str(g.ROOT/"R.json")],text=True,stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as worker:
        try:
            # Warm each applicable optimiser; never pool pilot timings.
            pilots = [measure(worker,g.prepare(i,0,True),cpu) for i in (47,7,27)]
            for row in pilots:
                print(row,flush=True)
                required = (*report.PROGRAMS,"flex")
                if row["name"]=="poisson_nb2" and os.environ["WITH_FCR"]=="1":
                    required += ("count",)
                for key in required:
                    if "cpu" not in row.get(key,{}):
                        raise RuntimeError(f"Pilot failed: {key}: {row}")
            r = report.read(g.ROOT/"R.json")
            if r["cpu"]!=str(cpu) or r["node"]!=machine["node"]:
                raise RuntimeError("Host or CPU mismatch")
            if not opt.pilot:
                for task in plan:
                    folder = g.prepare(*task)
                    row = measure(worker,folder,cpu)
                    g.write_once(folder/"result.json",g.encoded(row))
                    rows.append(row)
                    print("Finished",len(rows),row["id"],flush=True)
        finally:
            worker.stdin.close()
    if worker.returncode:
        raise RuntimeError("R worker failed")
    if rows:
        report.validate(rows)
        for extra in ("flex","count"):
            if not any("cpu" in r.get(extra,{}) for r in rows):
                raise RuntimeError(f"No {extra} fits")
        g.write_once(g.ROOT/"summary.json",g.encoded(sorted(rows,key=lambda a:a["id"])))
        print(report.stats(rows))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
