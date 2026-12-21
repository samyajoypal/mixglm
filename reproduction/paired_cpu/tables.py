"""Rebuild paired software tables from aggregate records, without refitting."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from reproduction.paired_cpu import audit
from reproduction.software import report
from reproduction.software.tables import CODE, LABELS

KEYS = ("gamlss","gamlss2","flex","count")
NAME = dict(gamlss=r"\texttt{gamlss.mx}", gamlss2=r"\texttt{gamlss2}",
            flex="FlexMix", count=r"\texttt{flexCountReg}")
BASE = report.OUT / "single_core"


def freeze(cpu, rand, md, brms, *, base=BASE):
    """Keep summary statistics only. Never copy a training or prediction directory."""
    rows = audit.checked(cpu)
    audit.rand_comparisons(cpu,rand)
    pred = {}
    for key,folder in (("md",md),("brms",brms)):
        audit.prediction(rows,folder,key)
        for r in rows:
            if int(r["id"][:2]) in (7,27,47):
                file = folder/"study"/r["id"]/(key+".json")
                pred.setdefault(r["id"],{})[key] = report.read(file)
    records = {"prediction.json":pred,"cpu/R.json":report.read(cpu/"R.json")}
    for label,folder in (("cpu",cpu),("rand",rand)):
        meta = report.read(folder/"python.json")
        for pool in meta["pools"]:
            pool.pop("filepath",None)
        records[label+"/python.json"] = meta
        records[label+"/summary.json"] = report.read(folder/"summary.json")
    for filename,value in records.items():
        dest = base/filename
        dest.parent.mkdir(parents=True,exist_ok=True)
        data = json.dumps(value,allow_nan=False,sort_keys=True,indent=1)+"\n"
        if dest.exists() and dest.read_text()!=data:
            raise ValueError(f"Refusing to overwrite a different archive: {dest}")
        if not dest.exists():
            dest.write_text(data)


def highlight(values, digits, *, smaller=False):
    numbers = [f"{v:.{digits}f}" for v in values]
    best = (min if smaller else max)(map(float,numbers))
    return [r"$\boldsymbol{"+v+r"}$" if float(v)==best and len(set(numbers))>1
            else "$"+v+"$" for v in numbers]


def latex(rows):
    return "\n".join(" & ".join(r)+r" \\" if isinstance(r,list) else r for r in rows)


def main_table(by_family):
    result = []
    for code, comparisons in by_family.items():
        if result:
            result.append(r"\addlinespace[3pt]")
        for key, s in comparisons.items():
            result.append([code,NAME[key],str(s["paired"]),*highlight(s["seconds"],3,smaller=True),
                           f'{s["median_ratio"]:.2f}',f'{s["ratio_tied"]:.2f}',
                           "/".join(str(s[k]) for k in ("higher","equal","lower")),
                           *highlight(s["mean_log"],4)])
    return latex(result)


def cells(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["name"],r["design"],r["n"],r["h"])].append(r)
    result = []
    prev = None
    for (name,design,n,h),group in sorted(groups.items(),key=lambda item:
            (CODE[item[0][0]],report.DESIGNS.index(item[0][1]),*item[0][2:])):
        if prev is not None and prev!=(name,design):
            result.append(r"\addlinespace[2pt]")
        prev = (name,design)
        if len(group)!=10:
            raise ValueError("Missing or repeated simulations")
        accepted = [sum(report.passed(r,k) for r in group) for k in ("mixglm",*keys)]
        counts = "/".join(r"\textbf{"+str(v)+"}" if v==max(accepted)>min(accepted)
                          else str(v) for v in accepted)
        line = [CODE[name],str(n),f"${h}$" if design=="fixed" else LABELS[design],
                str(sum("start_error" not in r for r in group)),counts]
        for k in keys:
            s = audit.pair(group,k)
            if not s["paired"]:
                line.extend(["0","--","--","--"])
                continue
            delta = s["mean_log"][0]-s["mean_log"][1]
            line.extend([str(s["paired"]),f'{s["median_ratio"]:.2f}',
                         f'{s["higher"]}/{s["lower"]}',
                         "0.0000" if abs(delta)<.00005 else f"${delta:+.4f}$"])
        result.append(line)
    return latex(result)


def predictions(rows,records):
    out = {}
    for family,code in CODE.items():
        group = [a for a in rows if a["name"]==family and a["design"]=="fixed"
                 and a["n"]==500 and a["h"]==0]
        if len(group)!=10 or not all(report.passed(a,"mixglm") for a in group):
            raise ValueError("Incomplete MixGLM prediction group")
        paired = [records[r["id"]] for r in group]
        if any(audit.posterior_ok(p["brms"]) != p["brms"]["passed"] for p in paired):
            raise ValueError("Inconsistent posterior diagnostics")
        if not all(p["md"]["epochs"]==500 and p["md"]["passed"] for p in paired):
            raise ValueError("Incomplete prediction comparison")
        v = np.array([[r["mixglm"]["log_score"],p["md"]["score"]] for r,p in zip(group,paired)])
        d = v[:,0]-v[:,1]
        out[code] = dict(scores=v.mean(0).tolist(),difference=float(d.mean()),
                         mcse=float(d.std(ddof=1)/np.sqrt(len(d))),median=float(np.median(d)),
                         largest=float(d.max()),positive=int((d>0).sum()),
                         brms_passed=sum(p["brms"]["passed"] for p in paired))
    return out


def diagnostics(rows):
    # Failures are mutually exclusive. Information warnings can overlap.
    result = {}
    for key in ("mixglm", *KEYS):
        fits = [r[key] for r in rows if key in r]
        accepted = [fit for fit in fits if fit.get("passed")]
        rejected = [fit for fit in fits if not fit.get("passed")]
        result[key] = dict(
            attempted=len(fits), accepted=len(accepted),
            errors=Counter(f["error"] for f in rejected if "error" in f),
            nonconverged=sum(not f["native"] for f in rejected if "error" not in f),
            nonstationary=sum(f["native"] for f in rejected if "error" not in f),
            warnings=Counter(issue for f in accepted for issue in f["issues"]),
            multiple_warnings=sum(len(f["issues"]) > 1 for f in accepted),
            withheld=sum("se" not in f for f in accepted))
    return dict(programs=result, start_errors=Counter(r["start_error"] for r in rows
                                                      if "start_error" in r),
                retried=sum(r["attempts"] > 1 for r in rows))


def comparisons(path=report.OUT, *, base=None):
    if base is None:
        base = path/"single_core"
    rows = audit.checked(base/"cpu")
    rand = audit.rand_comparisons(base/"cpu",base/"rand")
    folds = report.read(base/"rand"/"summary.json")["folds"]
    previous = report.read(path/"rand.json")
    if [r["split"] for r in folds]!=[r["split"] for r in previous["folds"]]:
        raise ValueError("RAND folds differ")
    validation = {}
    for k in ("mixglm",*KEYS):
        valid = [r for r in folds if r[k].get("stationary") and r[k].get("converged")]
        if len(valid)==5:
            validation[k] = dict(cpu=float(np.median([r[k]["cpu_seconds"] for r in valid])),
                                 log_score=sum(r[k]["log_sum"] for r in valid)/5912,
                                 rmse=float(np.sqrt(sum(r[k]["sse"] for r in valid)/5912)))
    regular = {k:audit.pair([r for r in rows if "se" in r.get("mixglm",{})
                            and "se" in r.get(k,{})],k) for k in KEYS}
    by_family = {}
    for family, code in CODE.items():
        group = [r for r in rows if r["name"] == family]
        by_family[code] = {k: audit.pair(group,k) for k in KEYS
                           if k != "count" or family == "poisson_nb2"}
    return dict(main=main_table(by_family), by_family=by_family, diagnostics=diagnostics(rows),
                fixed=cells([r for r in rows if r["design"]=="fixed"],KEYS[:3]),
                selection=cells([r for r in rows if r["design"]!="fixed"],KEYS[:3]),
                count=cells([r for r in rows if r["name"]=="poisson_nb2"],("count",)),
                overall={k:audit.pair(rows,k) for k in KEYS},regular=regular,
                inference={k:sum("se" in r.get(k,{}) for r in rows) for k in ("mixglm",*KEYS)},
                external=report.external_stats(report.read(path/"external.json")),
                prediction=predictions(rows,report.read(base/"prediction.json")),
                rand=dict(full=previous["full"],validation=validation,paired=rand))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze",type=Path,nargs=4,metavar=("CPU","RAND","MD","BRMS"))
    p.add_argument("--single-core", type=Path, default=BASE,
                   help="Single-core archive to read or create, separate from the reference runs")
    args = p.parse_args()
    if args.freeze:
        freeze(*args.freeze, base=args.single_core)
    print(json.dumps(comparisons(base=args.single_core),allow_nan=False,indent=2))
