"""Reproduce the four figures and numerical table blocks without refitting."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from experiments.revision import summarise_joint
from reproduction.paired_cpu.tables import comparisons

D = Path(__file__).resolve().parent / "aggregates"
OUT = D.parent / "generated"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#73808a","axes.linewidth":.6,"pdf.fonttype":42,
                     "xtick.major.size":3,"ytick.major.size":3,"axes.axisbelow":True})
colors = ["#174c77","#bf5228","#00786c"]
markers = ["o","^","s"]
ids = ["gaussian_t","gamma_lognormal","poisson_nb2"]
names = ["Gaussian + Student t","Gamma + lognormal","Poisson + NB2"]
sizes = [200,500,1000]

def get(name):
    return json.loads((D/(name+".json")).read_bytes())

boot = [get(n+"-summary")["cells"] for n in ("bootstrap-validation","gamma_lognormal","poisson_nb2")]
scalar = get("focus-summary")["cells"]+get("extension-summary")["cells"]
sel = get("paired-selection-summary")["cells"]
apps = get("application_results")
speed = [json.loads(p.read_bytes()) for p in sorted((D/"joint/timings").glob("*.json"))]
assert len(speed)==48 and all(x["passed"] for x in speed)

def save(fig, i):
    fig.savefig(OUT/f"fig{i}.pdf",bbox_inches="tight",pad_inches=.05,metadata={"CreationDate":None})
    plt.close(fig)

def panels(ytitle, ymax, labels, ref=None):
    fig,axes = plt.subplots(1,3,figsize=(7.1,2.52),sharey=True)
    for ax,title in zip(axes,names):
        ax.set_title(title,fontsize=9.4)
        ax.grid(axis="y",color="#dce2e6",lw=.6)
        ax.set_ylim(0,ymax)
        if ref is not None:
            ax.axhline(ref,color=".25",ls="--",lw=.8)
    axes[0].set_ylabel(ytitle)
    fig.subplots_adjust(bottom=.24,wspace=.14)
    handles = [Line2D([],[],color=c,marker=m,ls="none",ms=5) for c,m in zip(colors,markers)]
    fig.legend(handles,labels,ncol=len(labels),loc="lower center",frameon=False,handletextpad=.1)
    return fig,axes

def figures():
    fig,axes=panels("Rejection (%)",36,["Wald","Likelihood ratio","Bootstrap likelihood ratio"],5)
    for ax,cells in zip(axes,boot):
        for i,b in enumerate(x for x in cells if x["h"]==0):
            for j,metric in enumerate(["wald","lr","bootstrap"]):
                obj=b[metric] if j==0 else b["paired"][metric]
                rate=obj["rate"]*100
                err=np.abs(100*np.array(obj["wilson95"])-rate)
                ax.errorbar(i+.2*(j-1),rate,yerr=err[:,None],color=colors[j],fmt=markers[j],
                            capsize=2,ms=4.5,lw=1)
        ax.set_xticks(range(3),["200","500","1,000"])
        ax.set_xlim(-.48,2.48)
    save(fig,1)
    fig,axes=panels("Bootstrap rejection (%)",52,["n = 200","n = 500","n = 1,000"],5)
    for ax,cells in zip(axes,boot):
        for j,n in enumerate(sizes):
            for b in (b for b in cells if b["n"]==n):
                obj=b["paired"]["bootstrap"]
                rate=obj["rate"]*100
                err=np.abs(100*np.array(obj["wilson95"])-rate)
                ax.errorbar(b["h"]+(.30 if cells is boot[1] else .62)*(j-1),
                            rate,yerr=err[:,None],color=colors[j],fmt=markers[j],capsize=1.5,ms=4,lw=.9)
        ax.set_xticks(sorted({b["h"] for b in cells}))
    save(fig,2)
    fig,axes=panels("Exact recovery (%)",104,["Pooled lasso","Augmented search","Profile search"])
    for ax,k in zip(axes,ids):
        for j,m in enumerate(["pool_ebic","previous_ebic","profile_ebic"]):
            for i,(scenario,n) in enumerate([("balanced",500),("balanced",1000),("original",500),
                                              ("original",1000),("null_second",1000)]):
                rec=next(t for t in sel if t["dgm"]==k and t["scenario"]==scenario and t["n"]==n)
                obj=rec["methods"][m]["exact_rate"]
                rate=100*obj["rate"]
                err=np.abs(100*np.array(obj["wilson95"])-rate)
                ax.errorbar(i+.19*(j-1),rate,yerr=err[:,None],color=colors[j],fmt=markers[j],
                            capsize=1.4,ms=4.2,lw=.9)
        ax.set_xticks(range(5),["B5","B10","O5","O10","N10"],fontsize=8)
        ax.set_xlim(-.52,4.52)
    save(fig,3)
    fig,ax=plt.subplots(figsize=(7.05,2.78))
    ax.set_yscale("log")
    ax.axhline(1,lw=.9,color=".23",ls="--")
    ax.grid(axis="y",color="#dce2e6",lw=.5)
    for j,(method,title) in enumerate([("scalar_fd","Likelihood differences"),
                                        ("score_fd","Score differences"),("jax","Compiled JAX")]):
        ratio=np.array([np.median(t["raw_ms"][method])/np.median(t["raw_ms"]["louis"]) for t in speed])
        ax.scatter([t["d"] for t in speed],ratio,marker=markers[j],s=19,facecolors="none",
                   edgecolors=colors[j],lw=.95,label=title)
    ax.set_ylabel("Time ratio to analytical Louis")
    ax.set_xlabel("Number of free parameters")
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.005),frameon=False,handletextpad=.2)
    save(fig,4)

def pct(v):
    return f"{100*v:.1f}"

def fmt(v):
    return f"{v:.3f}"

def fraction(stat):
    return f"{stat['count']}/{stat['n']}"

def table(data):
    return "\n".join(" & ".join(map(str,row))+r" \\" for row in data)

def rows():
    rows={}
    scalar_rows=[]
    power=[]
    joint=[]
    details=[]
    for i,k in enumerate(ids):
        for b in sorted((t for t in scalar if t["dgm"]==k),key=lambda t:(t["n"],t["h"])):
            scalar_rows.append([b["n"],b["h"],fraction(b["tests"]["wald"]),fraction(b["tests"]["lr"]),
                                fmt(b["bias"]),fmt(b["empirical_sd"]),fmt(b["estimated_se"]),
                                pct(b["conditional_coverage"]["rate"]),pct(b["coverage_over_planned"])])
        rows["scalar"+str(i)]=table(scalar_rows)
        scalar_rows=[]
        for b in sorted(boot[i],key=lambda t:(t["n"],t["h"])):
            z=b["paired"]
            w=z["bootstrap"]
            diff=z["lr_minus_bootstrap"]
            if b["h"]==0:
                joint.append([("ABC"[i] if b["n"]==200 else ""),b["n"],fraction(b["wald"]),
                              fraction(z["lr"]),fraction(w),pct(w["rate"]),
                              "--".join(pct(e) for e in w["wilson95"]),
                              f"{100*diff['mean']:.2f} ({100*diff['mcse']:.2f})"])
            power.append([b["n"],b["h"],fraction(b["wald"]),fraction(z["lr"]),fraction(w),
                          pct(w["rate"]),f"{100*diff['mean']:.2f}",f"{100*diff['mcse']:.2f}",
                          b["outer"]["endpoint_pairs"],b["inner"]["failed"]])
            if b["h"]==0:
                a=b["interior"]
                details.append(["ABC"[i],b["n"],b["outer"]["endpoint_pairs"],
                                a["available"],a["wald"]["count"],a["lr"]["count"],a["bootstrap"]["count"],
                                b["inner"]["endpoint_pairs"],b["inner"]["failed"]])
        rows["power"+str(i)]=table(power)
        power=[]
    rows["joint"]=table(joint)
    rows["interior"]=table(details)
    selection=[]
    diagnostics=[]
    paired=[]
    for scenario,s in zip(("balanced","original","null_second"),"BON"):
        for i,k in enumerate(ids):
            for t in sorted((t for t in sel if t["dgm"]==k and t["scenario"]==scenario),key=lambda t:t["n"]):
                m=t["methods"]
                label=s+"-"+"ABC"[i]
                comp=t["paired"]
                main=comp["profile_ebic_minus_pool_ebic"]
                def change(key):
                    a=comp[key]["planned_exact_change"]
                    return f"{100*a['mean']:.1f} ({100*a['mcse']:.1f})"
                paired.append([label,t["n"],change("profile_bic_minus_previous_bic"),
                               change("profile_ebic_minus_profile_bic"),
                               change("profile_ebic_minus_pool_ebic"),
                               main["corrected"],main["lost"],pct(main["exact"]["mean"]),
                               t["boundary"]])
                timing=t["timings"]["pool"]["wall"]["both"]
                selection.append([label,t["n"],*[m[u+"_"+r]["exact"] for r in ("bic","ebic")
                                  for u in ("pool","previous","profile")],timing["n"],
                                  f"{timing['speedup']['median']:.2f}"])
                p=m["profile_ebic"]
                cond=p["conditional"]
                diagnostics.append([label,t["n"],p["available"],m["conditional_ebic"]["exact"],
                                    m["observed_ebic"]["exact"],m["exchange_ebic"]["exact"],
                                    p["exact"],pct(cond["sensitivity"]["mean"]),pct(cond["fdp"]["mean"]),
                                    pct(cond["second_active"]["mean"])])
    rows["selection"]=table(selection)
    rows["diagnostics"]=table(diagnostics)
    rows["paired"]=table(paired)
    for n in ("rand","nhanes"):
        labels={"poisson":"Poisson","nb2":"NB2","lognormal":"Lognormal","gamma":"Gamma",
                "loglogistic":"Log-logistic","inverse_weibull":"Inverse Weibull"}
        z=apps[n]["validation"]
        tbl=[]
        for model,a in sorted(z["ebic"]["models"].items(),key=lambda x:x[1]["bic"]):
            full=z["full"]["models"][model]
            tbl.append([" + ".join(labels[t] for t in model.split("+")),a["df"],f"{a['bic']:.2f}",
                        f"{a['log_score']:.5f}",f"{a['rmse']:.4f}",f"{full['log_score']:.5f}",
                        f"{full['rmse']:.4f}"])
        rows[n]=table(tbl)
        co=apps[n]["fixed_inference"]["coefficients"]
        lines=[]
        for v in co[0]:
            lines.append([r"\texttt{"+v+r"}",*[f"{a[v][key]:.6f}" for a in co for key in ["estimate","se","grouped_se"]]])
        rows[n+"coef"]=table(lines)
    return rows


def verify():
    counts = {"focus": 9000, "extension": 18000, "bootstrap-validation": 9000,
              "gamma_lognormal": 9000, "poisson_nb2": 9000, "paired-selection": 7500}
    for name, count in counts.items():
        if get(name + "-summary")["records"] != count:
            raise ValueError(f"Incomplete summary: {name}")
    if len(speed) != 48:
        raise ValueError("Missing or duplicate benchmark settings")
    for cell in get("joint/missing").values():
        records, summary = cell["rows"], cell["summary"]
        if len(records) != 500:
            raise ValueError("Incomplete missing-information comparison")
        for key in ("observed", "frozen"):
            if sum(r[key]["p"] < .05 for r in records) != summary[key]:
                raise ValueError("Incorrect rejection count")
        ratios = [r["frozen"]["se"] / r["observed"]["se"] for r in records]
        np.testing.assert_allclose(np.median(ratios), summary["se_ratio"])
    units = get("nhanes_units")
    survey = apps["nhanes"]["validation"]["ebic"]
    if len(units) != 6 or len(survey["paired_parts"]) != 6:
        raise ValueError("Incorrect number of reserved units")
    for unit, part in zip(units, survey["paired_parts"]):
        np.testing.assert_allclose([unit["n"], unit["mixed"] - unit["homogeneous"]],
                                   [part["n"], part["delta"]], rtol=0, atol=1e-12)
    for column, model in [("mixed", "loglogistic+inverse_weibull"),
                          ("homogeneous", "loglogistic+loglogistic")]:
        mean = sum(u["n"] * u[column] for u in units) / 1021
        np.testing.assert_allclose(mean, survey["models"][model]["log_score"], rtol=0, atol=1e-12)
    for name, target, control, n in [
        ("nhanes", "loglogistic+inverse_weibull", "loglogistic+loglogistic", 1021),
        ("rand", "poisson+nb2", "nb2+nb2", 5912),
    ]:
        for rule in ("ebic", "full"):
            group = apps[name]["validation"][rule]
            models, parts = group["models"], group["paired_parts"]
            if sum(p["n"] for p in parts) != n:
                raise ValueError(f"Incorrect {name} sample size")
            difference = models[target]["log_score"] - models[control]["log_score"]
            weighted = sum(p["n"] * p["delta"] for p in parts) / n
            np.testing.assert_allclose([difference, weighted], group["delta_log_score"],
                                       rtol=0, atol=1e-12)
    return {"pairs": summarise_joint.pairs(D / "joint"),
            "benchmark": summarise_joint.benchmark(D / "joint/timings")}


if __name__ == "__main__":
    timings = verify()
    software = comparisons(D / "software")
    OUT.mkdir(exist_ok=True)
    (OUT / "benchmarks.json").write_text(json.dumps(timings, indent=2, allow_nan=False) + "\n")
    (OUT / "software.json").write_text(json.dumps(software, indent=2, allow_nan=False) + "\n")
    figures()
    blocks = rows()
    (OUT / "rows.json").write_text(json.dumps(blocks, indent=2, allow_nan=False) + "\n")
    print(f"Verified aggregate inputs. Wrote four figures, {len(blocks)} table blocks, "
          f"benchmarks and software comparisons to {OUT}.")
