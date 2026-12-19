"""Emit numeric rows only, from archived aggregate records. No fitting."""
import json
import numpy as np
from reproduction.software.report import (
    OUT, PROGRAMS, external_stats, group, passed, rand_stats, read, stats, validate,
)

CODE = dict(gaussian_t="A", gamma_lognormal="B", poisson_nb2="C")
LABELS = dict(fixed="Tests",original="Original",balanced="Balanced",
              null_second="Control",retrospective="Count check")


def lines(rows, cells=False):
    section = None
    for (name,pair,*rest),r in group(rows,by_cell=cells):
        if section is not None and (name,pair if cells else None)!=section:
            yield r"\addlinespace[2pt]"
        section = (name,pair if cells else None)
        if cells:
            n,h = rest
            row = [CODE[pair],str(n),f"${h}$" if name=="fixed" else LABELS[name],
                   str(r["initial"]),"/".join(map(str,r["success"])),str(r["paired"])]
        else:
            row = [LABELS[name],CODE[pair],str(r["N"]),str(r["paired"])]
        if r["paired"]:
            if not cells:
                row += [f"{v:.3f}" for v in r["seconds"]]
            row += [f"{v:.2f}" for v in r["ratio"]]
            if cells:
                row += [f"{a}/{b}" for a,b in zip(r["higher"],r["lower"])]
                row += ["0.0000" if abs(v)<.00005 else f"${v:+.4f}$" for v in r["delta"]]
            else:
                row += [f"${v:.4f}$" for v in r["mean_log"]]
        else:
            row += ["--"]*(6 if cells else 8)
        yield " & ".join(row)+r" \\"


def summarise(rows):
    validate(rows)
    same = [r for r in rows if all(passed(r,k) for k in PROGRAMS) and
            np.ptp([r[k]["ll"] for k in PROGRAMS])<=1e-4]
    return dict(main="\n".join(lines(rows)),
                fixed="\n".join(lines([r for r in rows if r["design"]=="fixed"],True)),
                selection="\n".join(lines([r for r in rows if r["design"]!="fixed"],True)),
                overall=stats(rows),same=stats(same))


def comparisons(path=OUT):
    result = summarise(read(path/"grid.json"))
    result["external"] = external_stats(read(path/"external.json"))
    result["rand"] = rand_stats(read(path/"rand.json"))
    return result


if __name__=="__main__":
    print(json.dumps(comparisons(), allow_nan=False))
