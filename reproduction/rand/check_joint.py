"""Re-evaluate the matched RAND fit, without fitting or searching for contrasts."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import compare
from inputs import HERE, inputs
from model import RandModel
from mixglm.inference import vectorized_louis, linear_wald


def main():
    x, y, meta = inputs()
    model = RandModel(x, y, meta["scale_ddof0"][0])
    selected = json.loads((HERE / "fits.json").read_text())["selected"]["mixglm"]
    if selected["withheld"]:
        raise ValueError("Ineligible fit")
    theta = np.array(selected["theta"])

    def joint():
        return vectorized_louis(y=y, X=x, components=model.components, **model.state(theta))

    result = joint()
    np.testing.assert_allclose(result.loglik, model.loglik(theta), rtol=1e-12)
    test = linear_wald(result, model.age)
    previous = json.loads((HERE / "benchmark_extended.json").read_text())
    reference = previous["matrix_checks"]["original_louis"]["se"]
    np.testing.assert_allclose(test.se[0], reference, rtol=1e-10)
    report = compare(model, theta, joint=joint)
    report["age"] = dict(estimate=test.estimate[0], se=test.se[0], pvalue=test.pvalue,
                         ratio=np.exp(test.estimate[0]), interval=np.exp(test.intervals[0]).tolist(),
                         stationarity=result.stationarity, condition=result.condition)
    (HERE / "joint.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["age"], report["milliseconds"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
