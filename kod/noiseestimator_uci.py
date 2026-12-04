"""Run fixed-row paired Gaussian simulations using the vendored NoiseEstimator."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1]
vendor = root.parent / "dataset/noiseestimator_src/src/noiseestimator/noiseestimator.py"
source = vendor.read_bytes()
digest = hashlib.sha256(source).hexdigest()
if digest != "7d8e1649a730278589fc77cf6ac31dc9cb47d38b0d458ff63c5a73c7c2a0fe31":
    raise ValueError("Unexpected NoiseEstimator source hash")
# Seaborn is only used by plot(). Omit that optional plotting import.
tree = ast.parse(source)
tree.body = [node for node in tree.body if not (
    isinstance(node, ast.Import) and [alias.name for alias in node.names] == ["seaborn"]
)]
module = {"__name__": "vendored_noiseestimator"}
exec(compile(tree, str(vendor), "exec"), module)
NoiseEstimator = module["NoiseEstimator"]

data_path = root.parent / "dataset/superconductivity_464/train.csv"
data = pd.read_csv(data_path)
features = np.round(data.drop(columns="critical_temp").to_numpy(float), 4)
groups = pd.factorize(pd.Series(list(map(tuple, features))))[0]
keep = np.bincount(groups)[groups] > 1
labels = data.loc[keep, "critical_temp"].reset_index(drop=True)
analysis = json.loads((root / "results/x_all.json").read_text())["UCI"]
if len(labels) != analysis["rows_rep"] or np.unique(groups[keep]).size != analysis["groups_rep"]:
    raise ValueError("Replicated population does not match the UCI analysis")
np.testing.assert_allclose(labels.var(ddof=0), analysis["point"]["var_rep"])
seed, draws = 20261204, 1000
results = {}
frames = []
for scenario, n_noisy in (("One noisy label", 1), ("Two noisy labels", 2)):
    runs = {}
    for weight, key in (("Pair", "K"), ("Row", "F")):
        scale = np.sqrt(analysis["point"][key])
        # Reset to the same seed so the weights share standard-normal draws.
        np.random.seed(seed)
        print(f'{scenario}: {weight}, sigma={scale:.6f}', flush=True)
        with threadpool_limits(limits=1):
            estimator = NoiseEstimator(labels, scale, predictor_noise_level=scale if n_noisy == 2 else None,
                                   n_bootstrap=draws)
        frame = estimator.noise_bootstraps.drop(columns="noise")
        runs[weight] = frame
        frames.append(frame.assign(scenario=scenario, weights=weight, sigma=scale, draw=np.arange(draws)))
        expected = n_noisy * scale**2
        if abs(frame["mse"].mean() / expected - 1) > .005:
            raise ValueError("Simulation mean MSE deviates from Gaussian expectation")
    runs["Row minus pair"] = runs["Row"] - runs["Pair"]
    results[scenario] = {weight: {metric: [float(col.mean()), *map(float, col.quantile([.025, .975]))]
                                  for metric, col in frame.items()} for weight, frame in runs.items()}

out = root / "results"
pd.concat(frames, ignore_index=True).to_csv(out / "noiseestimator_uci_draws.csv", index=False)
metadata = dict(seed=seed, draws=draws, rows=len(labels), groups=int(np.unique(groups[keep]).size),
                source_sha256=digest, source_commit="faf4fda156d51e368a766517fda40d6bbddb1c77",
                input_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(), results=results)
(out / "noiseestimator_uci.json").write_text(json.dumps(metadata, indent=2) + "\n")

def cell(values):
    return f"{values[0]:.3f} [{values[1]:.3f}, {values[2]:.3f}]"

lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
         r"\caption{NoiseEstimator on fixed replicated UCI rows. Entries are mean $R^2$ and central 95\% ranges across Gaussian draws.}\label{tab:noiseestimator-uci}",
         r"\begin{tabular}{lccc}\toprule",
         r"Scenario & Pair-weighted & Row-weighted & Row minus pair \\\midrule"]
for scenario, runs in results.items():
    lines.append(scenario + " & " + " & ".join(cell(runs[w]["r2"]) for w in
                                               ("Pair", "Row", "Row minus pair")) + r" \\")
lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
(root / "tex").mkdir(exist_ok=True)
(root / "tex/tq_noiseestimator_uci.tex").write_text("\n".join(lines) + "\n")
print(json.dumps(metadata, indent=2))
