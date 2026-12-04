import os
"""SuperCon2 (Foppiano 2023, CC BY 4.0, doi 10.48505/nims.3735) -> temiz tablo. Tek sayili Tc (K), cozulmus formul, kosul alanlari normallestirilir."""
import re, warnings, numpy as np, pandas as pd
from pymatgen.core import Composition
warnings.filterwarnings("ignore")
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
d = pd.read_csv(B + "dataset/supercon2/supercon2_v22.12.03.csv", low_memory=False)
n0 = len(d); log = [("records", n0)]


def tc(s):
    if not isinstance(s, str): return np.nan
    s = s.strip().replace(",", ".")
    m = re.fullmatch(r"(?:~|≈|about\s*)?(\d+(?:\.\d+)?)\s*(?:K|k)?", s)
    v = float(m.group(1)) if m else np.nan
    return v if 0 < v < 300 else np.nan


def formula(f, var):
    if not isinstance(f, str): return None
    f = f.replace(" ", "")
    if re.search(r"[a-z]*[xyzδ]", re.sub(r"[A-Z][a-z]?", "", f)):
        vs = dict(re.findall(r"([xyzδ])\s*=\s*(\d*\.?\d+)", var)) if isinstance(var, str) else {}
        if not vs: return None
        for k, v in vs.items(): f = f.replace(k, "(" + v + ")") if k != "x" else re.sub(r"(?<![A-Za-z])x", "(" + v + ")", f)
        f = re.sub(r"(\d*\.?\d*)\((\d*\.?\d+)\)", lambda m: str(float(m.group(2)) * (float(m.group(1)) if m.group(1) else 1)), f)
        f = re.sub(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)", lambda m: str(round(float(m.group(1)) - float(m.group(2)), 6)), f)
    try:
        c = Composition(f)
        if len(c) < 1 or any(a < 0 for a in c.values()) or max(c.values()) > 20: return None  # Bi2212 gibi kisaltmalar
        fr = c.fractional_composition
        return " ".join(f"{e}{fr[e]:.3f}" for e in sorted(fr.as_dict()))
    except Exception: return None


def pres(s):
    if not isinstance(s, str): return np.nan
    s = s.lower()
    if "ambient" in s or "atmospheric" in s: return 0.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*(gpa|kbar|mpa|bar)", s)
    if not m: return np.nan
    v = float(m.group(1)); u = m.group(2)
    return v if u == "gpa" else v / 10 if u == "kbar" else v / 1000 if u == "mpa" else v / 1e4


def shape(s):
    s = s.lower() if isinstance(s, str) else ""
    if "film" in s or "layer" in s: return "film"
    if "single" in s or s.startswith("crystal") or "whisker" in s: return "single crystal"
    if "poly" in s or "ceramic" in s or "powder" in s or "bulk" in s or "sinter" in s: return "polycrystal"
    return np.nan


def method(s):
    s = s.lower() if isinstance(s, str) else ""
    if "resist" in s or "transport" in s: return "resistive"
    if "magnet" in s or "suscept" in s or "meissner" in s or "squid" in s: return "magnetic"
    if "heat" in s or "calor" in s: return "thermal"
    return np.nan


def doping(s):
    s = s.lower().replace("-", " ") if isinstance(s, str) else ""
    for k in ("underdoped", "overdoped", "optimally", "undoped", "pure"):
        if k.replace("ally", "") in s.replace(" ", ""): return {"optimally": "optimal", "pure": "undoped"}.get(k, k)
    return np.nan


d["tc"] = d.criticalTemperature.map(tc); log.append(("single numeric Tc in (0,300) K", d.tc.notna().sum()))
d["comp"] = [formula(f, v) for f, v in zip(d.formula, d.variables)]; log.append(("formula resolved", d.comp.notna().sum()))
d = d[d.tc.notna() & d.comp.notna()].copy(); log.append(("both", len(d)))
d["paper"] = d.doi.fillna(d.title).fillna(d.hash)
d["pressure"] = d.appliedPressure.map(pres); d["pbin"] = pd.cut(d.pressure, [-1, 0.1, 10, 100, 1e4], labels=["ambient", "0.1-10 GPa", "10-100 GPa", ">100 GPa"]).astype(object)
d["shape_n"] = d["shape"].map(shape).fillna(d.fabrication.map(shape)); d["method_n"] = d.criticalTemperatureMeasurementMethod.map(method); d["doping_n"] = d.doping.map(doping)
cu = d.comp.str.contains(r"\bCu") & d.comp.str.contains(r"\bO\d"); fe = d.comp.str.contains(r"\bFe") & d.comp.str.contains(r"\b(?:As|P|Se|Te|S)\d")
d["family"] = np.where(cu, "cuprate", np.where(fe, "iron-based", "other"))
d = d.drop_duplicates(["comp", "tc", "paper"]); log.append(("after dropping exact repeats within one paper", len(d)))
n = d.groupby("comp").tc.transform("size"); log += [("compositions", d.comp.nunique()), ("replicated rows", int((n > 1).sum())), ("replicated compositions", int(d[n > 1].comp.nunique()))]
for c in ("pbin", "shape_n", "method_n", "doping_n", "paper"): log.append((f"replicated rows with {c}", int(d[(n > 1)][c].notna().sum())))
cols = ["comp", "tc", "paper", "pressure", "pbin", "shape_n", "method_n", "doping_n", "family", "formula", "variables", "criticalTemperature", "appliedPressure", "year"]
d[cols].to_csv(B + "results/sc2_temiz.csv", index=False); pd.DataFrame(log, columns=["step", "count"]).to_csv(B + "results/sc2_sayim.csv", index=False)
for k, v in log: print(f"{k:55s} {v}")
