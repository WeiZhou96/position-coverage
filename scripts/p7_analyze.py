"""P7: count vs coverage in a third family (InternVL3.5-8B) and three-seed robustness (the preregistered analysis plan).

Data: data/e3/eval_requests.jsonl (E3 grid, 24 groups); eval_e3_logit.jsonl of each run (direct answering).
Runs: <prefix><arm>_s<seed>, prefix "" (Qwen3-VL-8B), "iv" (InternVL3.5-8B), "gm" (Gemma-3-12B); arms A (2-img),
A3edge (2+3 edge-decisive), A23 (2+3-img); seeds 1-3.
Metric (as P2/P4): for n in {4, 5, 6}, AUROC of P(Yes) between ALL-F (all present) and ALL-B1 with the missing image
at an interior slot (INT) or at slot 1 / n (EDGE); INT_46, EDGE_46 = means over n; GAP = EDGE_46 - INT_46.
  pooled     = positives and negatives pooled over both image sources (primary; the paper's metric)
  stratified = AUROC within each source (CLEVR, COCO), averaged over the two sources (secondary)
Arm value = mean of the per-seed values over the seeds listed in SEEDS. 95% CIs: 1,000 cluster-bootstrap resamples of
the 24 groups within source, seed 20261111, the same draws for every run; contrasts use
the same draws on both sides. Training sufficiency per seed exactly as in P2 (scripts/p2_analyze.score_run).
Output: outputs/p7/{p7.json, p7.md}. Usage: python scripts/p7_analyze.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from e0lib.io import iter_jsonl  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p2_analyze  # noqa: E402

RUNS = os.path.join(ROOT, "outputs", "s1", "runs")
OUT = os.path.join(ROOT, "outputs", "p7")
B, SEED = 1000, 20261111
FAMILIES = {"qwen": "", "internvl": "iv", "gemma": "gm"}
ARMS = ("A", "A3edge", "A23")
SEEDS = (1, 2, 3)
SRCS = ("clevr", "coco")
KEYS = ("INT_46", "EDGE_46", "GAP", "INT_46_strat", "EDGE_46_strat", "GAP_strat", "INT_46_clevr", "INT_46_coco")


def auroc_w(pos, neg, wp, wn):
    if wp.sum() == 0 or wn.sum() == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    return float((wp[:, None] * wn[None, :] * gt).sum() / (wp.sum() * wn.sum()))


def main():
    req_pos, req_all = {}, {}
    for r in iter_jsonl(os.path.join(ROOT, "data", "e3", "eval_requests.jsonl")):
        if r["mode"] != "logit":
            continue
        r.pop("segments", None)
        req_all[r["rid"]] = r
        if r["set"] == "e3_grid" and r["predicate"] == "ALL" and r["pattern"] in ("F", "B1") and r["n"] >= 4:
            req_pos[r["rid"]] = r
    groups = sorted({r["group"] for r in req_pos.values()})
    gi = {g: i for i, g in enumerate(groups)}
    gsrc = {r["group"]: r["source"] for r in req_pos.values()}
    rng = np.random.default_rng(SEED)
    W = np.ones((B + 1, len(groups)))
    for src in SRCS:  # fixed seed: the same draw sequence on every run
        idx = np.array([gi[g] for g in groups if gsrc[g] == src])
        assert len(idx) == 12, (src, len(idx))
        for b in range(1, B + 1):
            W[b, idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))

    def run_vec(run):
        path = os.path.join(RUNS, run, "eval_e3_logit.jsonl")
        if not (os.path.exists(os.path.join(RUNS, run, "eval_e3_done")) and os.path.exists(path)):
            return None
        out = {o["rid"]: o["probs"][0] for o in iter_jsonl(path)}
        if any(rid not in out for rid in req_pos):
            return None
        items = defaultdict(lambda: ([], []))
        for rid, r in req_pos.items():
            n = r["n"]
            kind = "F" if r["pattern"] == "F" else ("int" if 1 < r["vals"].index(0) + 1 < n else "edge")
            for key in ((r["source"], n, kind), ("all", n, kind)):
                items[key][0].append(out[rid])
                items[key][1].append(gi[r["group"]])

        def auc_vec(src, kind):
            per_n = []
            for n in (4, 5, 6):
                pos, gp = np.array(items[(src, n, "F")][0]), np.array(items[(src, n, "F")][1])
                neg, gn = np.array(items[(src, n, kind)][0]), np.array(items[(src, n, kind)][1])
                per_n.append([auroc_w(pos, neg, W[b, gp], W[b, gn]) for b in range(B + 1)])
            return np.mean(per_n, axis=0)

        res = {}
        for kind in ("int", "edge"):
            res[kind.upper() + "_46"] = auc_vec("all", kind)
            per_src = {s: auc_vec(s, kind) for s in SRCS}
            res[kind.upper() + "_46_strat"] = np.mean([per_src[s] for s in SRCS], axis=0)
            if kind == "int":
                for s in SRCS:
                    res["INT_46_" + s] = per_src[s]
        res["GAP"] = res["EDGE_46"] - res["INT_46"]
        res["GAP_strat"] = res["EDGE_46_strat"] - res["INT_46_strat"]
        return res

    def ci(v):
        lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
        return [round(float(v[0]), 4), round(float(lo), 4), round(float(hi), 4)]

    arms_out, vecs = {}, {}
    for fam, pre in FAMILIES.items():
        for arm in ARMS:
            runs = [f"{pre}{arm}_s{s}" for s in SEEDS]
            vs = {r: run_vec(r) for r in runs}
            have = [r for r in runs if vs[r] is not None]
            key = f"{fam} {arm}"
            if not have:
                arms_out[key] = dict(seeds_used=[])
                continue
            m = {k: np.mean([vs[r][k] for r in have], axis=0) for k in KEYS}
            vecs[(fam, arm)] = (m, len(have))
            suf = {}
            for r in have:
                v = p2_analyze.score_run(r, req_all)
                suf[r] = None if v is None else v["sufficiency"]
            arms_out[key] = dict(seeds_used=have, mean={k: ci(m[k]) for k in KEYS},
                                 seeds={r: {k: round(float(vs[r][k][0]), 4) for k in ("INT_46", "EDGE_46", "INT_46_strat")}
                                        for r in have},
                                 sufficiency=suf)
    contrasts = {}
    for fam in FAMILIES:
        for a, b in (("A3edge", "A"), ("A23", "A3edge"), ("A23", "A")):
            if (fam, a) in vecs and (fam, b) in vecs:
                for k in ("INT_46", "INT_46_strat", "EDGE_46", "GAP"):
                    contrasts[f"{fam}: {a} - {b} ({k})"] = ci(vecs[(fam, a)][0][k] - vecs[(fam, b)][0][k])

    def complete(fam, arms):
        return all((fam, a) in vecs and vecs[(fam, a)][1] == len(SEEDS) for a in arms)

    def point(fam, a, k="INT_46"):
        return float(vecs[(fam, a)][0][k][0])

    verdict = {}
    for name, fam in (("P7-1 (InternVL count vs coverage)", "internvl"), ("P7-3 (Qwen count vs coverage, 3 seeds)", "qwen")):
        if complete(fam, ARMS):
            d1 = point(fam, "A3edge") - point(fam, "A")
            d2 = point(fam, "A23") - point(fam, "A3edge")
            s1 = point(fam, "A3edge", "INT_46_strat") - point(fam, "A", "INT_46_strat")
            s2 = point(fam, "A23", "INT_46_strat") - point(fam, "A3edge", "INT_46_strat")
            verdict[name] = dict(abs_A3edge_minus_A=round(abs(d1), 4), A23_minus_A3edge=round(d2, 4),
                                 holds=bool(abs(d1) <= 0.04 and d2 >= 0.05),
                                 secondary_stratified=dict(abs_A3edge_minus_A=round(abs(s1), 4),
                                                           A23_minus_A3edge=round(s2, 4),
                                                           holds=bool(abs(s1) <= 0.04 and s2 >= 0.05)))
        else:
            verdict[name] = "incomplete"
    p72 = {}
    for fam in FAMILIES:
        if complete(fam, ("A", "A23")):
            c = contrasts[f"{fam}: A23 - A (INT_46)"]
            p72[fam] = dict(A23_minus_A=c, holds=bool(c[0] >= 0.05 and c[1] > 0))
        else:
            p72[fam] = "incomplete"
    verdict["P7-2 (coverage gain, 3 seeds, each family)"] = p72
    if complete("gemma", ARMS):
        verdict["P7-4 (Gemma count vs coverage, 3 seeds, descriptive)"] = dict(
            A3edge_minus_A=contrasts["gemma: A3edge - A (INT_46)"],
            A3edge_minus_A_strat=contrasts["gemma: A3edge - A (INT_46_strat)"],
            A23_minus_A3edge=contrasts["gemma: A23 - A3edge (INT_46)"])
    verdict["P7-5 (edge-decisive GAP vs 2-img, descriptive)"] = {
        fam: contrasts.get(f"{fam}: A3edge - A (GAP)") for fam in FAMILIES}

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "p7.json"), "w") as f:
        json.dump(dict(arms=arms_out, contrasts=contrasts, verdict=verdict), f, indent=1)
    L = ["# P7 count vs coverage, three families, seeds 1-3 (E3 grid, direct answering)", "",
         "| family arm | seeds | INT_46 [CI] | EDGE_46 | GAP | INT_46 stratified [CI] | INT CLEVR / COCO | seeds INT_46 |",
         "|---|---|---|---|---|---|---|---|"]
    for key, x in arms_out.items():
        if not x["seeds_used"]:
            L.append(f"| {key} | none | | | | | | |")
            continue
        m = x["mean"]
        L.append(f"| {key} | {len(x['seeds_used'])} | {m['INT_46'][0]:.3f} [{m['INT_46'][1]:.3f}, {m['INT_46'][2]:.3f}] | "
                 f"{m['EDGE_46'][0]:.3f} | {m['GAP'][0]:+.3f} | {m['INT_46_strat'][0]:.3f} "
                 f"[{m['INT_46_strat'][1]:.3f}, {m['INT_46_strat'][2]:.3f}] | {m['INT_46_clevr'][0]:.3f} / "
                 f"{m['INT_46_coco'][0]:.3f} | " + ", ".join("%.3f" % s["INT_46"] for s in x["seeds"].values()) + " |")
    L += ["", "| contrast | estimate [95% CI] |", "|---|---|"]
    L += [f"| {k} | {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |" for k, v in contrasts.items()]
    L += ["", "## Sufficiency (per seed)", ""]
    for key, x in arms_out.items():
        for r, sv in (x.get("sufficiency") or {}).items():
            if sv:
                L.append(f"- {r}: " + ", ".join(f"n{n} {c['acc']:.3f}{'' if c['ok'] else ' (below)'}" for n, c in sv.items()))
    L += ["", "Verdict: " + json.dumps(verdict)]
    with open(os.path.join(OUT, "p7.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
