#!/usr/bin/env python
"""POST HOC (not in PREDECLARE.md), descriptive: reliability of the ensemble vote P against truth
growth, pooled over (organism or pair, medium) cells, in bins of P. Shows whether P >= 0.5 is the
right cut, without choosing a new one. Output: data/posthoc_calibration.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import members as M  # noqa: E402

BINS = [(0, 0), (0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (1, 1)]


def label(lo, hi):
    if lo == hi:
        return f"P = {lo:g}"
    return f"{lo:g} {'<' if lo == 0 else '<='} P < {hi:g}"


def table(cells):
    out = []
    for lo, hi in BINS:
        if lo == hi:
            sel = [t for p, t in cells if abs(p - lo) < 1e-9]
        elif hi == 1:
            sel = [t for p, t in cells if lo <= p < 1 - 1e-9]
        else:
            sel = [t for p, t in cells if (p > lo + 1e-12 if lo == 0 else p >= lo) and p < hi - 1e-12]
        out.append({"bin": label(lo, hi), "n": len(sel), "truth_rate": (sum(sel) / len(sel)) if sel else None})
    return out


def main():
    import comm_eval as CE, power_check as PC
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    I = json.load(open(os.path.join(HERE, "data", "member_index.json")))
    media = sorted(k for k in CE.load_media() if k != "glucose")
    org = {g: M.organism(g, S, I) for g in S}
    c1 = []
    for g, o in org.items():
        T = M.biolog_calls(o["truth"]["rec"]); P = {m: 0.0 for m in T}
        for e in o["members"]:
            for m, c in M.biolog_calls(e["rec"]).items():
                P[m] += e["w"] * c
        c1 += [(round(P[m], 9), T[m]) for m in T]  # round off float-sum noise: a vote of 1 can sum to 0.9999999999999999
    c2 = []
    for a, b in PC.ranked_pairs(sorted(S))[:PC.N_PAIRS]:
        d = os.path.join(HERE, "data", "comms", f"{a}__{b}")
        T = set(json.load(open(os.path.join(d, "truth.json")))["cogrow"]); P = {m: 0.0 for m in media}
        for i, ea in enumerate(org[a]["members"]):
            for k, eb in enumerate(org[b]["members"]):
                for m in json.load(open(os.path.join(d, f"ens_{i}_{k}.json")))["cogrow"]:
                    P[m] += ea["w"] * eb["w"]
        c2 += [(round(P[m], 9), int(m in T)) for m in media]
    out = {"stage1": table(c1), "stage2": table(c2)}
    for k, v in out.items():
        print(k); [print(f"  {r['bin']:<16} n {r['n']:>6}  truth grows {r['truth_rate'] if r['truth_rate'] is None else round(r['truth_rate'], 3)}") for r in v]
    json.dump(out, open(os.path.join(HERE, "data", "posthoc_calibration.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
