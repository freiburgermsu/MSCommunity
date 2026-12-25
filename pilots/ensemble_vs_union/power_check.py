#!/usr/bin/env python
"""Truth-only community power check, run BEFORE any ensemble model is built (PREDECLARE.md):
do pairs of truth models co-grow on enough scored Biolog media for the community stage to
carry signal? Pairs: all pairs of the frozen sample ranked by sha256("ensvu-v1|pair|a|b"),
first N_PAIRS. Output: data/power_check.json"""
import gzip
import hashlib
import json
import os
import sys
import time
from itertools import combinations
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = "/home/freiburger/Documents/prFBA/gem_flux_validation/data/main"
N_PAIRS = 40
SALT = "ensvu-v1"


def pair_rank(a, b):
    return hashlib.sha256(f"{SALT}|pair|{a}|{b}".encode()).hexdigest()


def ranked_pairs(gids):
    return sorted((tuple(sorted(p)) for p in combinations(gids, 2)), key=lambda p: pair_rank(*p))


def load_model(tmpl, digest, mid):
    import cobra
    m = cobra.io.model_from_dict(json.load(gzip.open(f"{H}/models/{tmpl}_{digest}.json.gz", "rt")))
    m.id = mid
    return m


def solo_calls(gid, digest, scored):
    row = json.load(open(f"{H}/rows/{gid}.json"))
    vec = {}
    for p, v in row["models"][digest]["biolog"].items():
        vec.update(v)
    return {k for k, x in vec.items() if k in scored and x > 1e-5}


def job(pair):
    import comm_eval as CE
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    media = CE.load_media()
    scored = {k: v for k, v in media.items() if k != "glucose"}
    ms = [load_model(S[g]["template"], S[g]["truth_digest"], "m" + g.replace(".", "_"))
          for g in pair]
    t = time.time()
    comm = CE.build_community(ms, "pc_" + "_".join(x.replace(".", "_") for x in pair))
    v = CE.cogrowth(comm, media)
    pos = {k for k, x in v.items() if x > 0 and k != "glucose"}
    solos = {g: solo_calls(g, S[g]["truth_digest"], scored) for g in pair}
    both = set.intersection(*solos.values())
    return {"pair": list(pair), "glucose": v["glucose"], "n_cogrow": len(pos),
            "n_solo_both": len(both), "n_facilitated": len(pos - both),
            "n_lost": len(both - pos), "cogrow": sorted(pos),
            "n_solo": {g: len(s) for g, s in solos.items()}, "t": round(time.time() - t, 1)}


def main():
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    pairs = ranked_pairs(sorted(S))[:N_PAIRS]
    with get_context("spawn").Pool(4, maxtasksperchild=4) as pool:
        res = pool.map(job, pairs, chunksize=1)
    json.dump(res, open(os.path.join(HERE, "data", "power_check.json"), "w"), indent=1)
    import statistics as st
    nc = [r["n_cogrow"] for r in res]
    print("pairs", len(res), "glucose co-growth", sum(r["glucose"] > 0 for r in res))
    print("co-growth media per pair: median", st.median(nc), "mean", round(st.mean(nc), 2),
          "zero", sum(x == 0 for x in nc), "<=1", sum(x <= 1 for x in nc), "max", max(nc))
    print("facilitated (community grows, a member can't alone):",
          sum(r["n_facilitated"] for r in res), "in", sum(r["n_facilitated"] > 0 for r in res),
          "pairs; lost:", sum(r["n_lost"] for r in res))
    print("solo positives per member: median",
          st.median([x for r in res for x in r["n_solo"].values()]))
    print("time per pair median", st.median([r["t"] for r in res]))


if __name__ == "__main__":
    main()
