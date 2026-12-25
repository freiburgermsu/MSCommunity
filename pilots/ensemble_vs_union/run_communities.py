#!/usr/bin/env python
"""Stage 2 (PREDECLARE.md): solve the 40 frozen pairs as MSCommunity communities, for the
truth arm, the union arm and every combination of the two organisms' passing ensemble members.
One job = one community. Resumable: a job whose output exists is skipped.
Output: data/comms/<a>__<b>/<arm>.json, arm = truth | union | ens_<i>_<j>."""
import gzip
import json
import os
import sys
import time
import traceback
from itertools import product
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "data", "comms")


def load_model(path, mid):
    import cobra
    m = cobra.io.model_from_dict(json.load(gzip.open(path, "rt")))
    m.id = mid
    return m


def job(j):
    import comm_eval as CE
    t = time.time()
    out = {"pair": j["pair"], "arm": j["arm"], "digests": j["digests"], "w": j["w"]}
    try:
        ms = [load_model(p, mid) for p, mid in zip(j["paths"], ("mA", "mB"))]
        comm = CE.build_community(ms, "c")
        media = CE.load_media()
        v = CE.cogrowth(comm, media)
        out["glucose"] = v.pop("glucose")
        out["cogrow"] = sorted(k for k, x in v.items() if x > 0)
        out["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        out["status"] = "error"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-2000:]
    out["t"] = round(time.time() - t, 2)
    tmp = f"{j['out']}.{os.getpid()}.tmp"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, j["out"])
    return j["pair"], j["arm"], out["status"], out["t"]


def jobs():
    import members as M
    import power_check as PC
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    I = json.load(open(os.path.join(HERE, "data", "member_index.json")))
    pairs = PC.ranked_pairs(sorted(S))[:PC.N_PAIRS]
    org = {g: M.organism(g, S, I) for g in S}
    out = []
    for a, b in pairs:
        d = os.path.join(OUT, f"{a}__{b}")
        os.makedirs(d, exist_ok=True)
        A, B = org[a], org[b]
        arms = [("truth", A["truth"], B["truth"], 1.0), ("union", A["union"], B["union"], 1.0)]
        for (i, x), (k, y) in product(enumerate(A["members"]), enumerate(B["members"])):
            arms.append((f"ens_{i}_{k}", x, y, x["w"] * y["w"]))
        for arm, x, y, w in arms:
            p = os.path.join(d, f"{arm}.json")
            if os.path.exists(p):
                continue
            out.append({"pair": [a, b], "arm": arm, "paths": [x["path"], y["path"]],
                        "digests": [x["digest"], y["digest"]], "w": w, "out": p})
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    js = jobs()
    print(time.strftime("%H:%M:%S"), f"{len(js)} community jobs, {args.workers} workers", flush=True)
    n = 0
    with get_context("spawn").Pool(args.workers, maxtasksperchild=10) as pool:
        for res in pool.imap_unordered(job, js, chunksize=1):
            n += 1
            if n % 25 == 0 or res[2] != "ok":
                print(time.strftime("%H:%M:%S"), f"{n}/{len(js)}", *res, flush=True)
    print(time.strftime("%H:%M:%S"), "done", flush=True)


if __name__ == "__main__":
    main()
