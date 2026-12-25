#!/usr/bin/env python
"""Build one GEM per ensemble member genome by the GEM flux harness's own procedure
(prFBA/gem_flux_validation/scripts/run_models.build_model: draft -> ATP correction ->
glucose gapfill -> gates, Biolog panel, genome-scale ATP), with the SOURCE organism's
template for every member, so only gene content varies (harness DESIGN, "What is held fixed").

A member whose function set equals a model the harness already built (same template and
fn_digest, record found in data/main/rows) is reused, not rebuilt.

Genome dicts: read from the shared prFBA genome cache when present (read only); a genome it
lacks is fetched from BV-BRC into this pilot's own cache (cache/genomes), never the shared one.

Run with PYTHONPATH=/home/freiburger/Documents/ModelSEEDpy-c2e31a0 (gf_core.check_pins).
  --identity GID   rebuild GID's truth model through this path and compare with the harness
                   record (reaction set, gapfill solution, Biolog vector, glucose growth)
Outputs: data/members/<template>_<digest>.json (record) and models/<template>_<digest>.json.gz;
data/member_index.json maps (organism, member genome) -> (template, digest, source).
"""
import argparse
import glob
import gzip
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
HS = "/home/freiburger/Documents/prFBA/gem_flux_validation/scripts"
HD = "/home/freiburger/Documents/prFBA/gem_flux_validation/data/main"
sys.path.insert(0, HS)
import gf_core as G  # noqa: E402
import run_models as RM  # noqa: E402

LOCAL_CACHE = os.path.join(HERE, "cache", "genomes")
REC_DIR = os.path.join(HERE, "data", "members")
MODEL_DIR = os.path.join(HERE, "models")


def genome_dict(gid):
    import build_synthetic_genomes as BSG
    shared = os.path.join(G.GENOME_CACHE, f"{gid}.json")
    if os.path.exists(shared):
        return BSG.load_source_genome(shared)
    return BSG.build_genome(str(gid), LOCAL_CACHE, "fast")


def harness_records():
    """{(template, digest): record} for every model the harness built."""
    out = {}
    for p in glob.glob(os.path.join(HD, "rows", "*.json")):
        row = json.load(open(p))
        for dig, rec in row.get("models", {}).items():
            out[(row["template"], dig)] = rec
    return out


def atomic_json(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def build_one(job):
    """One member model. job = {template, digest, functions, genome_id}."""
    G.worker_init()
    import cobra
    tk, dig = job["template"], job["digest"]
    rp = os.path.join(REC_DIR, f"{tk}_{dig}.json")
    t0 = time.time()
    try:
        w = {fn: 1.0 for fn in job["functions"]}
        mid = G.safe_id(tk, dig)
        mdl, _fp, rec = RM.build_model(w, tk, mid, "glucose")
        tab = RM.media_table()
        rec["pfba"] = RM.flux_block(mdl, ["glucose"], tab)
        rec["status"] = "ok"
        mp = os.path.join(MODEL_DIR, f"{tk}_{dig}.json.gz")
        with gzip.open(f"{mp}.{os.getpid()}.tmp", "wt") as fh:
            json.dump(cobra.io.model_to_dict(mdl), fh)
        os.replace(f"{mp}.{os.getpid()}.tmp", mp)
    except Exception as exc:  # noqa: BLE001
        rec = {"status": "error", "error": f"{type(exc).__name__}: {exc}",
               "traceback": traceback.format_exc()[-3000:]}
    rec["genome_id"] = job["genome_id"]
    rec["template"] = tk
    rec["digest"] = dig
    rec["t_total"] = round(time.time() - t0, 2)
    import resource
    rec["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    atomic_json(rec, rp)
    return job["genome_id"], tk, dig, rec["status"], rec["t_total"], rec.get("error", "")


def identity(gid):
    """Rebuild a harness truth model through build_one and compare it with the harness record."""
    S = json.load(open(os.path.join(HD, "plan.json")))["organisms"]
    o = S[gid]
    tk, dig = o["template"], o["arms"]["truth"]["fn_digest"]
    fns = sorted(G.function_set(genome_dict(gid)))
    assert G.fn_digest(fns) == dig, "function-set digest differs from the harness plan"
    global REC_DIR, MODEL_DIR
    REC_DIR = os.path.join(HERE, "data", "identity")
    MODEL_DIR = REC_DIR
    os.makedirs(REC_DIR, exist_ok=True)
    build_one({"template": tk, "digest": dig, "functions": fns, "genome_id": gid})
    new = json.load(open(os.path.join(REC_DIR, f"{tk}_{dig}.json")))
    old = json.load(open(os.path.join(HD, "rows", f"{gid}.json")))["models"][dig]
    checks = {
        "final_rxns": new["final"]["rxns"] == old["final"]["rxns"],
        "gapfill_new_rxn": new["gapfill"]["new_rxn"] == old["gapfill"]["new_rxn"],
        "gapfill_sinks": new["gapfill"]["sinks"] == old["gapfill"]["sinks"],
        "biolog": new["biolog"] == old["biolog"],
        "glucose": new["growth"]["glucose"] == old["growth"]["glucose"],
    }
    out = {"genome_id": gid, "template": tk, "digest": dig, "checks": checks,
           "pass": all(checks.values())}
    atomic_json(out, os.path.join(REC_DIR, "identity_check.json"))
    print(json.dumps(out, indent=1))
    return out["pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--identity")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    G.check_pins()
    if args.identity:
        sys.exit(0 if identity(args.identity) else 1)
    os.makedirs(REC_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOCAL_CACHE, exist_ok=True)
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    have = harness_records()
    index, jobs, seen = {}, [], set()
    t = time.time()
    from concurrent.futures import ThreadPoolExecutor
    need = sorted({m["genome_id"] for o in S.values() for m in o["members"]})
    with ThreadPoolExecutor(4) as ex:     # BV-BRC fetches for genomes the shared cache lacks
        fsets = dict(zip(need, ex.map(lambda x: sorted(G.function_set(genome_dict(x))), need)))
    print(f"{len(need)} member genomes ready in {time.time() - t:.0f}s", flush=True)
    for g, o in S.items():
        tk = o["template"]
        for m in o["members"]:
            x = m["genome_id"]
            fns = fsets[x]
            dig = G.fn_digest(fns)
            if (tk, dig) in have:
                src = "harness"
            elif os.path.exists(os.path.join(REC_DIR, f"{tk}_{dig}.json")):
                src = "pilot"
            else:
                src = "pilot"
                if (tk, dig) not in seen:
                    seen.add((tk, dig))
                    jobs.append({"template": tk, "digest": dig, "functions": fns,
                                 "genome_id": x})
            index.setdefault(g, {})[x] = {"template": tk, "digest": dig, "source": src,
                                          "n_functions": len(fns)}
    atomic_json(index, os.path.join(HERE, "data", "member_index.json"))
    n_h = sum(1 for g in index for x in index[g].values() if x["source"] == "harness")
    print(f"members indexed in {time.time() - t:.0f}s; harness-reused {n_h}; "
          f"to build {len(jobs)}", flush=True)
    if args.limit:
        jobs = jobs[:args.limit]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        n = 0
        for res in pool.imap_unordered(build_one, jobs):
            n += 1
            print(time.strftime("%H:%M:%S"), f"{n}/{len(jobs)}", *res, flush=True)


if __name__ == "__main__":
    main()
