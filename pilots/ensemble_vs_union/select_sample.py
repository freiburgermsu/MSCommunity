#!/usr/bin/env python
"""Freeze the pilot's organisms and each one's ensemble members (PREDECLARE.md).

Organisms: bacteria of the GEM flux harness's 200 (prFBA/gem_flux_validation/data/main/plan.json)
whose truth model and V4-self-excluded union model both pass the harness gates
(score.model_gates) and whose truth model grows on >= 1 scored Biolog medium (the harness's
'informative' filter). Stratified by the V4 union's selection size (1 | 2 | >=3), ranked by
sha256("ensvu-v1|" + genome_id), PER_STRATUM from each.

Ensemble members of one organism: the E3 neighbour list of its V4 hit record after the harness's
self-exclusion (score_genecap.exclude_self_record at 0.987, the record the union arm was selected
from). An organism whose union has more than K_MAX genomes is not eligible, so every union genome
is an ensemble member (the reps lead the list at w = 1): pfunc_estimator.neighbours_from_hits(rec, reps=union reps, dedup='species',
reps_first=True), K = 100, w_j = exp(-(id_1 - id_j)/0.02), the production rule. Members are the
fewest neighbours, in descending weight (stable in list order), whose weight reaches COVER of the
list's total, capped at K_MAX; their weights are renormalised. Each member is one whole BV-BRC
genome, so each ensemble model is a real organism's network.

Output: data/sample.json
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
H = "/home/freiburger/Documents/prFBA/gem_flux_validation"
sys.path.insert(0, os.path.join(H, "scripts"))
import plan as GP  # noqa: E402  (sets the region_validation paths; gf_core as GP.G)
import score as SC  # noqa: E402

SALT = "ensvu-v1"
PER_STRATUM = 10
K_MAX = 8
COVER = 0.95
ARM = "s16_v4_excl"


def rank(g):
    return hashlib.sha256(f"{SALT}|{g}".encode()).hexdigest()


def stratum(n):
    return "1" if n == 1 else ("2" if n == 2 else ">=3")


def main():
    import pfunc_estimator as P
    import score_genecap as SG
    G = GP.G
    plan = json.load(open(os.path.join(H, "data/main/plan.json")))["organisms"]
    rows_dir = os.path.join(H, "data/main/rows")
    elig, why = [], {}
    for g, o in plan.items():
        if o["template"] == "archaea":
            why[g] = "archaea"
            continue
        rp = os.path.join(rows_dir, f"{g}.json")
        if not os.path.exists(rp):
            why[g] = "no_row"
            continue
        row = json.load(open(rp))
        if row.get("status") != "ok":
            why[g] = "row_error"
            continue
        t = row["models"][o["arms"]["truth"]["fn_digest"]]
        a = o["arms"][ARM]
        if not a.get("reps"):
            why[g] = "union_abstains"
            continue
        u = row["models"][a["fn_digest"]]
        ok_t, r_t = SC.model_gates(t)
        ok_u, r_u = SC.model_gates(u)
        if not ok_t:
            why[g] = f"truth_gate:{r_t}"
            continue
        if not ok_u:
            why[g] = f"union_gate:{r_u}"
            continue
        if not SC.positives(SC.biolog_calls(t), SC.GROWTH):
            why[g] = "truth_not_informative"
            continue
        if a["n"] > K_MAX:
            # the ensemble must contain every union genome, or merged-vs-separate is confounded
            why[g] = "union_n_above_k_max"
            continue
        elig.append(g)
    print(f"eligible {len(elig)} of {len(plan)}", flush=True)

    by = {}
    for g in elig:
        by.setdefault(stratum(plan[g]["arms"][ARM]["n"]), []).append(g)
    sample = []
    for s in ("1", "2", ">=3"):
        pick = sorted(by.get(s, []), key=rank)[:PER_STRATUM]
        sample += pick
        print(f"stratum {s}: {len(by.get(s, []))} eligible, {len(pick)} drawn", flush=True)

    t0 = time.time()
    hits = GP.stream_hits({f"{g}__V4" for g in sample})
    print(f"hits streamed {len(hits)} in {time.time() - t0:.0f}s", flush=True)
    out = {"meta": {"salt": SALT, "per_stratum": PER_STRATUM, "k_max": K_MAX, "cover": COVER,
                    "arm": ARM, "tau": P.TAU, "K": P.K, "n_eligible": len(elig),
                    "eligible_by_stratum": {k: len(v) for k, v in by.items()},
                    "excluded_reasons": {r: sum(1 for x in why.values() if x == r)
                                         for r in sorted(set(why.values()))}},
           "organisms": {}}
    cache = G.GENOME_CACHE
    for g in sample:
        o = plan[g]
        a = o["arms"][ARM]
        rec, n_rm = SG.exclude_self_record(hits[f"{g}__V4"], g, SG._src_taxon_id(g), 0.987)
        info = {}
        nb = P.neighbours_from_hits(rec, reps=a["reps"], dedup="species", reps_first=True,
                                    info=info)
        tot = sum(w for _, w in nb)
        order = sorted(range(len(nb)), key=lambda i: (-nb[i][1], i))
        members, cum = [], 0.0
        for i in order:
            if len(members) >= K_MAX or cum >= COVER * tot:
                break
            members.append(nb[i])
            cum += nb[i][1]
        wsum = sum(w for _, w in members)
        ids = {str(h["genome_id"]): float(h["identity"]) for h in rec.get("top20", [])}
        out["organisms"][g] = {
            "template": o["template"], "stratum": stratum(a["n"]), "lineage": o["lineage"],
            "truth_digest": o["arms"]["truth"]["fn_digest"],
            "union": {"reps": a["reps"], "n": a["n"], "digest": a["fn_digest"],
                      "best_identity": a.get("best_identity")},
            "neighbours": {"n": len(nb), "total_weight": round(tot, 6), "info": info},
            "members": [{"genome_id": str(x), "w": round(w / wsum, 6), "w_raw": round(w, 6),
                         "identity": ids.get(str(x)), "is_rep": str(x) in set(a["reps"]),
                         "cached": os.path.exists(os.path.join(cache, f"{x}.json"))}
                        for x, w in members],
            "covered_weight": round(cum / tot, 4) if tot else None,
        }
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "data", "sample.json"), "w"), indent=1)
    ms = [m for o in out["organisms"].values() for m in o["members"]]
    print(f"members {len(ms)}; distinct genomes {len({m['genome_id'] for m in ms})}; "
          f"cached {sum(m['cached'] for m in ms)}", flush=True)
    for g, o in out["organisms"].items():
        print(g, o["stratum"], "n_nb", o["neighbours"]["n"], "members", len(o["members"]),
              "cover", o["covered_weight"], "ids", [m["identity"] for m in o["members"]])


if __name__ == "__main__":
    main()
