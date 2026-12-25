"""Shared loaders: an organism's arms (truth, union, ensemble members) with their records,
gate status, renormalised weights and model files. Read only."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HD = "/home/freiburger/Documents/prFBA/gem_flux_validation/data/main"
HS = "/home/freiburger/Documents/prFBA/gem_flux_validation/scripts"
if HS not in sys.path:
    sys.path.insert(0, HS)


def _score():
    import score as SC
    return SC


_ROWS = {}


def harness_row(gid):
    if gid not in _ROWS:
        _ROWS[gid] = json.load(open(os.path.join(HD, "rows", f"{gid}.json")))
    return _ROWS[gid]


_HREC = None


def harness_record(tk, dig):
    """A harness model record by (template, digest), from any organism's row."""
    global _HREC
    if _HREC is None:
        import glob
        _HREC = {}
        for p in glob.glob(os.path.join(HD, "rows", "*.json")):
            row = json.load(open(p))
            for d, rec in row.get("models", {}).items():
                _HREC[(row["template"], d)] = rec
    return _HREC.get((tk, dig))


def model_path(tk, dig, source):
    if source == "harness":
        return os.path.join(HD, "models", f"{tk}_{dig}.json.gz")
    return os.path.join(HERE, "models", f"{tk}_{dig}.json.gz")


def member_record(tk, dig, source):
    if source == "harness":
        return harness_record(tk, dig)
    p = os.path.join(HERE, "data", "members", f"{tk}_{dig}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def gate(rec):
    if rec is None or rec.get("status") == "error":
        return False, "missing_or_error"
    return _score().model_gates(rec)


def organism(gid, sample=None, index=None):
    """{template, truth: {...}, union: {...}, members: [{genome_id, w, digest, source, rec,
    path}] (passing only, weights renormalised), dropped: [...]}"""
    S = sample or json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    I = index or json.load(open(os.path.join(HERE, "data", "member_index.json")))
    o = S[gid]
    tk = o["template"]
    row = harness_row(gid)
    truth = {"digest": o["truth_digest"], "rec": row["models"][o["truth_digest"]],
             "path": model_path(tk, o["truth_digest"], "harness")}
    union = {"digest": o["union"]["digest"], "rec": row["models"][o["union"]["digest"]],
             "path": model_path(tk, o["union"]["digest"], "harness"), "n": o["union"]["n"]}
    kept, dropped = [], []
    for m in o["members"]:
        x = I[gid][m["genome_id"]]
        rec = member_record(tk, x["digest"], x["source"])
        ok, why = gate(rec)
        e = {"genome_id": m["genome_id"], "w": m["w"], "digest": x["digest"],
             "source": x["source"], "is_rep": m["is_rep"], "identity": m["identity"]}
        if ok:
            e["rec"] = rec
            e["path"] = model_path(tk, x["digest"], x["source"])
            kept.append(e)
        else:
            e["reason"] = why
            dropped.append(e)
    tot = sum(e["w"] for e in kept)
    for e in kept:
        e["w"] = e["w"] / tot
    return {"template": tk, "stratum": o["stratum"], "truth": truth, "union": union,
            "members": kept, "dropped": dropped}


def biolog_calls(rec):
    """Scored Biolog calls {medium: 0/1} (harness rule: Amendment-2 non-test media dropped)."""
    SC = _score()
    return {k: int(v > SC.GROWTH) for k, v in SC.biolog_calls(rec).items()}
