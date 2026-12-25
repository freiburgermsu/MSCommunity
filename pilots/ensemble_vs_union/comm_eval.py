#!/usr/bin/env python
"""Community readouts for the ensemble-vs-union pilot (see PREDECLARE.md).

Every community is an MSCommunity built from member GEMs of the prFBA GEM flux harness
(prFBA/gem_flux_validation), solved on the harness's own media with the harness's own
medium rule, so a community call and a single-model call mean the same thing.

Fixed community settings (identical for truth, union and every ensemble draw):
  * equal declared abundances; close_member_drains=True, so v_bio_m = a_m * v_bio1 and the
    community grows only if every member grows;
  * kinetic_coeff = 1e6: MSCommunity always installs the *_commKin rows, and its default
    (750) is below some members' solo saturation kappa (MSCommunity docstring), which would
    turn a flux-cost artefact into a false "no growth". At 1e6 the rows do not bind, so the
    readouts are stoichiometric feasibility of the merged network;
  * medium rule = phenotype_arm.set_media_bounds: every EX_ at (0, 100), then the medium's
    own bounds; growth call at bio1 > 1e-5 (gf_core.GROWTH_THRESH).

Readouts per community (one solve per medium):
  cogrow[medium]   community growth rate (max bio1), 0 below threshold
  on glucose also  the community pFBA exchange vector (secondary)
"""
import os
import sys
import time

MSD = "/home/freiburger/Documents/ModelSEEDDatabase-e8446e3e"
KB_MEDIA = os.path.join(MSD, "Media", "media_list_with_meta.txt")
GLUCOSE_MEDIUM = "Carbon-D-Glucose"
BIOLOG_PREFIXES = ("Carbon-", "Nitrogen-", "Phosphate-", "Sulfate-")
GROWTH_THRESH = 1e-5
DEFAULT_EXCRETION = 100.0
KAPPA = 1e6

HARNESS_SCRIPTS = "/home/freiburger/Documents/prFBA/gem_flux_validation/scripts"


def _parse(f):
    cpds = {}
    for tok in f[5:]:
        p = tok.split(";")
        if len(p) >= 3 and p[0]:
            cpds[p[0]] = (-float(p[2]), -float(p[1]))   # KBase min;max uptake -> cobra (lb, ub)
    return cpds


def load_media():
    """{name: {cpd: (lb, ub)}}: the 329 minimal Biolog media (phenotype_arm.load_kbase_media,
    minimal_only=True, the four prefixes) less the 6 non-test media of the harness's
    Amendment 2 (score.nontest_biolog), plus the gapfill medium Carbon-D-Glucose under the key
    'glucose' (gf_core.load_named_medium)."""
    sys.path.insert(0, HARNESS_SCRIPTS)
    import score as SC          # harness scorer: nontest_biolog
    nontest = set(SC.nontest_biolog(KB_MEDIA))
    media, glucose = {}, None
    with open(KB_MEDIA) as fh:
        fh.readline()
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 6:
                continue
            name, minimal = f[0], f[3]
            if name == GLUCOSE_MEDIUM:
                glucose = _parse(f)
            if minimal != "1" or not name.startswith(BIOLOG_PREFIXES):
                continue
            cpds = _parse(f)
            if cpds and name not in nontest:
                media[name] = cpds
    if glucose is None:
        raise KeyError(GLUCOSE_MEDIUM)
    out = {"glucose": glucose}
    out.update(media)
    return out


def set_media_bounds(model, cpds):
    """phenotype_arm.set_media_bounds, verbatim rule."""
    for r in model.reactions:
        if r.id.startswith("EX_"):
            r.bounds = (0.0, DEFAULT_EXCRETION)
    for c, b in cpds.items():
        ex = f"EX_{c}_e0"
        if ex in model.reactions:
            lb, ub = b
            model.reactions.get_by_id(ex).bounds = (lb, max(ub, 0.0))


def build_community(models, cid):
    """MSCommunity of copies of `models` (cobra models with distinct ids), equal abundances."""
    from mscommunity import MSCommunity
    from mscommunity.commhelper import build_from_species_models
    import logging
    logging.getLogger("mscommunity").setLevel(logging.ERROR)
    logging.getLogger("modelseedpy").setLevel(logging.ERROR)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        cm = build_from_species_models([m.copy() for m in models], cid, cid)
        comm = MSCommunity(cm, models, kinetic_coeff=KAPPA, close_member_drains=True)
    return comm


def cogrowth(comm, media, threads=1):
    """{medium: max bio1 (0 below GROWTH_THRESH)} on the community model."""
    mdl = comm.util.model
    try:
        mdl.solver.configuration.threads = threads
    except Exception:  # noqa: BLE001
        pass
    out = {}
    with mdl:
        mdl.objective = "bio1"
        for name, cpds in media.items():
            set_media_bounds(mdl, cpds)
            v = mdl.slim_optimize(error_value=float("nan"))
            out[name] = 0.0 if (v is None or v != v or v < GROWTH_THRESH) else round(float(v), 6)
    return out


def glucose_exchanges(comm, media):
    """Community pFBA exchange vector on glucose (secondary readout); {} if no growth."""
    from cobra.flux_analysis import pfba
    mdl = comm.util.model
    with mdl:
        mdl.objective = "bio1"
        set_media_bounds(mdl, media["glucose"])
        g = mdl.slim_optimize(error_value=float("nan"))
        if not (g == g) or g < GROWTH_THRESH:
            return {}
        try:
            sol = pfba(mdl, fraction_of_optimum=1.0)
        except Exception:  # noqa: BLE001
            return {}
        return {r.id: round(float(sol.fluxes[r.id]), 6) for r in mdl.reactions
                if r.id.startswith("EX_") and abs(sol.fluxes[r.id]) > 1e-9}


if __name__ == "__main__":
    # timing probe on two truth models of the harness
    import gzip
    import json
    import cobra
    plan = json.load(open("/home/freiburger/Documents/prFBA/gem_flux_validation/data/main/"
                          "plan.json"))["organisms"]
    MD = "/home/freiburger/Documents/prFBA/gem_flux_validation/data/main/models"
    gids = [g for g, o in plan.items() if o["template"] == "gramneg"][:2]
    ms = []
    for g in gids:
        o = plan[g]
        d = o["arms"]["truth"]["fn_digest"]
        m = cobra.io.model_from_dict(json.load(gzip.open(f"{MD}/{o['template']}_{d}.json.gz", "rt")))
        m.id = "m" + g.replace(".", "_")
        ms.append(m)
    media = load_media()
    print("media", len(media))
    t = time.time()
    comm = build_community(ms, "probe")
    print("build s", round(time.time() - t, 1))
    t = time.time()
    v = cogrowth(comm, media)
    print("cogrowth s", round(time.time() - t, 1), "positive", sum(1 for x in v.values() if x > 0),
          "glucose", v["glucose"])
    t = time.time()
    ex = glucose_exchanges(comm, media)
    print("pfba s", round(time.time() - t, 1), len(ex))
