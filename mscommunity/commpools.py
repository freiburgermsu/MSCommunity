# -*- coding: utf-8 -*-
"""Cell-bound compounds that templates leave in the extracellular compartment.

A community model gives its members one shared extracellular compartment: that is what lets them
feed each other. Every species written in that compartment is therefore tradeable, whether or not
the molecule can leave a cell. Genome-scale reconstruction templates place a handful of species
there that are membrane-integral or cytosolic, above all the **quinone/quinol redox carriers and
cytochrome c**. In a single-organism model this is harmless bookkeeping: the species is in a
compartment the model never shares. Assemble the same members into a community and the carriers
become a shared pool, so one member reduces a quinol and another oxidises it -- electron transfer
between cells through a molecule that is held in a lipid membrane and has no transporter.

Measured in one 88-member community of an H2/CO2-fed bioreactor, the shared methylmenaquinol pool
supplied half of the dominant methanogen's methanogenesis electrons, through gene-less gapfilled
reactions whose return path is thermodynamically impossible; the hydrogen taken up per methane fell
from the stoichiometric 4 to 2 in that member. Across five days the community's H2 per CH4 was 3.38
to 3.76 instead of about 3.97, and on one day the parsimonious solve failed outright until the pool
was removed. See the quinone section of `pilots/` in the codiffusion study for the numbers.

What this module does
    cell_bound_species   the listed compounds a model places in its extracellular compartment, and
                         the reactions that put them there (a report; changes nothing)
    confine_cell_bound   move them into the cell: every reaction that uses one of them extracellularly
                         is rewritten against the intracellular species, and the reactions and
                         exchanges that leaves meaningless are removed

It changes no reaction direction, deletes no enzyme and does not touch biomass. A reaction keeps its
bounds, its gene rule and its notes; only the compartment of the listed species changes. After it, a
member's carriers are its own, so a community built from those members cannot trade them.

Two reaction kinds are removed rather than rewritten, because after the move they would say nothing
or something false:
  * a reaction whose species all cancel -- a transporter that only carried the compound across the
    membrane. There is no quinone transporter;
  * a reaction that holds the compound on BOTH sides, i.e. a transporter that carried something else
    along with it (a quinol:H+ symport). Rewriting such a reaction cancels the carrier and leaves the
    co-transported species crossing the membrane for free, which for a proton is an energy-generating
    cycle in its own right. The whole reaction goes, and the report names it.
  * the exchange of a listed compound, once nothing extracellular uses it. An exchange that was open
    for uptake is reported separately: the model was being fed the compound from the medium.

Defaults
    MEMBRANE_REDOX_CARRIERS   the ModelSEED ids of the quinones, quinols and cytochrome c that the
                              GramPos, GramNeg and Archaea v7 templates place extracellularly.
                              Methanophenazine is NOT here: those templates already keep it inside.
Pass `compounds` to use another set. The default is deliberately narrow: every id in it is a
membrane-integral or periplasm-bound redox carrier that no transporter moves between cells. Other
misplaced species exist in these templates (phosphorylated sugars, acyl carriers, cofactors), but
each needs its own evidence, and some are genuinely transported when a medium supplies them.

    from mscommunity.commpools import confine_cell_bound, cell_bound_species
    report = confine_cell_bound(member_model)              # before building the community

`build_from_species_models(..., confine_cell_bound=True)` does this to every member as it merges
them. It is off by default so that no existing pipeline changes under its users; the same function
warns whenever it finds such a pool, so the finding is not silent.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# quinones, quinols and cytochrome c that ModelSEED's GramPos/GramNeg/Archaea v7 templates write in
# the extracellular compartment. Names are the templates' own.
MEMBRANE_REDOX_CARRIERS = {
    "cpd11451": "mql7 (methylmenaquinol-7)",
    "cpd11606": "Menaquinone 7",
    "cpd17026": "methylmenaquinol 7",
    "cpd17027": "methylmenaquinone 7",
    "cpd15352": "2-Demethylmenaquinone 8",
    "cpd15353": "2-Demethylmenaquinol 8",
    "cpd15499": "Menaquinol 8",
    "cpd15500": "Menaquinone 8",
    "cpd15560": "Ubiquinone-8",
    "cpd15561": "Ubiquinol-8",
    "cpd11665": "QH2 (generic quinol)",
    "cpd11669": "Q (generic quinone)",
    "cpd00109": "Cytochrome c3+",
    "cpd00110": "Cytochrome c2+",
}

_TOL = 1e-9
_SUFFIX = re.compile(r"_([a-z])(\d*)$")


def _base_id(met):
    """the compound id without its compartment suffix: cpd17026_e0 -> cpd17026, cpd17026[e] -> cpd17026"""
    mid = met.id
    m = _SUFFIX.search(mid)
    if m:
        return mid[: m.start()]
    return re.sub(r"\[[a-z]\d*\]$", "", mid)


def _compartments(model, extracellular=None, cytosol=None):
    """(extracellular, cytosol) compartment ids of a member model, from the metabolites themselves.

    Model conventions differ ("e0"/"c0" in ModelSEED, "e"/"c" elsewhere), so they are read rather
    than assumed. The extracellular compartment is the one the model's exchange reactions touch.
    """
    if extracellular is None:
        seen = {}
        for rxn in model.reactions:
            if rxn.boundary:
                for met in rxn.metabolites:
                    seen[met.compartment] = seen.get(met.compartment, 0) + 1
        if not seen:
            seen = {c: 1 for c in {m.compartment for m in model.metabolites} if str(c).startswith("e")}
        if not seen:
            raise ValueError("no exchange reaction and no 'e' compartment: name the extracellular "
                             "compartment with extracellular=")
        extracellular = max(seen, key=seen.get)
    if cytosol is None:
        inside = {m.compartment for m in model.metabolites} - {extracellular}
        pick = [c for c in inside if str(c).startswith("c")] or sorted(inside, key=str)
        if not pick:
            raise ValueError("the model has only one compartment: name the cytosol with cytosol=")
        cytosol = sorted(pick, key=str)[0]
    return extracellular, cytosol


def cell_bound_species(model, compounds=None, extracellular=None):
    """Which listed compounds this model places extracellularly, and what puts them there.

    Returns {compound id: {"name", "metabolite", "reactions", "exchanges", "transporters"}}, where
    "transporters" are the reactions that hold the compound in both compartments. Changes nothing.
    """
    compounds = MEMBRANE_REDOX_CARRIERS if compounds is None else compounds
    ext = extracellular
    if ext is None:
        try:
            ext, _ = _compartments(model)
        except ValueError:
            return {}
    out = {}
    for met in model.metabolites:
        cid = _base_id(met)
        if met.compartment != ext or cid not in compounds:
            continue
        rxns = sorted(r.id for r in met.reactions)
        both = sorted(r.id for r in met.reactions
                      if any(_base_id(o) == cid and o.compartment != ext for o in r.metabolites))
        out[cid] = {"name": compounds[cid] if isinstance(compounds, dict) else met.name,
                    "metabolite": met.id,
                    "reactions": rxns,
                    "exchanges": sorted(r.id for r in met.reactions if r.boundary),
                    "transporters": both}
    return out


def confine_cell_bound(model, compounds=None, extracellular=None, cytosol=None, printing=False):
    """Move the listed compounds out of the shared extracellular compartment, in place.

    Parameters
    ----------
    model : cobra.Model, a single member (before the community merge).
    compounds : iterable or dict of compound ids; default MEMBRANE_REDOX_CARRIERS.
    extracellular, cytosol : compartment ids; read from the model when omitted.
    printing : bool, print a one-line summary.

    Returns a report dict:
        rewritten        [{"id", "was", "now"}] reactions now using the intracellular species
        removed          [{"id", "was", "why"}] carrier transporters that no longer mean anything
        exchanges_removed    [ids] exchange reactions of the moved compounds
        uptake_removed   [{"id", "lower_bound"}] those exchanges that were open for uptake, i.e. the
                         compound was being supplied by the medium -- worth knowing, since the model
                         loses that supply
        metabolites_removed  [ids] the now-unused extracellular species
        compounds        the compound ids actually found extracellularly
    """
    from cobra import Metabolite

    compounds = MEMBRANE_REDOX_CARRIERS if compounds is None else compounds
    ext, cyt = _compartments(model, extracellular, cytosol)
    rep = {"rewritten": [], "removed": [], "exchanges_removed": [], "uptake_removed": [],
           "metabolites_removed": [], "compounds": [], "extracellular": ext, "cytosol": cyt}
    outside = {m.id: m for m in model.metabolites
               if m.compartment == ext and _base_id(m) in compounds}
    if not outside:
        return rep
    rep["compounds"] = sorted({_base_id(m) for m in outside.values()})

    # the intracellular counterpart of each, created from the extracellular copy where absent
    inside = {}
    for eid, emet in outside.items():
        cid = _base_id(emet)
        want = next((m for m in model.metabolites
                     if m.compartment == cyt and _base_id(m) == cid), None)
        if want is None:
            want = Metabolite(f"{cid}_{cyt}", formula=emet.formula, name=emet.name,
                              charge=emet.charge, compartment=cyt)
            model.add_metabolites([want])
        inside[eid] = want

    # 1. the exchanges of these compounds: remove rather than rewrite, or the compound would stay
    #    enterable from outside under the intracellular name
    for eid, emet in outside.items():
        for rxn in [r for r in model.metabolites.get_by_id(eid).reactions if r.boundary]:
            rep["exchanges_removed"].append(rxn.id)
            if rxn.lower_bound < -_TOL:
                rep["uptake_removed"].append({"id": rxn.id, "lower_bound": float(rxn.lower_bound)})
            model.remove_reactions([rxn], remove_orphans=False)

    # 2. every other reaction that uses one extracellularly
    for rxn in list(model.reactions):
        touched = {m: c for m, c in rxn.metabolites.items() if m.id in outside}
        if not touched:
            continue
        was = rxn.reaction
        # a transporter that carried the compound across the membrane, possibly with something else:
        # rewriting it would cancel the compound and leave the co-transported species crossing for
        # free. The whole reaction goes.
        if any(_base_id(o) == _base_id(m) and o.compartment != ext
               for m in touched for o in rxn.metabolites):
            rep["removed"].append({"id": rxn.id, "was": was,
                                   "why": "transports the compound across the membrane"})
            model.remove_reactions([rxn], remove_orphans=False)
            continue
        rxn.add_metabolites({m: -c for m, c in touched.items()}, combine=True)
        rxn.add_metabolites({inside[m.id]: c for m, c in touched.items()}, combine=True)
        zero = [m for m, c in rxn.metabolites.items() if abs(c) < _TOL]
        if zero:
            rxn.subtract_metabolites({m: rxn.metabolites[m] for m in zero})
        if not rxn.metabolites:
            rep["removed"].append({"id": rxn.id, "was": was, "why": "nothing left after the move"})
            model.remove_reactions([rxn], remove_orphans=False)
        else:
            rep["rewritten"].append({"id": rxn.id, "was": was, "now": rxn.reaction})

    # 3. whatever is left outside is unused
    for eid in outside:
        met = model.metabolites.get_by_id(eid)
        if not met.reactions:
            rep["metabolites_removed"].append(eid)
            model.remove_metabolites([met])
    if printing:
        print(f"{model.id}: {len(rep['compounds'])} cell-bound compound(s) moved from {ext} to {cyt}; "
              f"{len(rep['rewritten'])} reaction(s) rewritten, {len(rep['removed'])} removed, "
              f"{len(rep['exchanges_removed'])} exchange(s) removed")
    return rep


def warn_cell_bound(models, compounds=None, extracellular=None):
    """Log a warning naming the members that place a listed compound extracellularly.

    Called by build_from_species_models so the finding is never silent. Returns {member id: report}.
    """
    found = {}
    for model in models:
        try:
            hit = cell_bound_species(model, compounds=compounds, extracellular=extracellular)
        except ValueError:
            continue
        if hit:
            found[model.id] = hit
    if found:
        every = sorted({c for hit in found.values() for c in hit})
        logger.warning(
            "%d of %d members place cell-bound compounds in the shared extracellular compartment "
            "(%s). In a community these become a shared pool, so members can pass reduced carriers "
            "to one another through molecules that cannot leave a cell. Pass "
            "confine_cell_bound=True to move them into each member, or see "
            "mscommunity.commpools.", len(found), len(models), ", ".join(every))
    return found
