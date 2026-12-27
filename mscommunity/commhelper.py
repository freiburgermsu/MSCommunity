from modelseedpy.core.msminimalmedia import bioFlux_check
from modelseedpy.core import NoFluxError, ObjectiveError
from modelseedpy.fbapkg.mspackagemanager import MSPackageManager
from modelseedpy.core.msmodelutl import MSModelUtil
from modelseedpy.core.fbahelper import FBAHelper
from cobra import Model, Reaction, Metabolite
from mscommunity import commpools
from optlang import Constraint, Objective
from cobra.medium import minimal_medium
# from commscores import GEMCompatibility
from cobra.flux_analysis import pfba
from collections import OrderedDict
from optlang.symbolics import Zero
from math import inf, isclose
from pandas import DataFrame
from pprint import pprint
from numpy import mean
import re

import logging

# No basicConfig here: importing a library must not reconfigure the root logger
# or create files in the caller's working directory. Configuring logging is the
# application's decision, so we only take our own named logger.
logger = logging.getLogger(__name__)


def strip_comp(ID):
    ID = ID.replace("-", "~")
    return re.sub("(\_\w\d)", "", ID)

def export_lp(model, name):
    with open(f"{name}.lp", 'w') as out:
        out.write(model.solver.to_lp())

def correct_nonMSID(nonMSobject, output, model_index):
    name, compartment = output
    index = 0 if compartment == "e" else model_index
    nonMSobject.compartment = compartment + str(index)
    comp = re.search(r"(_[a-z]\d+$)", nonMSobject.id)
    if comp is None and rf"[{compartment}]" in nonMSobject.id:  return nonMSobject.id.replace(rf"[{compartment}]", f"_{nonMSobject.compartment}")
    elif comp is None:  return nonMSobject.id + f"_{nonMSobject.compartment}"
    return "_".join([nonMSobject.id.replace(comp.group(), ""), nonMSobject.compartment])


SHARED_BOUNDS_RULES = ("union", "first")
_EXAMPLES = 5          # how many conflicting ids a merge warning quotes


def _missing(value):
    """An unset formula or charge: None, '' or NaN."""
    return value is None or value == "" or (isinstance(value, float) and value != value)


def _stoichiometry(rxn):
    return {met.id: float(coef) for met, coef in rxn.metabolites.items()}


def _probability(rxn):
    """A reaction's probability note (notes["probability"], read by MSProbability.prFBA) as a
    float, or None when it carries none."""
    value = (rxn.notes or {}).get("probability")
    if _missing(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _merge_shared_ids(rxn_versions, met_versions, shared_bounds, member_probabilities=False):
    """Settle every id that more than one member brings (the shared e0 exchanges and metabolites).

    `rxn_versions` / `met_versions` map each final id to [(member id, object), ...] in member order;
    the first object is the one the community keeps. With `member_probabilities`, a shared reaction
    takes the highest of the members' probability notes. Returns a JSON-able record of what differed
    and what was done about it (also stored on the community as notes["shared_id_merge"])."""
    record = {"rule": shared_bounds, "member_probabilities": bool(member_probabilities), "bounds": {},
              "stoichiometry": {}, "formula": {}, "charge": {}, "probability": {},
              "filled": {"formula": [], "charge": [], "probability": []}}
    for rid, versions in rxn_versions.items():
        if len(versions) < 2:
            continue
        kept = versions[0][1]
        stoich = _stoichiometry(kept)
        same_stoich = all(_stoichiometry(r) == stoich for _, r in versions[1:])
        if not same_stoich:
            # not one reaction under one id: nothing can be merged, so the first member's stands
            record["stoichiometry"][rid] = [[mid, r.build_reaction_string()] for mid, r in versions]
        if len({r.bounds for _, r in versions}) > 1:
            entry = {"members": [mid for mid, _ in versions], "bounds": [list(r.bounds) for _, r in versions]}
            if shared_bounds == "union" and same_stoich:
                kept.bounds = (min(r.lower_bound for _, r in versions), max(r.upper_bound for _, r in versions))
            entry["kept"] = list(kept.bounds)
            record["bounds"][rid] = entry
        if not (member_probabilities and same_stoich):
            continue
        given = [(mid, _probability(r)) for mid, r in versions]
        given = [(mid, p) for mid, p in given if p is not None]
        if given:
            # the community has one copy of the reaction, which any member that encodes it can run:
            # it takes the highest of the members' probabilities, as a reaction takes the highest
            # probability among its genes; a member without a note does not disagree
            best = max(p for _, p in given)
            if len({p for _, p in given}) > 1:
                record["probability"][rid] = {"members": [[mid, p] for mid, p in given], "kept": best}
            if _probability(kept) != best:
                if _probability(kept) is None:
                    record["filled"]["probability"].append(rid)
                kept.notes["probability"] = str(best)
                kept.probability = best
    for mid_, versions in met_versions.items():
        if len(versions) < 2:
            continue
        kept = versions[0][1]
        for attr in ("formula", "charge"):
            given = [(mid, getattr(met, attr)) for mid, met in versions if not _missing(getattr(met, attr))]
            if len({value for _, value in given}) > 1:
                record[attr][mid_] = [[mid, value] for mid, value in given]
            if _missing(getattr(kept, attr)) and given:
                # a member that leaves it unset does not disagree with one that sets it
                setattr(kept, attr, given[0][1])
                record["filled"][attr].append(mid_)
    return record


def _warn_merge(record, community_id):
    def quote(entries):
        ids = sorted(entries)
        return ", ".join(f"{i}: {entries[i]}" for i in ids[:_EXAMPLES]) + (" ..." if len(ids) > _EXAMPLES else "")
    if record["bounds"]:
        rule = ("each takes the union of the members' bounds (lowest lower, highest upper bound)"
                if record["rule"] == "union" else "each keeps the bounds of the first member that has it")
        logger.warning("%s: %d reaction ids that several members share carry different bounds in different "
                       "members; %s. Set the community medium explicitly if it should be something else. %s",
                       community_id, len(record["bounds"]), rule,
                       quote({rid: dict(zip(e["members"], map(tuple, e["bounds"]))) for rid, e in record["bounds"].items()}))
    if record["stoichiometry"]:
        logger.warning("%s: %d reaction ids that several members share have different stoichiometry in different "
                       "members, so they are not the same reaction; the first member's is kept and the others are "
                       "dropped. %s", community_id, len(record["stoichiometry"]),
                       quote({rid: dict(v) for rid, v in record["stoichiometry"].items()}))
    for attr in ("formula", "charge"):
        if record[attr]:
            logger.warning("%s: %d shared metabolites have different %ss in different members; the one of "
                           "the first member that sets it is kept. %s", community_id, len(record[attr]), attr,
                           quote({mid: dict(v) for mid, v in record[attr].items()}))
    if record["probability"]:
        # expected whenever members come from different genomes, so not a warning
        logger.info("%s: %d reaction ids that several members share carry different probabilities in "
                    "different members; each takes the highest. %s", community_id, len(record["probability"]),
                    quote({rid: dict(e["members"]) for rid, e in record["probability"].items()}))


def build_from_species_models(org_models, model_id=None, name=None, abundances=None, standardize=False, MSmodel = False,
                              commkinetics=True, copy_models=True, climit=None, o2limit=None, printing=False,
                              build_solver="glpk", final_solver=None, check_energy_cycles=True,
                              shared_bounds="union", member_probabilities=False,
                              confine_cell_bound=False):
    """Merges the input list of single species metabolic models into a community metabolic model

    Parameters
    ----------
    org_models : list<Cobra.Model> to be merged into a community model
    model_id : string specifying community model ID
    name : string specifying community model name
    names : list<string>  human-readable names for models being merged
    abundances : dict<string,float> relative abundances for input models in community model
    cobra_model : bool for whether the raw COBRA model is returned
    standardize: bool for whether the exchanges of each member model will be standardized (True) or just aligned.
    check_energy_cycles: bool; test the assembled community for ATP made from nothing
        (commcycles.energy_from_nothing) and warn if it makes any. Members that are clean on their
        own can close such a cycle through the shared compartment. On by default: one LP, on a copy
        of the community, so the returned model's solver has not been used. It only warns; the
        model is the same with and without it.
    shared_bounds: "union" (default) or "first"; the bounds of a reaction id that several members
        bring, which are the shared e0 exchanges (and any reaction wholly in e0). The community has
        one such reaction, so the members' bounds must be reconciled:
          "union"  lower bound = the lowest of the members' lower bounds, upper bound = the highest
                   of their upper bounds. The shared pool then offers whatever any member's own
                   medium offered, no member loses an uptake it had alone, and the result does not
                   depend on the order of `org_models`.
          "first"  the bounds of the first member in `org_models` that has the reaction.
        Either way the merge is deterministic and a warning lists every shared id whose bounds
        differ between members. An exchange bound is a property of the environment, not of one
        member: a member-specific uptake capacity belongs on that member's transporter, and the
        community medium is best set explicitly after the merge.
    member_probabilities: bool, default False. True for members built from probabilistic genomes
        (prFBA), whose reactions carry notes["probability"]: each shared reaction then takes the
        highest of its members' probabilities (below). False, for members built from ordinary
        genomes, merges as before: nothing reads or writes a probability, and a shared reaction
        keeps the first member's notes like the rest of its properties. True with no member
        reaction carrying a probability logs a warning.

    Every other property of a shared id comes from the first member (in `org_models` order) that has
    it: the reaction object, its stoichiometry and name, and the metabolite object with its name. A
    formula or charge that the first member leaves unset is filled from the next member that sets
    it. A warning names shared reactions whose stoichiometry differs between members (the first is
    kept, the others dropped) and shared metabolites whose members set different formulas or charges.
    What was reconciled is recorded in `model.notes["shared_id_merge"]`.

    Reaction probabilities (prFBA's `notes["probability"]`, also set as the `probability` attribute)
    stay with each member's reactions through the merge, so MSProbability.prFBA on the community
    weights every member reaction exactly as that member's own prFBA does: a member reaction keeps
    its object, notes and attributes and only gains the member's compartment index in its id
    (rxn00001_c0 of member 2 becomes rxn00001_c2), and it keeps its "rxn" prefix. That holds with
    either value of `member_probabilities`; the keyword governs only the shared reactions.

    With member_probabilities=True, a shared reaction (one wholly in e0) exists once in the
    community, and any member that encodes it can run it, so it takes the highest probability among
    the members that set one, as a reaction takes the highest probability among its genes; with one
    copy per member the minimization would route the flux through the cheapest copy, which gives the
    same cost. A member without a note does not disagree, and a reaction no member sets stays
    without one (prFBA's `missing_probability` then applies, as it would to each member alone).
    Shared ids whose members set different values are recorded in
    notes["shared_id_merge"]["probability"]; ids the first member left unset are in
    ["filled"]["probability"]. A shared id whose stoichiometry differs between members is not one
    reaction, and the first member's probability stands with the first member's reaction.

    confine_cell_bound: bool, default False. The members share one extracellular compartment, so
        every species in it is tradeable between them. Reconstruction templates place a few
        membrane-integral species there -- the quinone/quinol carriers and cytochrome c -- which no
        transporter moves between cells, and in a community those become a shared pool that carries
        electrons from one member to another (mscommunity.commpools). True moves them into each
        member before the merge, so each member keeps its own; the member's enzymes are unchanged
        apart from the compartment, and the carrier's transporters and exchange go. What was moved
        is recorded per member in model.notes["confined_cell_bound"]. False leaves the members as
        they are and only warns when such a pool is found, so that no existing pipeline changes
        under it; the warning names the compounds and this keyword.

    Returns
    -------
    Cobra.Model for the desired Community

    Raises
    ------
    """
    if shared_bounds not in SHARED_BOUNDS_RULES:
        raise ValueError(f"shared_bounds must be one of {SHARED_BOUNDS_RULES}, not {shared_bounds!r}")
    # construct the new model
    models = [mdl.copy() for mdl in org_models] #if not standardize else GEMCompatibility.standardize(
        #org_models, exchanges=True, conflicts_file_name='exchanges_conflicts.json')
    # cell-bound species, while each member still has its own extracellular compartment: after the
    # merge they are one shared pool and the member they belonged to can no longer be told
    confined = {}
    if confine_cell_bound:
        for mdl in models:
            rep = commpools.confine_cell_bound(mdl, printing=printing)
            if rep["compounds"]:  confined[mdl.id] = rep
    else:
        commpools.warn_cell_bound(models)
    biomass_indices = []
    biomass_index = minimal_biomass_index = 2
    # Every object a member brings, by its final (renamed) id, in member order; the first is kept.
    # These must not be sets: cobra objects hash by identity, so a set's order -- and with it which
    # same-id duplicate survives -- changed from one merge to the next.
    rxn_versions, met_versions = {}, {}
    def _collect(versions, obj, member_id):
        versions.setdefault(obj.id, []).append((member_id, obj))
    member_biomasses = {}
    models = models if not abundances else [mdl for mdl in models if mdl.id in abundances]
    # print(models)
    model_tracking = {}
    if printing: print(len(models), "models are being processed")
    for model_index, org_model in enumerate(models):
        model_index += 1
        model_tracking[model_index] = {"ID": org_model.id, "biomassIDs": []}
        # model_util = MSModelUtil(org_model, copy=copy_models, climit=False, o2limit=False)
        model_reaction_ids = [rxn.id for rxn in org_model.reactions]
        # if MSmodel:
        # Rename metabolites
        if printing: print(len(org_model.metabolites), "metabolites of", org_model.id, "are being processed")
        for met in org_model.metabolites: #model_util.model.metabolites:
            # Renaming compartments
            output = MSModelUtil.parse_id(met)
            # if printing:  print(met, output)
            if output is None:
                if printing:  print(f"The {met.id} ({output}; {hasattr(met, 'compartment')}) is unpredictable.")
                met.id = correct_nonMSID(met, (met.id, "c"), model_index)
            elif len(output) == 2:  met.id = correct_nonMSID(met, output, model_index)
            elif len(output) == 3:
                name, compartment, out_index = output
                index = 0 if compartment == "e" else model_index
                if out_index == "":
                    met.id += str(index)
                    met.compartment += str(index)
                elif compartment == "e":  met.compartment = "e0"
                else:
                    met.compartment = compartment + str(index)
                    met.id = name + "_" + met.compartment
            _collect(met_versions, met, org_model.id)
            if "cpd11416_c" in met.id or "biomass" in met.name or "biomass" in met.id:
                met.name = f"{met.id}_{org_model.id}"
                member_biomasses.setdefault(org_model.id, []).append(met)
                if printing: print(org_model.id, "biomass metabolite captured", met.id)
        # Rename reactions
        if printing: print(len(org_model.reactions), "reactions of", org_model.id, "are being processed")
        for rxn in org_model.reactions: #model_util.model.reactions:
            if rxn.id[0:3] == "EX_":
                _collect(rxn_versions, rxn, org_model.id)
                continue
            ## biomass reactions
            if re.search('^(bio)(\d+)$', rxn.id) or "biomass" in rxn.id:
                print(rxn.id, "from", org_model.id, "becomes", end=" ")
                index = int(re.sub(r"(^biomass)", "", rxn.id)) if "biomass" in rxn.id else int(re.sub(r"(^bio)", "", rxn.id))
                if biomass_index == 2:
                    while f"bio{biomass_index}" in model_reaction_ids:  biomass_index += 1
                ### keeps original index if possible
                if index not in biomass_indices and index >= minimal_biomass_index: biomass_indices.append(index)
                ### assigns the biomass_index
                elif f"bio{biomass_index}" not in model_reaction_ids:  biomass_indices.append(biomass_index)
                ### 
                # elif f"bio{minimal_biomass_index}" not in model_reaction_ids:  biomass_indices.append(minimal_biomass_index)
                else:
                    # logger.error("The biomass reaction is not properly defined.")
                    index = minimal_biomass_index
                    while f"bio{index}" not in model_reaction_ids and index not in biomass_indices:
                        index += 1
                    biomass_indices.append(index)
                rxn.id = f"bio{biomass_indices[-1]}"
                model_reaction_ids.append(rxn.id)
                model_tracking[model_index]["biomassIDs"].append(rxn.id)
                biomass_index += 1
                print(rxn.id)
            ## non-biomass reactions
            else:
                initialID = str(rxn.id)
                output = MSModelUtil.parse_id(rxn)
                if output is None:
                    if printing:  print(f"The {rxn.id} ({output}; {hasattr(rxn, 'compartment')}) is unpredictable.")
                    try:
                        rxn.id = correct_nonMSID(rxn, (rxn.id, "c"), model_index)
                        output = MSModelUtil.parse_id(rxn)
                    except ValueError:  pass
                elif len(output) == 2:
                    rxn.id = correct_nonMSID(rxn, output, model_index)
                    if printing:  print(f"{output} from {rxn.id}")
                    output = MSModelUtil.parse_id(rxn)
                if len(output) == 3:
                    name, compartment, index = output
                    if compartment != "e":
                        rxn.name = f"{name}_{compartment}{model_index}"
                        rxn_id = re.search(r"(.+\_\w)(?=\d+)", rxn.id).group()
                        if index == "":  rxn.id += str(model_index)
                        else:  rxn.id = rxn_id + str(model_index)
                finalID = str(rxn.id)
                string_diff = ""
                for index, let in enumerate(finalID):
                    if index >= len(initialID) or index < len(initialID) and let != initialID[index]: string_diff += let
                # if "compartment" not in locals():  print(f"the {rxn.id} with a {output} output is not defined with a compartment.")
                if string_diff != f"_{compartment}{model_index}" or not FBAHelper.isnumber(string_diff) and printing:
                    logger.debug(f"The ID {initialID} is changed with {string_diff} to create the final ID {finalID}")
            _collect(rxn_versions, rxn, org_model.id)
        # else:
        #     # TODO develop a method for compartmentalizing models without editing all reaction IDs or assuming their syntax
        #     pass

    # Create community biomass
    comm_biomass = Metabolite("cpd11416_c0", None, "Community biomass", 0, "c0")
    metabolites = {comm_biomass: 1}
    ## constrain the community abundances
    # print(len(member_biomasses), "member biomasses will merge into the community biomass", member_biomasses)
    if abundances:
        oneDeep = list(abundances.values())[0]
        if isinstance(oneDeep, dict):
            # if isinstance(list(oneDeep.values())[0], dict):
            abundances = {met: -abundances[memberID]["abundance"] for memberID, met in member_biomasses.items()}
        elif isinstance(oneDeep, float): abundances = {met: -abundances[memberID]/len(mets)
                                                       for memberID, mets in member_biomasses.items() for met in mets}
    else:  abundances = {met: -1 / len(member_biomasses) for mets in member_biomasses.values() for met in mets}

    ##TODO - add the biomass reactions instead of the biomass metabolites for the commKinetics

    ## define community biomass components
    metabolites.update(abundances)
    comm_biorxn = Reaction(id="bio1", name="bio1", lower_bound=0, upper_bound=1000)
    comm_biorxn.add_metabolites(metabolites)

    # adds only unique reactions and metabolites to the community model
    newmodel = Model(model_id or "+".join([model.id for model in models]),
                     name or " + ".join([model.name for model in models]))
    # PERFORMANCE: populate the model under a cheap solver interface, then restore the
    # configured solver with ONE clean rebuild at the end. Incremental constraint
    # addition into optlang's Gurobi interface is superlinear (measured ~n^1.5 build and
    # ~n^2.3 for the FIRST solve on the resulting degraded problem: 61 h total for a
    # 1,519-member community), while GLPK population is ~linear and the final swap yields
    # a clean problem that solves ~15x faster. Verified equivalent at 32/64/128 members:
    # identical reaction ids/bounds, stoichiometry, and optimal objective.
    # `final_solver=None` restores the cobra-configured default (no API/behavior change);
    # pass e.g. final_solver="glpk" to skip the swap entirely.
    from cobra.util.solver import interface_to_str
    _restore = final_solver
    if _restore is None:
        import cobra as _cobra
        _restore = _cobra.Configuration().solver
    if build_solver:
        try:
            newmodel.solver = build_solver
        except Exception:
            logger.warning("build_solver %s unavailable; building on the default interface", build_solver)
    # DETERMINISM. Which object stands for a shared id is settled by member order
    # (_merge_shared_ids), and the reactions go in sorted by id, so the variable order
    # is fixed too: an unsorted order made an LP solver return different alternate
    # optima run to run and scrambled `other_biomass_cpds` in MSCommunity.__init__
    # (memGrowths["EC"] could read PP's biomass flux). The chosen metabolites go in
    # before the reactions -- add_reactions repoints a reaction to the model's object
    # of the same id, so otherwise whichever member's reaction sorted first would
    # decide -- in the order the sorted reactions first touch them, which is the row
    # order add_reactions has always produced; metabolites no reaction uses follow,
    # sorted by id.
    if member_probabilities and not any(_probability(rxn) is not None
                                        for versions in rxn_versions.values() for _, rxn in versions):
        logger.warning("%s: member_probabilities=True, but no member reaction carries notes['probability'];"
                       " nothing to reconcile (members built from ordinary genomes need the default False).",
                       model_id or "+".join([model.id for model in models]))
    merge_record = _merge_shared_ids(rxn_versions, met_versions, shared_bounds, member_probabilities)
    _warn_merge(merge_record, model_id or "+".join([model.id for model in models]))
    reactions = sorted((versions[0][1] for versions in rxn_versions.values()), key=lambda r: r.id)
    row_order = {}
    for rxn in reactions:
        for met in rxn.metabolites:
            row_order.setdefault(met.id, None)
    orphans = sorted(mid for mid in met_versions if mid not in row_order)
    newmodel.add_metabolites([met_versions[mid][0][1] for mid in list(row_order) + orphans
                              if mid in met_versions])
    newmodel.add_reactions(reactions)
    newmodel.add_reactions([comm_biorxn])
    newutl = MSModelUtil(newmodel, False, climit=climit, o2limit=o2limit)
    newutl.add_objective(comm_biorxn.flux_expression)
    newutl.model.add_boundary(comm_biomass, "sink") # Is a sink reaction for reversible cpd11416_c0 consumption necessary?
    ##TODO proportionally limit the fluxes to their abundances
    # add the metadata of community composition
    print("Community objective", newutl.model.objective.expression)
    if hasattr(newutl.model, "_context"):  newutl.model._contents.append(member_biomasses)
    elif hasattr(newutl.model, "notes"):
        newutl.model.notes.update({"member_biomass_cpds": member_biomasses, "modelIndex_names": model_tracking})
    newutl.model.notes["shared_id_merge"] = merge_record
    if confined:  newutl.model.notes["confined_cell_bound"] = confined
    # print([cons.name for cons in newutl.model.constraints])

    # Cross-feeding can only happen through a shared extracellular compartment.
    # An ID the ModelSEED parser cannot resolve is defaulted to the member's own
    # cytosol, so a member model in a foreign namespace merges "successfully"
    # into a community whose members have no extracellular pool in common and
    # therefore cannot exchange anything. That is silent today, so check for it.
    shared_ex_mets = [met for met in newutl.model.metabolites if met.compartment == "e0"]
    if not shared_ex_mets:
        logger.warning(
            "The assembled community %s has no metabolite in the shared extracellular "
            "compartment 'e0', so no cross-feeding is possible. This usually means the "
            "member models are not in the ModelSEED namespace and were not reconciled "
            "before assembly; compartments present are %s.",
            newutl.model.id, sorted({met.compartment for met in newutl.model.metabolites}))
        print(f"WARNING: {newutl.model.id} has no shared 'e0' compartment; members cannot cross-feed.")

    try:
        if interface_to_str(_restore) != interface_to_str(newutl.model.problem):
            newutl.model.solver = _restore
    except Exception:
        logger.warning("could not restore solver %s on %s", _restore, newutl.model.id)

    if check_energy_cycles:
        from mscommunity.commcycles import energy_from_nothing
        # on a copy: an LP solved on the model itself would leave its basis behind, and the caller's
        # first solve could then return a different one of several equal optima
        test = energy_from_nothing(newutl.model.copy(), electrons=False, biomass=None)
        if test["atp_from_nothing"] is None or test["atp_from_nothing"] > 1e-6:
            logger.warning(
                "The assembled community %s makes %s ATP with every uptake closed, in members %s: an "
                "energy-generating cycle runs across its members. commcycles.find_energy_cycle names "
                "it; commcycles.orient_community removes it.", newutl.model.id, test["atp_from_nothing"],
                sorted(test["atp_by_member"]))
            print(f"WARNING: {newutl.model.id} makes {test['atp_from_nothing']} ATP from nothing.")

    if MSmodel:   return newutl
    return newutl.model


def phenotypes(community_members, phenotype_flux_threshold=.1, solver:str="glpk"):
    # log information of each respective model
    models = OrderedDict()
    solutions = []
    media_conc = set()
    # calculate all phenotype profiles for all members
    comm_members = community_members.copy()
    # print(community_members)
    for org_model, content in community_members.items():  # community_members excludes the stationary phenotype
        print("\n", org_model.id)
        org_model.solver = solver
        all_phenotypes = "phenotypes" not in content
        model_util = MSModelUtil(org_model, True)
        if "org_coef" not in locals():
            org_coef = {model_util.model.reactions.get_by_id("EX_cpd00007_e0").reverse_variable: -1}
        model_util.standard_exchanges()
        models[org_model.id] = {"exchanges": model_util.exchange_list(), "solutions": {}, "name": content["name"]}
        phenotypes = {met.name: {"consumed": met.id.replace("EX_", "").replace("_e0", "")}
                      for met in model_util.carbon_exchange_mets_list(include_unknown=False)
                      } if all_phenotypes else content["phenotypes"]
        # print(phenotypes)
        models[org_model.id]["phenotypes"] = ["stationary"] + [
            content["phenotypes"].keys() for member, content in comm_members.items()]
        phenoRXNs = [pheno_cpd for pheno, pheno_cpds in content['phenotypes'].items()
                     for pheno_cpd in pheno_cpds["consumed"]]
        media = {cpd: 100 for cpd, flux in model_util.model.medium.items()}
        #TODO correct or remove the media, since it seems to be overwritten by the optimization of all carbon exchanges
        ### eliminate hydrogen absorption
        media.update({"EX_cpd11640_e0": 0})
        past_phenoRXNs = []
        for name, phenoCPDs in phenotypes.items():
            pheno_util = MSModelUtil(model_util.model, True)
            metID = phenoCPDs["consumed"][0]
            try:
                phenoRXN = pheno_util.model.reactions.get_by_id(f'EX_{metID}_e0')
                if past_phenoRXNs:
                    del media[past_phenoRXNs[-1]]
            except Exception as e:
                print(e, f'\nEX_{metID}_e0 is not in the model {org_model.id}')
                continue
            media.update({phenoRXN.id: 100})
            pheno_util.add_medium(media)
            print(phenoRXN.id)
            pheno_util.model.solver = solver
            ### define an oxygen absorption relative to the phenotype carbon source
            # O2_consumption: EX_cpd00007_e0 <= phenotype carbon source    # formerly <= 2 * sum(primary carbon fluxes)
            coef = org_coef.copy()
            coef.update({phenoRXN.reverse_variable: 1})
            pheno_util.create_constraint(Constraint(Zero, lb=0, ub=None, name="EX_cpd00007_e0_limitation"), coef=coef)

            ## minimize the influx of all carbonaceous exchanges, mostly non-phenotype compounds, at a fixed biomass growth
            min_growth = float(1)  # arbitrarily assigned minimal growth
            pheno_util.add_minimal_objective_cons(min_growth)
            phenoRXN.upper_bound = 0
            for ex in pheno_util.carbon_exchange_list():
                exMet = ex.id.replace("EX_", "").replace("_e0", "")
                if exMet in phenoRXNs and exMet != metID:   ex.lower_bound = 0
                    # print(f"The new bounds of {exMet} exchange are: {ex.bounds}")
            pheno_util.add_objective(Zero, "min", coef={
                ex.reverse_variable: 1000 if ex.id != phenoRXN.id else 1
                for ex in pheno_util.carbon_exchange_list()})
            # export_lp(pheno_util.model, f"minimize_cInFlux_{phenoRXN.id}")
            sol = pheno_util.model.optimize()
            if sol.status != "optimal":
                pheno_util.model.remove_cons_vars(["EX_cpd00007_e0_limitation"])
                coef.update({phenoRXN.reverse_variable: 5})
                pheno_util.create_constraint(
                    Constraint(Zero, lb=0, ub=None, name="EX_cpd00007_e0_limitation"), coef=coef)
                sol = pheno_util.model.optimize()
            bioFlux_check(pheno_util.model, sol)
            ### limit maximum consumption to the values from the previous minimization
            for ex in pheno_util.carbon_exchange_list():
                #### (limiting the reverse_variable is more restrictive than the net flux variable)
                if ex.id != phenoRXN.id:    ex.reverse_variable.ub = abs(min(0, sol.fluxes[ex.id]))

            ## maximize the phenotype yield with the previously defined growth and constraints
            pheno_util.add_objective(phenoRXN.reverse_variable, "min")
            # export_lp(pheno_util.model, f"maximize_phenoYield_{phenoRXN.id}")
            pheno_sol = pheno_util.model.optimize()
            bioFlux_check(pheno_util.model, pheno_sol)
            pheno_influx = pheno_sol.fluxes[phenoRXN.id]
            if pheno_influx >= 0:
                if not all_phenotypes:
                    print(f"The phenotype carbon source has a flux of {pheno_sol.fluxes[phenoRXN.id]}.")
                    pprint({rxn: flux for rxn, flux in pheno_sol.fluxes.items() if flux != 0})
                    # TODO gapfill the model in media the non-functioning carbon source
                    raise NoFluxError(f"The (+) net flux of {pheno_influx} for the {phenoRXN.id} phenotype"
                                      f" indicates that it is an implausible phenotype.")
                print(f"NoFluxError: The (+) net flux of {pheno_influx} for the {phenoRXN.id}"
                      " phenotype indicates that it is an implausible phenotype.")
                continue
            phenoRXN.lower_bound = phenoRXN.upper_bound = pheno_influx

            ## maximize excretion of all potential carbon byproducts whose #C's < phenotype source #C's
            phenotype_source_carbons = FBAHelper.rxn_mets_list(phenoRXN)[0].elements["C"]
            minimum_fluxes = {}
            for carbon_source in pheno_util.carbon_exchange_list(include_unknown=False):
                if 0 < FBAHelper.rxn_mets_list(carbon_source)[0].elements["C"] < phenotype_source_carbons:
                    pheno_util.add_objective(carbon_source.flux_expression, "max")
                    minObj = pheno_util.model.slim_optimize()
                    # print(carbon_source.reaction, "\t", carbon_source.flux_expression, "\t", minObj)
                    if minObj > phenotype_flux_threshold:
                        minimum_fluxes[carbon_source.id] = minObj
            # TODO limit the possible excreted compounds to only those that are defined in the media
            excreted_compounds = list([exID for exID in minimum_fluxes.keys() if exID != "EX_cpd00011_e0"])
            # minimum_fluxes_df = DataFrame(data=list(minimum_fluxes.values()), index=excreted_compounds, columns=["min_flux"])
            # max_excretion_cpd = minimum_fluxes_df["minimum"].idxmin()
            ### optimize the excretion of the discovered phenotype excreta
            if "excreted" in phenoCPDs:
                phenoCPDs["excreted"] = [f"EX_{cpd}_e0" for cpd in phenoCPDs["excreted"]]
                phenoCPDs["excreted"].extend(excreted_compounds)
            else:   phenoCPDs["excreted"] = excreted_compounds
            pheno_excreta = [pheno_util.model.reactions.get_by_id(excreta)
                             for excreta in phenoCPDs["excreted"]]
            pheno_util.add_objective(sum([ex.flux_expression for ex in pheno_excreta]), "max")
            # export_lp(pheno_util.model, "maximize_excreta")
            sol = pheno_util.model.optimize()
            bioFlux_check(pheno_util.model, sol)
            for ex in pheno_excreta:
                ex.lower_bound = ex.upper_bound = sol.fluxes[ex.id]

            ## minimize flux of the total simulation flux through pFBA
            # TODO discover why some phenotypes are infeasible with pFBA
            try:    pheno_sol = pfba(pheno_util.model)
                # pheno_util.add_objective(sum([rxn.flux_expression for rxn in pheno_util.e]), "min")
                # pheno_sol = pheno_util.model.optimize()
            except Exception as e:
                print(f"The {phenoRXN.id} phenotype of the {pheno_util.model} model is "
                      f"unable to be simulated with pFBA and yields a < {e} > error.")
            sol_dict = FBAHelper.solution_to_variables_dict(pheno_sol, pheno_util.model)
            simulated_growth = sum([flux for var, flux in sol_dict.items() if re.search(r"(^bio\d+$)", var.name)])
            if not isclose(simulated_growth, min_growth):
                # `display` is an IPython builtin; calling it here raised NameError
                # outside a notebook and masked the ObjectiveError below, which is
                # the diagnostic the caller actually needs. Carry the exchange
                # fluxes in the message instead.
                nonzero_exchanges = {rxn: flux for rxn, flux in pheno_sol.fluxes.items()
                                     if "EX_" in rxn and flux != 0}
                logger.warning("Nonzero exchanges for the failed %s phenotype: %s",
                               phenoRXN.id, nonzero_exchanges)
                raise ObjectiveError(f"The assigned minimal_growth of {min_growth} was not optimized"
                                     f" during the simulation, where the observed growth was {simulated_growth}."
                                     f" Nonzero exchange fluxes: {nonzero_exchanges}")

            ## store solution fluxes and update the community_members phenotypes
            met_name = strip_comp(name).replace(" ", "-")
            col = content["name"] + '_' + met_name
            models[pheno_util.model.id]["solutions"][col] = pheno_sol
            solutions.append(models[pheno_util.model.id]["solutions"][col].objective_value)
            met_name = met_name.replace("_", "-").replace("~", "-")
            if all_phenotypes:
                if "phenotypes" not in comm_members[org_model]:
                    comm_members[org_model]["phenotypes"] = {met_name: {"consumed": [strip_comp(metID)]}}
                if met_name not in comm_members[org_model]["phenotypes"]:
                    comm_members[org_model]["phenotypes"].update({met_name: {"consumed": [strip_comp(metID)]}})
                else:   comm_members[org_model]["phenotypes"][met_name]["consumed"] = [strip_comp(metID)]
                met_pheno = content["phenotypes"][met_name]
                if "excreted" in met_pheno and strip_comp(metID) in met_pheno["excreted"]:
                    comm_members[org_model]["phenotypes"][met_name].update({"excreted": met_pheno})
            past_phenoRXNs.append(phenoRXN.id)

    # construct the parsed table of all exchange fluxes for each phenotype
    cols = {}
    ## biomass row
    cols["rxn"] = ["bio"]
    for content in models.values():
        for col in content["solutions"]:
            cols[col] = [0]
            if col not in content["solutions"]: continue
            bio_rxns = [x for x in content["solutions"][col].fluxes.index if "bio" in x]
            flux = mean([content["solutions"][col].fluxes[rxn] for rxn in bio_rxns
                         if content["solutions"][col].fluxes[rxn] != 0])
            cols[col] = [flux]
    ## exchange reactions rows
    looped_cols = cols.copy()
    looped_cols.pop("rxn")
    for content in models.values():
        for ex_rxn in content["exchanges"]:
            cols["rxn"].append(ex_rxn.id)
            for col in looped_cols:
                ### reactions that are not present in the columns are ignored
                flux = 0 if (col not in content["solutions"] or
                             ex_rxn.id not in list(content["solutions"][col].fluxes.index)
                             ) else content["solutions"][col].fluxes[ex_rxn.id]
                cols[col].append(flux)
    ## construct the DataFrame
    fluxes_df = DataFrame(data=cols)
    fluxes_df.index = fluxes_df['rxn']
    fluxes_df.drop('rxn', axis=1, inplace=True)
    fluxes_df = fluxes_df.groupby(fluxes_df.index).sum()
    fluxes_df = fluxes_df.loc[(fluxes_df != 0).any(axis=1)]
    fluxes_df.astype(str)
    # fluxes_df.to_csv("fluxes.csv")
    return fluxes_df, comm_members
