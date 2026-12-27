# -*- coding: utf-8 -*-
"""Cell-bound compounds in the shared compartment (mscommunity.commpools).

Two members, each sound on its own. A reduces a quinone to its quinol; B's only route to its product
oxidises that quinol back. Alone, neither can do anything with the carrier: a quinone is held in the
cell's membrane and no transporter moves it between cells. Merged into a community they share one
extracellular compartment, so A's quinol becomes B's substrate and electrons flow from one organism
to another through a molecule that cannot leave either. Confining the carriers to each member before
the merge closes the route and leaves everything else alone.
"""
from __future__ import annotations

import pytest
from cobra import Metabolite, Model, Reaction

from mscommunity.commhelper import build_from_species_models
from mscommunity.commpools import (MEMBRANE_REDOX_CARRIERS, cell_bound_species, confine_cell_bound)

MMK, MMKH2 = "cpd17027", "cpd17026"          # methylmenaquinone-7 and its quinol
GLC, PROD, H = "cpd00027", "cpd00029", "cpd00067"
BIO = "cpd11416"


def _member(mid, role):
    """role 'reducer': glucose + quinone -> quinol. role 'oxidiser': quinol -> quinone + product.

    Neither member can run its carrier reaction on its own: the reducer has no way back from quinol
    to quinone, and the oxidiser has no quinol. Together, through one shared pool, they cycle the
    carrier and the oxidiser exports product. The readout is that product, so the test needs no
    biomass drain, ATP or medium beyond glucose.
    """
    m = Model(mid)
    mets = {}
    for cid in (GLC, PROD, BIO, MMK, MMKH2):
        mets[f"{cid}_c0"] = Metabolite(f"{cid}_c0", name=cid, compartment="c0", formula="C1")
    for cid in (GLC, PROD, MMK, MMKH2):
        mets[f"{cid}_e0"] = Metabolite(f"{cid}_e0", name=cid, compartment="e0", formula="C1")
    m.add_metabolites(list(mets.values()))
    c = lambda cid: mets[f"{cid}_c0"]  # noqa: E731
    e = lambda cid: mets[f"{cid}_e0"]  # noqa: E731
    rxns = []
    for cid, lb in ((GLC, -10 if role == "reducer" else 0), (PROD, 0), (MMK, 0), (MMKH2, 0)):
        ex = Reaction(f"EX_{cid}_e0", lower_bound=lb, upper_bound=1000)
        ex.add_metabolites({e(cid): -1})
        rxns.append(ex)
    for cid in (GLC, PROD):                      # ordinary transporters, left alone by the fix
        tr = Reaction(f"rxn9{cid[-3:]}_c0", lower_bound=-1000, upper_bound=1000)
        tr.add_metabolites({e(cid): -1, c(cid): 1})
        rxns.append(tr)
    if role == "reducer":
        r = Reaction("rxn90001_c0", lower_bound=0, upper_bound=1000)   # the carrier sits in e0, as templates write it
        r.add_metabolites({c(GLC): -1, e(MMK): -1, e(MMKH2): 1})
        bio = Reaction("bio1", lower_bound=0, upper_bound=1000)
        bio.add_metabolites({c(GLC): -1, c(BIO): 1})
    else:
        r = Reaction("rxn90002_c0", lower_bound=0, upper_bound=1000)
        r.add_metabolites({e(MMKH2): -1, e(MMK): 1, c(PROD): 1})
        bio = Reaction("bio1", lower_bound=0, upper_bound=1000)
        bio.add_metabolites({c(PROD): -1, c(BIO): 1})
    rxns += [r, bio]
    m.add_reactions(rxns)
    m.objective = "bio1"
    return m


def _community(**kw):
    return build_from_species_models([_member("A", "reducer"), _member("B", "oxidiser")],
                                     model_id="cb", abundances={"A": 0.5, "B": 0.5},
                                     check_energy_cycles=False, **kw)


def test_the_carrier_is_detected_as_cell_bound():
    hit = cell_bound_species(_member("A", "reducer"))
    assert set(hit) == {MMK, MMKH2}
    assert hit[MMKH2]["exchanges"] == [f"EX_{MMKH2}_e0"]
    assert hit[MMKH2]["transporters"] == []          # nothing carries it across the membrane here
    assert "rxn90001_c0" in hit[MMKH2]["reactions"]


def test_members_trade_the_carrier_until_it_is_confined():
    """B makes product only from A's quinol, through the shared pool; confining the carriers stops it.

    B's product is the readout: it can only come from the oxidiser's carrier reaction, which can only
    run on quinol the reducer made. Neither member can do it alone.
    """
    shared = _community()
    shared.objective = shared.reactions.get_by_id(f"EX_{PROD}_e0")
    traded = shared.slim_optimize()
    assert traded > 1e-6, "the shared pool should let B oxidise A's quinol"

    confined = _community(confine_cell_bound=True)
    confined.objective = confined.reactions.get_by_id(f"EX_{PROD}_e0")
    assert confined.slim_optimize() < 1e-6, "with its own carrier pool B has no quinol source"
    # the shared compartment keeps everything that genuinely is shared
    assert {r.id for r in confined.reactions if r.id.startswith("EX_")} == {
        f"EX_{GLC}_e0", f"EX_{PROD}_e0"}
    # both members keep their own carrier species and their enzymes
    assert {"rxn90001_c1", "rxn90002_c2"} <= {r.id for r in confined.reactions}
    assert {f"{MMKH2}_c1", f"{MMKH2}_c2"} <= {m.id for m in confined.metabolites}


def test_what_was_confined_is_recorded_on_the_community():
    note = _community(confine_cell_bound=True).notes.get("confined_cell_bound")
    assert set(note) == {"A", "B"}
    assert set(note["A"]["compounds"]) == {MMK, MMKH2}
    assert sorted(note["A"]["exchanges_removed"]) == sorted([f"EX_{MMK}_e0", f"EX_{MMKH2}_e0"])
    assert _community().notes.get("confined_cell_bound") is None


def test_a_carrier_cotransporter_is_removed_whole_not_left_as_a_proton_pump():
    """Rewriting a symport would cancel the carrier and leave H+ crossing the membrane for free."""
    m = _member("A", "reducer")
    h_e = Metabolite(f"{H}_e0", name=H, compartment="e0", formula="H")
    h_c = Metabolite(f"{H}_c0", name=H, compartment="c0", formula="H")
    m.add_metabolites([h_e, h_c])
    sym = Reaction("rxn05678_c0", lower_bound=-1000, upper_bound=1000)   # quinol:H+ symport
    sym.add_metabolites({m.metabolites.get_by_id(f"{MMKH2}_e0"): -1, h_e: -1,
                         m.metabolites.get_by_id(f"{MMKH2}_c0"): 1, h_c: 1})
    m.add_reactions([sym])
    rep = confine_cell_bound(m)
    assert "rxn05678_c0" not in {r.id for r in m.reactions}
    assert [d["id"] for d in rep["removed"]] == ["rxn05678_c0"]
    assert "across the membrane" in rep["removed"][0]["why"]


def test_an_open_uptake_of_a_carrier_is_reported():
    m = _member("A", "reducer")
    m.reactions.get_by_id(f"EX_{MMKH2}_e0").lower_bound = -5.0
    rep = confine_cell_bound(m)
    assert rep["uptake_removed"] == [{"id": f"EX_{MMKH2}_e0", "lower_bound": -5.0}]


def test_everything_else_is_left_alone():
    before = _member("A", "reducer")
    after = _member("A", "reducer")
    after.reactions.get_by_id("rxn90001_c0").notes["probability"] = "0.75"
    after.reactions.get_by_id("rxn90001_c0").gene_reaction_rule = "geneA"
    confine_cell_bound(after)
    keep = after.reactions.get_by_id("rxn90001_c0")
    assert keep.bounds == before.reactions.get_by_id("rxn90001_c0").bounds
    assert keep.notes["probability"] == "0.75" and keep.gene_reaction_rule == "geneA"
    assert keep.metabolites[after.metabolites.get_by_id(f"{GLC}_c0")] == -1      # untouched species
    assert keep.metabolites[after.metabolites.get_by_id(f"{MMKH2}_c0")] == 1     # moved, same coefficient
    # the ordinary transporters and their exchanges survive
    assert {f"rxn9{GLC[-3:]}_c0", f"EX_{GLC}_e0", f"EX_{PROD}_e0"} <= {r.id for r in after.reactions}


def test_a_second_pass_changes_nothing():
    m = _member("A", "reducer")
    confine_cell_bound(m)
    before = {r.id: r.reaction for r in m.reactions}
    again = confine_cell_bound(m)
    assert again["compounds"] == [] and again["rewritten"] == [] and again["removed"] == []
    assert {r.id: r.reaction for r in m.reactions} == before


def test_the_warning_fires_when_the_fix_is_off(caplog):
    """Off by default, but never silent."""
    with caplog.at_level("WARNING", logger="mscommunity.commpools"):
        _community()
    assert any("cell-bound" in r.getMessage() for r in caplog.records)
    assert any("confine_cell_bound=True" in r.getMessage() for r in caplog.records)


def test_compartments_are_read_not_assumed():
    """A model in the [e]/[c] namespace is handled by its metabolites' compartments."""
    m = Model("alt")
    out = Metabolite("cpd17026[e]", compartment="e", formula="C1")
    ins = Metabolite("cpd00002[c]", compartment="c", formula="C1")
    m.add_metabolites([out, ins])
    r = Reaction("r1", lower_bound=0, upper_bound=1000)
    r.add_metabolites({out: -1, ins: 1})
    ex = Reaction("EX_cpd17026[e]", lower_bound=-1, upper_bound=1000)
    ex.add_metabolites({out: -1})
    m.add_reactions([r, ex])
    rep = confine_cell_bound(m)
    assert rep["extracellular"] == "e" and rep["cytosol"] == "c"
    assert rep["compounds"] == ["cpd17026"] and rep["exchanges_removed"] == ["EX_cpd17026[e]"]
    assert m.reactions.get_by_id("r1").metabolites[m.metabolites.get_by_id("cpd17026_c")] == -1


def test_a_custom_compound_list_is_honoured():
    m = _member("A", "reducer")
    assert confine_cell_bound(m, compounds={GLC: "glucose"})["compounds"] == [GLC]
    assert cell_bound_species(m)                      # the carriers are still there


def test_the_default_list_is_the_membrane_redox_carriers():
    assert MMK in MEMBRANE_REDOX_CARRIERS and "cpd00109" in MEMBRANE_REDOX_CARRIERS
    assert len(MEMBRANE_REDOX_CARRIERS) == 14
