# -*- coding: utf-8 -*-
"""Internal flux loops (commcycles.remove_flux_loops, MSCommunity.run_fba) and the energy-cycle
test of build_from_species_models.

Two members on glucose. Each can also turn X into Y and back by two reactions (a loop inside the
member), and both can move X and Y in and out of the shared compartment (a loop across members).
Neither loop converts anything, so an FBA optimum may hold any amount of it."""
from __future__ import annotations

import logging

import pytest
from cobra import Metabolite, Model, Reaction

from mscommunity.commcycles import energy_from_nothing, remove_flux_loops
from mscommunity.commhelper import build_from_species_models
from mscommunity.mscommsim import MSCommunity
from test_g_energy_cycles import _members as energy_cycle_members

GLC, X, Y = "cpd00027", "cpd90001", "cpd90002"
MEMBER_LOOP = {"rxn30001_c1": 50.0, "rxn30002_c1": 50.0}             # X -> Y, Y -> X in member 1
CROSS_LOOP = {"rxn30001_c1": 20.0, "rxn1000Y_c1": -20.0, "rxn1000Y_c2": 20.0,
              "rxn30002_c2": 20.0, "rxn1000X_c2": -20.0, "rxn1000X_c1": 20.0}


def _member(mid):
    m = Model(mid)
    met = {(c, k): Metabolite(f"{c}_{k}0", name=c, compartment=f"{k}0")
           for c in (GLC, X, Y) for k in "ce"}
    met["bio"] = Metabolite("cpd11416_c0", name="biomass", compartment="c0")
    # MSCommunity gives every member an ATP hydrolysis reaction, which needs these
    m.add_metabolites([Metabolite(f"{c}_c0", name=c, compartment="c0")
                       for c in ("cpd00001", "cpd00002", "cpd00008", "cpd00009", "cpd00067")])

    def rxn(rid, stoich, lb=0, ub=1000):
        r = Reaction(rid, lower_bound=lb, upper_bound=ub)
        r.add_metabolites(stoich)
        return r

    m.add_reactions(
        [rxn(f"EX_{c}_e0", {met[c, "e"]: -1}, -10 if c == GLC else 0) for c in (GLC, X, Y)]
        + [rxn(f"rxn1000{n}_c0", {met[c, "e"]: -1, met[c, "c"]: 1}, -1000)
           for n, c in (("G", GLC), ("X", X), ("Y", Y))]
        + [rxn("rxn30001_c0", {met[X, "c"]: -1, met[Y, "c"]: 1}),
           rxn("rxn30002_c0", {met[Y, "c"]: -1, met[X, "c"]: 1}),
           rxn("bio1", {met[GLC, "c"]: -10, met["bio"]: 1}),
           rxn("SK_cpd11416_c0", {met["bio"]: -1})])
    m.objective = "bio1"
    return m


@pytest.fixture
def community():
    model = build_from_species_models([_member("one"), _member("two")],
                                      abundances={"one": 0.5, "two": 0.5})
    return MSCommunity(model=model, ids=["one", "two"], kinetic_coeff=1e6)


def _add(solution, *loops):
    out = solution.fluxes.copy()
    for loop in loops:
        for rid, v in loop.items():
            out[rid] += v
    solution.fluxes = out
    return solution


def _optimum(comm):
    """An optimum without loops: pFBA."""
    return comm.util.run_fba(None, True)


def _imbalance(model, fluxes):
    return max(abs(sum(r.metabolites[m] * fluxes[r.id] for r in m.reactions)) for m in model.metabolites)


@pytest.mark.parametrize("loops", [(MEMBER_LOOP,), (CROSS_LOOP,), (MEMBER_LOOP, CROSS_LOOP)])
def test_a_loop_is_removed_and_nothing_else_changes(community, loops):
    model = community.util.model
    clean = _optimum(community)
    looped = _add(_optimum(community), *loops)
    assert _imbalance(model, looped.fluxes) < 1e-6      # it is a steady state, so FBA may return it
    out = remove_flux_loops(model, looped)
    assert set(out.loops_removed) == set().union(*loops)
    assert (out.fluxes - clean.fluxes).abs().max() < 1e-6
    untouched = [rid for rid in looped.fluxes.index if rid not in out.loops_removed]
    assert (out.fluxes[untouched] == looped.fluxes[untouched]).all()
    assert _imbalance(model, out.fluxes) < 1e-6


def test_a_solution_without_loops_comes_back_unchanged(community):
    clean = _optimum(community)
    out = remove_flux_loops(community.util.model, clean)
    assert out.loops_removed == {}
    assert (out.fluxes == clean.fluxes).all()


def test_the_model_is_left_as_it_was(community):
    model = community.util.model
    state = lambda: ({r.id: r.bounds for r in model.reactions}, str(model.objective), model.slim_optimize())
    before = state()
    remove_flux_loops(model, _add(_optimum(community), MEMBER_LOOP))
    assert state() == before


def test_run_fba_removes_loops_by_default(community, monkeypatch):
    raw = _add(_optimum(community), MEMBER_LOOP, CROSS_LOOP)
    monkeypatch.setattr(community.util, "run_fba", lambda *a, **k: raw)
    assert community.run_fba(loopless=False).fluxes["rxn30001_c1"] == pytest.approx(70.0)
    growths = dict(community.memGrowths)
    sol = community.run_fba()
    assert sol.fluxes["rxn30001_c1"] == pytest.approx(0.0, abs=1e-6)
    assert community.memGrowths == growths              # bit for bit
    assert community.solution is sol
    assert community.exchange_fluxes == {r: raw.fluxes[r] for r in community.exchange_fluxes}


def test_an_energy_cycle_that_growth_uses_is_not_removed():
    """Loop removal is not a cure for energy-generating cycles; the build's test reports them."""
    comm = MSCommunity(model=build_from_species_models(
        energy_cycle_members(), abundances={"reducer": 0.5, "oxidizer": 0.5}),
        ids=["reducer", "oxidizer"], kinetic_coeff=1e6)
    raw, clean = comm.run_fba(loopless=False), comm.run_fba()
    assert clean.objective_value == pytest.approx(raw.objective_value)
    assert abs(clean.fluxes["rxn90001_c1"]) > 1 and abs(clean.fluxes["rxn90002_c2"]) > 1
    assert energy_from_nothing(comm.util.model, electrons=False)["atp_from_nothing"] > 1


def test_when_no_optimum_is_found_the_input_comes_back_with_a_warning(community, caplog):
    model = community.util.model
    wrong = _optimum(community)
    wrong.fluxes = wrong.fluxes.copy()
    wrong.fluxes[f"EX_{GLC}_e0"] = -3.0                 # not a steady state
    with caplog.at_level(logging.WARNING, logger="mscommunity.commcycles"):
        out = remove_flux_loops(model, wrong)
    assert out.loops_removed is None
    assert (out.fluxes == wrong.fluxes).all()
    assert "could not be removed" in caplog.text


# ------------------------------------------------------------------ the build's energy test
def _build(caplog, members, **kwargs):
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mscommunity.commhelper"):
        model = build_from_species_models(members, **kwargs)
    return model, [r for r in caplog.records if "ATP with every uptake closed" in r.getMessage()]


def test_the_build_tests_for_energy_cycles_by_default(caplog):
    assert _build(caplog, energy_cycle_members())[1]
    assert not _build(caplog, energy_cycle_members(), check_energy_cycles=False)[1]
    clean, warned = _build(caplog, energy_cycle_members()[:1])
    assert not warned
