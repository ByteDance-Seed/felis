# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""RMC backend selection and explicit, uncorrected CuPO/OMM shadow contracts."""
import sys
from types import SimpleNamespace

import pytest

from felis.configs import GlobalKeys
from felis.utils.omm import omm_system as omm


UNSUPPORTED = [
    (False, "openmm", "omm"),
    (False, "openmm", "cupo"),
    (False, "cupo_native", "omm"),
    (True, "openmm", "cupo"),
    (True, "cupo_native", "omm"),
]


def config(ordinary="openmm", perturb="omm", enabled=True, shadow=False):
    gk = GlobalKeys()
    gk.openmm.nonbonded_backend = ordinary
    gk.openmm.perturb_nonbonded_backend = perturb
    gk.relocation_mc.enable = enabled
    gk.relocation_mc.use_omm_shadow_context = shadow
    return gk


@pytest.mark.parametrize("perturb_path,ordinary,perturb", UNSUPPORTED)
@pytest.mark.parametrize("dynamics", ["openmm", "nvidia"])
def test_invalid_backend_fails_before_inputs(monkeypatch, perturb_path, ordinary, perturb, dynamics):
    gk = config(ordinary, perturb)
    gk.openmm.dynamics_backend = dynamics
    monkeypatch.setattr(omm, "_get_system_topology", lambda g: pytest.fail("input loaded before RMC check"))
    with pytest.raises(ValueError, match="RelocationMC requires.*OMM") as error:
        omm.get_system_topology(gk, enable_perturb_nonbonded=perturb_path, vanilla_md=not perturb_path)
    message = str(error.value)
    assert "Effective backend:" in message
    assert "relocation_mc.enable=false" in message
    assert "Perturb/HREMD" in message
    assert "perturb_nonbonded_backend='omm' alone does not enable it" in message


@pytest.mark.parametrize("ordinary,perturb", [("openmm", "omm"), ("cupo_native", "omm")])
def test_vanilla_simulation_entry_rejects_rmc(monkeypatch, ordinary, perturb):
    monkeypatch.setattr(omm, "_get_system_topology", lambda g: pytest.fail("input loaded"))
    with pytest.raises(ValueError, match="RelocationMC requires.*OMM"):
        omm.get_simulation(config(ordinary, perturb))


@pytest.mark.parametrize("perturb_path,ordinary,perturb", UNSUPPORTED)
def test_disabled_rmc_does_not_restrict_backends(perturb_path, ordinary, perturb):
    omm.validate_relocation_mc_backend(config(ordinary, perturb, False),
                                       enable_perturb_nonbonded=perturb_path)


@pytest.mark.parametrize("dynamics", ["openmm", "nvidia"])
def test_omm_perturb_reaches_builder(monkeypatch, dynamics):
    gk = config()
    gk.openmm.dynamics_backend = dynamics

    def builder(_gk):
        raise RuntimeError("INPUT_REACHED")

    monkeypatch.setattr(omm, "_get_system_topology", builder)
    with pytest.raises(RuntimeError, match="INPUT_REACHED"):
        omm.get_system_topology(gk, enable_perturb_nonbonded=True)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("ordinary,perturb", [("openmm", "cupo"), ("cupo_native", "omm")])
def test_hremd_validates_every_state_before_shared_system(monkeypatch, index, ordinary, perturb):
    from felis.protocols.dyn import replica
    gks = [config(), config()]
    gks[index] = config(ordinary, perturb)
    monkeypatch.setattr(replica, "get_system_topology", lambda *a, **k: pytest.fail("system built"))
    with pytest.raises(ValueError, match="RelocationMC requires.*OMM"):
        replica.get_list_of_replicas(gks)


@pytest.mark.parametrize("helper", [omm._add_perturb_nonbonded_force, omm._add_relocation_mc_force])
def test_direct_build_helpers_cannot_bypass_config_guard(helper):
    with pytest.raises(ValueError, match="RelocationMC requires.*OMM"):
        helper(None, config(perturb="cupo"))


def test_unified_omm_force_is_allowed():
    plugin = SimpleNamespace(PerturbNonbondedForce=SimpleNamespace(OMM=0, CuPO=1))
    omm._validate_relocation_mc_force_backend(SimpleNamespace(getBackend=lambda: 0), plugin)


def test_actual_cupo_force_is_rejected_before_importing_rmc(monkeypatch):
    gk = config()  # Configuration says OMM, but installed force is CuPO.
    gk.ab.ligatoms = [0]
    monkeypatch.setattr(gk.filename, "getListOfOHH", lambda: [[1, 2, 3]])
    force = SimpleNamespace(getBackend=lambda: 1)
    force_type = SimpleNamespace(OMM=0, CuPO=1, isinstance=lambda f: f is force, cast=lambda f: f)
    plugin = SimpleNamespace(PerturbNonbondedForce=force_type)
    monkeypatch.setitem(sys.modules, "PerturbNonbondedPlugin", plugin)
    monkeypatch.setitem(sys.modules, "RelocationMCPlugin", None)
    with pytest.raises(ValueError, match="RelocationMC requires.*OMM"):
        omm._add_relocation_mc_force(SimpleNamespace(getForces=lambda: [force]), gk)


@pytest.mark.parametrize("backend,shadow", [("omm", False), ("cupo", True)])
def test_supported_configs_reach_builder(monkeypatch, backend, shadow):
    gk = config(perturb=backend, shadow=shadow)
    gk.check()

    def builder(_gk):
        raise RuntimeError("INPUT_REACHED")

    monkeypatch.setattr(omm, "_get_system_topology", builder)
    with pytest.raises(RuntimeError, match="INPUT_REACHED"):
        omm.get_system_topology(gk, enable_perturb_nonbonded=True)


@pytest.mark.parametrize("perturb_path,ordinary,perturb", [
    (False, "openmm", "cupo"), (False, "openmm", "omm"),
    (False, "cupo_native", "omm"), (True, "cupo_native", "cupo"),
    (True, "openmm", "omm"),
])
def test_shadow_does_not_enable_vanilla_native_or_omm(monkeypatch, perturb_path, ordinary, perturb):
    monkeypatch.setattr(omm, "_get_system_topology", lambda g: pytest.fail("input loaded"))
    with pytest.raises(ValueError, match="RelocationMC requires"):
        omm.get_system_topology(config(ordinary, perturb, shadow=True),
                                enable_perturb_nonbonded=perturb_path)


@pytest.mark.parametrize("invalid", ["true", 1, None])
def test_direct_builder_rejects_non_boolean_shadow(invalid):
    with pytest.raises(ValueError, match="use_omm_shadow_context must be a boolean"):
        omm._add_relocation_mc_force(None, config(perturb="cupo", shadow=invalid))


def test_actual_force_uses_canonical_omm_enum():
    plugin = SimpleNamespace(PerturbNonbondedForce=SimpleNamespace(OMM=0, CuPO=1))
    force = SimpleNamespace(getBackend=lambda: 0)
    omm._validate_relocation_mc_force_backend(force, plugin)
    with pytest.raises(ValueError, match="actual PerturbNonbondedForce"):
        omm._validate_relocation_mc_force_backend(force, plugin, use_omm_shadow_context=True)


def test_actual_cupo_requires_shadow():
    force = SimpleNamespace(getBackend=lambda: 1)
    plugin = SimpleNamespace(PerturbNonbondedForce=SimpleNamespace(OMM=0, CuPO=1))
    omm._validate_relocation_mc_force_backend(force, plugin, use_omm_shadow_context=True)
    with pytest.raises(ValueError, match="actual PerturbNonbondedForce"):
        omm._validate_relocation_mc_force_backend(force, plugin)


def test_shadow_does_not_admit_unknown_actual_backend():
    plugin = SimpleNamespace(PerturbNonbondedForce=SimpleNamespace(OMM=0, CuPO=1))
    with pytest.raises(ValueError, match="unknown actual Perturb backend"):
        omm._validate_relocation_mc_force_backend(SimpleNamespace(getBackend=lambda: 17), plugin,
                                                 use_omm_shadow_context=True)


@pytest.fixture
def rmc_builder(monkeypatch):
    """Exercise the real Felis builder without creating a GPU Context."""
    import numpy as np

    class FakeRMC:
        MTM = 2

        def __init__(self, *args):
            self.arguments = args
            self.calls = {}

        def __getattr__(self, name):
            if name.startswith(("set", "add")):
                return lambda *args: self.calls.update({name: args})
            raise AttributeError(name)

    force = SimpleNamespace(getBackend=lambda: 1,
                            getParticleParameters=lambda atom: (-.8 if atom == 1 else .4, .3, .1))
    force_type = SimpleNamespace(OMM=0, CuPO=1, isinstance=lambda f: f is force, cast=lambda f: f)
    monkeypatch.setitem(sys.modules, "PerturbNonbondedPlugin",
                        SimpleNamespace(PerturbNonbondedForce=force_type))
    monkeypatch.setitem(sys.modules, "RelocationMCPlugin",
                        SimpleNamespace(RelocationMC=FakeRMC, LabileMolSiteParameters=lambda *args: args))
    gk = config(perturb="cupo", shadow=True)
    gk.ab.ligatoms = [0]
    gk.relocation_mc.sphere_radius_nm = .5
    monkeypatch.setattr(gk.filename, "getListOfOHH", lambda: [[1, 2, 3]])
    monkeypatch.setattr(omm, "_get_relocationmc_alchemical_water_atoms", lambda *a: set())
    monkeypatch.setattr(omm, "_get_relocationmc_ligand_heavy_atoms", lambda *a, **k: [0])
    monkeypatch.setattr(omm, "get_initial_pos_pbc", lambda g: (
        np.zeros((4, 3)) * omm.unit.nanometer, np.eye(3) * 3 * omm.unit.nanometer))
    added = []
    system = SimpleNamespace(getForces=lambda: [force], addForce=added.append)
    return gk, system, FakeRMC, force, added


@pytest.mark.parametrize("missing", ["both", "setter", "getter"])
def test_shadow_requires_plugin_api_before_coordinates(monkeypatch, rmc_builder, missing):
    gk, system, rmc_type, _, added = rmc_builder
    if missing == "getter":
        rmc_type.setUseOMMShadowContext = lambda self, enabled: None
    if missing == "setter":
        rmc_type.getUseOMMShadowContext = lambda self: False
    monkeypatch.setattr(omm, "get_initial_pos_pbc", lambda g: pytest.fail("coordinates loaded"))
    with pytest.raises(RuntimeError, match="setUseOMMShadowContext/getUseOMMShadowContext"):
        omm._add_relocation_mc_force(system, gk)
    assert not added


@pytest.mark.parametrize("shadow", [False, True])
def test_builder_sets_actual_force_flag_and_warns(rmc_builder, caplog, shadow):
    gk, system, rmc_type, force, added = rmc_builder
    rmc_type.setUseOMMShadowContext = lambda self, enabled: setattr(self, "shadow", enabled)
    rmc_type.getUseOMMShadowContext = lambda self: self.shadow
    gk.relocation_mc.use_omm_shadow_context = shadow
    gk.openmm.perturb_nonbonded_backend = "cupo" if shadow else "omm"
    force.getBackend = lambda: 1 if shadow else 0
    omm._add_relocation_mc_force(system, gk)
    assert len(added) == 1
    assert added[0].getUseOMMShadowContext() is shadow
    assert added[0].calls["setProtocolVersion"] == (rmc_type.MTM,)
    assert added[0].calls["setUseLegacyAsymmetricEnergies"] == (False,)
    assert ("no extra CuPO acceptance check occurs" in caplog.text) is shadow
    assert ("Equilibrium consistency with CuPO is not guaranteed" in caplog.text) is shadow


def test_builder_keeps_old_omm_plugin_without_shadow_api(rmc_builder):
    gk, system, _, force, added = rmc_builder
    gk.openmm.perturb_nonbonded_backend = "omm"
    gk.relocation_mc.use_omm_shadow_context = False
    force.getBackend = lambda: 0
    omm._add_relocation_mc_force(system, gk)
    assert len(added) == 1
    assert "setUseOMMShadowContext" not in added[0].calls


def test_builder_shadow_rejects_actual_omm_despite_cupo_config(rmc_builder):
    gk, system, _, force, added = rmc_builder
    force.getBackend = lambda: 0
    with pytest.raises(ValueError, match="OMM on the actual"):
        omm._add_relocation_mc_force(system, gk)
    assert not added


def test_shadow_does_not_replace_missing_perturb_force(rmc_builder):
    gk, system, _, _, added = rmc_builder
    system.getForces = lambda: []
    with pytest.raises(RuntimeError, match="none was found"):
        omm._add_relocation_mc_force(system, gk)
    assert not added
