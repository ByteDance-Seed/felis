# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""CPU-only contracts for the opt-in CuPO Perturb backend."""
import pytest

from felis.configs import GlobalKeys
from felis.utils.omm.omm_system import get_system_topology


def test_repeated_check_rebuilds_exactly_one_complete_lambda_ladder():
    gk = GlobalKeys()
    gk.ab.lam_list = [[1, 0, 0, 1, 0, 1, 0], [0, 1, 0, 0, 1, 0, 1]]
    gk.ab.ilam = 1
    for _ in range(3):
        gk.check()
        for key, values in gk.ab.lambda_schedules.items():
            assert len(values) == 2, (key, values)
        assert gk.ab.lambda_schedules["lambdaB_vdw"] == [0, 1]
        assert gk.ab.lambda_schedules["rest2_scale"] == [1.0, 1.0]
        assert gk.ab.lambdaB_vdw == 1


@pytest.mark.parametrize("backend,platform,precision", [
    ("unknown", "CUDA", "mixed"),
    ("legacy", "CUDA", "mixed"),
    ("cupo", "CPU", "mixed"),
    ("cupo", "CUDA", "double"),
])
def test_cupo_backend_requires_cuda_and_mixed(backend, platform, precision):
    gk = GlobalKeys()
    gk.openmm.perturb_nonbonded_backend = backend
    gk.openmm.platform = platform
    gk.openmm.precision = precision
    with pytest.raises(ValueError, match="backend|mixed"):
        gk.check()


def test_cupo_backend_rejects_relocation_before_reading_input_files():
    gk = GlobalKeys()
    gk.openmm.perturb_nonbonded_backend = "cupo"
    gk.relocation_mc.enable = True
    with pytest.raises(ValueError, match="RelocationMC requires.*OMM"):
        get_system_topology(gk, enable_perturb_nonbonded=True)


@pytest.mark.parametrize("backend", ["omm", "cupo"])
def test_lrc_default_and_explicit_opt_out(backend):
    gk = GlobalKeys()
    gk.openmm.perturb_nonbonded_backend = backend
    assert gk.openmm.perturb_nonbonded_lrc is True
    gk.check()
    gk.openmm.perturb_nonbonded_lrc = False
    gk.check()
    assert gk.openmm.perturb_nonbonded_lrc is False


@pytest.mark.parametrize("invalid", ["false", "true", 0, 1, None])
def test_lrc_rejects_ambiguous_non_boolean(invalid):
    gk = GlobalKeys()
    gk.openmm.perturb_nonbonded_lrc = invalid
    with pytest.raises(ValueError, match="must be a boolean"):
        gk.check()


def _installed_perturb_force():
    """Only a genuinely absent optional package skips the integration variants.

    A present but broken installation (missing dependency/ABI errors) must fail.
    The generic CI image intentionally does not include native Perturb plugins.
    """
    try:
        from PerturbNonbondedPlugin import PerturbNonbondedForce
    except ModuleNotFoundError as exc:
        if exc.name != "PerturbNonbondedPlugin":
            raise
        pytest.skip("Optional PerturbNonbondedPlugin is not installed; unit contracts still run")
    if not (
        hasattr(PerturbNonbondedForce, "setBackend")
        and hasattr(PerturbNonbondedForce, "OMM")
        and hasattr(PerturbNonbondedForce, "CuPO")
    ):
        pytest.skip("Installed PerturbNonbondedPlugin is OMM-only without CuPO backend API")
    return PerturbNonbondedForce


@pytest.fixture(params=["test_double", "installed_plugin"])
def perturb_force_implementation(request, monkeypatch):
    if request.param == "installed_plugin":
        return _installed_perturb_force()

    import sys
    from types import SimpleNamespace
    import openmm as mm

    class BuilderForce(mm.NonbondedForce):
        """Builder adapter, not an alchemical solver; retains real OpenMM LRC/XML."""
        OMM = 0
        CuPO = 1

        def setBackend(self, backend):
            self.backend = backend

        def addParticle(self, chargeA, sigmaA, epsilonA, chargeB, sigmaB, epsilonB, isDummy, isREST2):
            return super().addParticle(chargeA, sigmaA, epsilonA)

        def setSoftcoreAlpha(self, alpha):
            self.softcore_alpha = alpha

        def enableEnergyConstantCache(self, enabled):
            self.energy_cache = enabled

        def setLambdaSchedules(self, *schedules):
            self.schedules = schedules

    monkeypatch.setitem(sys.modules, "PerturbNonbondedPlugin",
                        SimpleNamespace(PerturbNonbondedForce=BuilderForce))
    return BuilderForce


@pytest.mark.parametrize("backend", ["omm", "cupo"])
@pytest.mark.parametrize("enabled", [False, True])
def test_builder_lrc_is_explicit_not_inherited_from_source(backend, enabled, perturb_force_implementation):
    import openmm as mm
    from felis.utils.omm.omm_system import _make_perturb_nonbonded_force
    source = mm.NonbondedForce()
    source.setUseDispersionCorrection(not enabled)
    source.setEwaldErrorTolerance(1e-4)
    source.addParticle(0, .3, .5)
    schedule = {"lambdaA_charge": [1.], "lambdaB_charge": [0.],
                "lambdaC_charge": [0.], "lambdaA_vdw": [1.],
                "lambdaB_vdw": [0.], "rest2_scale": [1.]}
    force, *_ = _make_perturb_nonbonded_force(
        source, 1, [0], schedule, 0, OHH_list=[], enable_alchem_water=False,
        use_cupo=(backend == "cupo"), use_dispersion_correction=enabled)
    assert force.getUseDispersionCorrection() is enabled
    assert force.getEwaldErrorTolerance() == pytest.approx(1e-4)
    assert source.getUseDispersionCorrection() is (not enabled)
    xml = mm.XmlSerializer.serialize(force)
    assert 'dispersionCorrection="%d"' % int(enabled) in xml


def test_resume_identity_changes_when_perturb_lrc_changes(perturb_force_implementation):
    import types
    import openmm as mm
    PerturbNonbondedForce = perturb_force_implementation
    from felis.protocols.dyn.hremd_io import _shared_replica_identity
    system = mm.System()
    system.addParticle(12.)
    force = PerturbNonbondedForce()
    force.addParticle(0., .3, .5, 0., .3, 0., True, False)
    system.addForce(force)
    replica = types.SimpleNamespace(system=system)
    force.setUseDispersionCorrection(False)
    off = _shared_replica_identity(replica)
    force.setUseDispersionCorrection(True)
    on = _shared_replica_identity(replica)
    assert off["system_xml_sha256"] != on["system_xml_sha256"]

@pytest.mark.parametrize("ordinary", ["openmm", "cupo_native"])
def test_omm_backend_is_accepted_and_legacy_alias_is_rejected(ordinary):
    gk = GlobalKeys()
    gk.openmm.nonbonded_backend = ordinary
    gk.openmm.perturb_nonbonded_backend = "omm"
    gk.check()
    assert gk.openmm.perturb_nonbonded_backend == "omm"
    gk.openmm.perturb_nonbonded_backend = "legacy"
    with pytest.raises(ValueError, match="must be 'omm' or 'cupo'"):
        gk.check()


def test_defaults_and_shadow_yaml_opt_in(tmp_path):
    gk = GlobalKeys()
    assert gk.openmm.perturb_nonbonded_backend == "omm"
    assert gk.relocation_mc.use_omm_shadow_context is False
    path = tmp_path / "shadow.yaml"
    path.write_text("openmm:\n  perturb_nonbonded_backend: cupo\n"
                    "relocation_mc:\n  enable: true\n  use_omm_shadow_context: true\n")
    gk.update_by_cfg(str(path))
    gk.check()
    assert gk.relocation_mc.use_omm_shadow_context is True


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("invalid", ["false", "true", 0, 1, None])
def test_shadow_opt_in_requires_real_boolean(enabled, invalid):
    gk = GlobalKeys()
    gk.relocation_mc.enable = enabled
    gk.relocation_mc.use_omm_shadow_context = invalid
    with pytest.raises(ValueError, match="use_omm_shadow_context must be a boolean"):
        gk.check()


@pytest.mark.parametrize("use_cupo,expected", [(False, 7), (True, 11)])
def test_builder_uses_unified_backend_enums(monkeypatch, use_cupo, expected):
    import sys
    from types import SimpleNamespace
    import openmm as mm
    from felis.utils.omm.omm_system import _make_perturb_nonbonded_force

    selected = []

    class StopAfterSelection(Exception):
        pass

    class FakeForce:
        OMM = 7
        CuPO = 11

        def setBackend(self, backend):
            selected.append(backend)
            raise StopAfterSelection

    monkeypatch.setitem(sys.modules, "PerturbNonbondedPlugin",
                        SimpleNamespace(PerturbNonbondedForce=FakeForce))
    schedule = {key: [1.] for key in ("lambdaA_charge", "lambdaB_charge", "lambdaC_charge",
                                     "lambdaA_vdw", "lambdaB_vdw", "rest2_scale")}
    with pytest.raises(StopAfterSelection):
        _make_perturb_nonbonded_force(mm.NonbondedForce(), 0, [], schedule, 0, use_cupo=use_cupo)
    assert selected == [expected]


@pytest.mark.parametrize("missing_name", ["PerturbNonbondedPlugin", "missing_native_dependency"])
def test_optional_plugin_skip_is_limited_to_absent_package(monkeypatch, missing_name):
    import builtins
    original = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "PerturbNonbondedPlugin":
            raise ModuleNotFoundError(f"No module named '{missing_name}'", name=missing_name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    expected = pytest.skip.Exception if missing_name == "PerturbNonbondedPlugin" else ModuleNotFoundError
    with pytest.raises(expected):
        _installed_perturb_force()


def test_broken_native_plugin_is_not_skipped(monkeypatch):
    import builtins
    original = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "PerturbNonbondedPlugin":
            raise ImportError("native ABI mismatch")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    with pytest.raises(ImportError, match="native ABI mismatch"):
        _installed_perturb_force()
