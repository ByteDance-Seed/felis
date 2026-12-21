# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Dynamics-backend selection stays separate from the nonbonded backend."""
from types import SimpleNamespace

import pytest
from openmm import unit

from felis.configs import GlobalKeys
from felis.utils.omm import omm_integrator
from felis.utils.omm import omm_system


@pytest.mark.parametrize("backend,platform,precision", [
    ("invalid", "CUDA", "mixed"),
    ("nvidia", "CPU", "mixed"),
    ("nvidia", "CUDA", "double"),
])
def test_invalid_nvidia_dynamics_configuration(backend, platform, precision):
    g = GlobalKeys()
    g.openmm.dynamics_backend = backend
    g.openmm.platform = platform
    g.openmm.precision = precision
    with pytest.raises(ValueError, match="dynamics"):
        g.check()


def test_default_dynamics_remain_openmm():
    assert GlobalKeys().openmm.dynamics_backend == "openmm"


def test_nvidia_integrator_receives_matching_units_seed_and_com_frequency(monkeypatch):
    calls = {}
    class Integrator:
        def setConstraintTolerance(self, tol):
            calls["tolerance"] = tol
    def make(temperature, friction, timestep, **kwargs):
        calls.update(temperature=temperature.value_in_unit(unit.kelvin),
                     friction=friction.value_in_unit(unit.picosecond**-1),
                     timestep=timestep.value_in_unit(unit.picosecond), **kwargs)
        return Integrator()
    monkeypatch.setattr(omm_integrator, "get_nvidia_plugin", lambda: SimpleNamespace(LangevinMiddleIntegrator=make))
    g = GlobalKeys()
    g.openmm.dynamics_backend = "nvidia"
    g.integrator.dt_ps = 0.004
    g.integrator.randomseed = 123
    omm_system.get_integrator(g)
    assert calls == {"temperature":g.integrator.targetT_K, "friction":g.integrator.friction_1_ps,
                     "timestep":0.004, "comFrequency":1, "seed":123, "tolerance":g.integrator.constraint_tol}


def test_nvidia_barostat_receives_pressure_in_bar(monkeypatch):
    calls = {}
    def make(pressure, temperature, frequency):
        calls.update(pressure=pressure.value_in_unit(unit.bar),
                     temperature=temperature.value_in_unit(unit.kelvin), frequency=frequency)
        return object()
    monkeypatch.setattr(omm_system, "_get_nvidia_dynamics", lambda: SimpleNamespace(MonteCarloBarostat=make))
    forces = []
    g = GlobalKeys()
    g.openmm.dynamics_backend = "nvidia"
    g.integrator.npt = 1
    omm_system._add_monte_carlo_barostat(SimpleNamespace(addForce=forces.append), g)
    assert len(forces) == 1
    assert calls == {"pressure":g.integrator.targetP_bar, "temperature":g.integrator.targetT_K,
                     "frequency":g.integrator.npt_mc_freq}
