# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""CPU-only conversion tests: real OpenMM source, recording target adapter.

Run with: python -m unittest discover -s openmm-relocationmc-plugin/python/tests
The adapter models PerturbNonbonded's extended addParticle API without requiring
its compiled wrapper. It retains real OpenMM units, serialization and ownership.
"""
import importlib.util
from pathlib import Path
import types
import unittest

try:
    import openmm
    from openmm import unit
except ImportError:
    openmm = None

spec = importlib.util.spec_from_file_location(
    "relocation_example", Path(__file__).resolve().parents[1] / "example_relocationmc_simulation.py"
)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)

if openmm is not None:
    class TargetAdapter(openmm.NonbondedForce):
        @staticmethod
        def isinstance(force):
            return False

        def addParticle(self, q, sigma, epsilon, qb, sigmab, epsilonb, flag_a, flag_b):
            assert (q, sigma, epsilon) == (qb, sigmab, epsilonb)
            assert not flag_a and not flag_b
            return super().addParticle(q, sigma, epsilon)

        def setUseSwitchingFunction(self, use):
            # Model the actual plugin's unsupported settings, not just OpenMM.
            if use:
                raise ValueError("LJ with Switching Function is not supported")
            super().setUseSwitchingFunction(use)

        def addException(self, atom1, atom2, charge_product, sigma, epsilon):
            if charge_product != 0.0 or epsilon != 0.0:
                raise ValueError("nonzero exceptions are not supported")
            return super().addException(atom1, atom2, charge_product, sigma, epsilon)


@unittest.skipIf(openmm is None, "OpenMM Python package is required")
class NonbondedConversionTests(unittest.TestCase):
    def make_system(self, method=None):
        system = openmm.System()
        force = openmm.NonbondedForce()
        force.setName("source nonbonded")
        force.setNonbondedMethod(force.PME if method is None else method)
        force.setCutoffDistance(1.17 * unit.nanometer)
        force.setPMEParameters(2.3 / unit.nanometer, 24, 28, 32)
        force.setEwaldErrorTolerance(1e-5)
        force.setForceGroup(3)
        force.setReciprocalSpaceForceGroup(7)
        force.setUseSwitchingFunction(False)
        force.setSwitchingDistance(1.02 * unit.nanometer)
        force.setUseDispersionCorrection(False)
        force.setExceptionsUsePeriodicBoundaryConditions(True)
        force.setReactionFieldDielectric(61.0)
        for q in (-0.8, 0.4, 0.4):
            system.addParticle(16)
            force.addParticle(q, 0.31, 0.6)
        force.addException(0, 1, 0.0, 0.2, 0.0)
        system.addForce(force)
        return system, force

    def convert(self, system):
        return example.convert_standard_nonbonded(
            system, types.SimpleNamespace(PerturbNonbondedForce=TargetAdapter), openmm, unit
        )

    def test_serialized_pme_settings_and_particle_parameters_are_preserved(self):
        system, _ = self.make_system()
        # Exercise the --system-xml source, not just a freshly created Force.
        system = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
        source = system.getForce(0)
        scalar_getters = (
            "getName", "getNonbondedMethod", "getCutoffDistance", "getPMEParameters",
            "getReactionFieldDielectric", "getEwaldErrorTolerance", "getUseSwitchingFunction",
            "getSwitchingDistance", "getUseDispersionCorrection", "getIncludeDirectSpace",
            "getExceptionsUsePeriodicBoundaryConditions", "getForceGroup",
            "getReciprocalSpaceForceGroup",
        )
        expected = {getter: getattr(source, getter)() for getter in scalar_getters}
        particles = [source.getParticleParameters(i) for i in range(source.getNumParticles())]
        exceptions = [source.getExceptionParameters(i) for i in range(source.getNumExceptions())]
        target = self.convert(system)
        for getter, value in expected.items():
            with self.subTest(getter=getter):
                self.assertEqual(value, getattr(target, getter)())
        self.assertEqual(particles, [target.getParticleParameters(i) for i in range(target.getNumParticles())])
        self.assertEqual(exceptions, [target.getExceptionParameters(i) for i in range(target.getNumExceptions())])
        self.assertEqual(1, system.getNumForces())

    def test_disabled_switch_and_direct_space_settings_are_preserved(self):
        system, source = self.make_system()
        source.setUseSwitchingFunction(False)
        source.setIncludeDirectSpace(False)
        target = self.convert(system)
        self.assertFalse(target.getUseSwitchingFunction())
        self.assertFalse(target.getIncludeDirectSpace())
        self.assertEqual(1.02 * unit.nanometer, target.getSwitchingDistance())

    def test_non_pme_is_rejected_without_mutating_system(self):
        for method in (openmm.NonbondedForce.NoCutoff, openmm.NonbondedForce.CutoffNonPeriodic,
                       openmm.NonbondedForce.CutoffPeriodic, openmm.NonbondedForce.Ewald,
                       openmm.NonbondedForce.LJPME):
            with self.subTest(method=method):
                system, _ = self.make_system(method)
                before = openmm.XmlSerializer.serialize(system)
                with self.assertRaisesRegex(ValueError, "requires PME"):
                    self.convert(system)
                self.assertEqual(before, openmm.XmlSerializer.serialize(system))

    def test_switched_source_is_rejected_without_mutating_system(self):
        system, source = self.make_system()
        source.setUseSwitchingFunction(True)
        before = openmm.XmlSerializer.serialize(system)
        with self.assertRaisesRegex(ValueError, "does not support an LJ switching function"):
            self.convert(system)
        self.assertEqual(before, openmm.XmlSerializer.serialize(system))

    def test_nonzero_exceptions_are_rejected_without_mutating_system(self):
        for charge_product, epsilon in ((0.2, 0.0), (0.0, 0.3)):
            with self.subTest(charge_product=charge_product, epsilon=epsilon):
                system, source = self.make_system()
                source.setExceptionParameters(0, 0, 1, charge_product, 0.2, epsilon)
                before = openmm.XmlSerializer.serialize(system)
                with self.assertRaisesRegex(ValueError, "requires zero charge product and epsilon"):
                    self.convert(system)
                self.assertEqual(before, openmm.XmlSerializer.serialize(system))

    def test_parameter_offsets_are_rejected_without_mutating_system(self):
        for offset_kind in ("particle", "exception"):
            with self.subTest(offset_kind=offset_kind):
                system, source = self.make_system()
                source.addGlobalParameter("scale", 1.0)
                if offset_kind == "particle":
                    source.addParticleParameterOffset("scale", 0, 0.1, 0, 0)
                else:
                    source.addExceptionParameterOffset("scale", 0, 0.1, 0, 0)
                before = openmm.XmlSerializer.serialize(system)
                with self.assertRaisesRegex(ValueError, "parameter offsets"):
                    self.convert(system)
                self.assertEqual(before, openmm.XmlSerializer.serialize(system))

    def test_non_conflicting_global_parameters_are_preserved(self):
        system, source = self.make_system()
        source.addGlobalParameter("workflow_parameter", 0.7)
        target = self.convert(system)
        parameters = {target.getGlobalParameterName(i): target.getGlobalParameterDefaultValue(i)
                      for i in range(target.getNumGlobalParameters())}
        self.assertEqual(0.7, parameters["workflow_parameter"])
        self.assertEqual(1.0, parameters["lambdaA_charge"])
        self.assertEqual(0.0, parameters["lambdaB_vdw"])

    def test_reserved_global_parameters_are_rejected_without_mutating_system(self):
        system, source = self.make_system()
        source.addGlobalParameter("lambdaA_charge", 0.5)
        before = openmm.XmlSerializer.serialize(system)
        with self.assertRaisesRegex(ValueError, "global parameter names conflict"):
            self.convert(system)
        self.assertEqual(before, openmm.XmlSerializer.serialize(system))


if __name__ == "__main__":
    unittest.main()
