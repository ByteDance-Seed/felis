# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Python-facing backend contract tests.

Run with matching OpenMM and freshly rebuilt bindings on PYTHONPATH. Set
PERTURB_PLUGIN_LIBRARY to this build's libPerturbNonbondedForceCUDA.so for GPU
tests. Without it, API/XML tests run and GPU tests skip (not claim success).
Use `python -P path/to/test_backend_selection.py` (Python >=3.11) so the
unbuilt source package next to this test does not shadow the built bindings.
"""
import copy
import math
import os
import unittest
import xml.etree.ElementTree as ET

import openmm as mm
from openmm import unit
from PerturbNonbondedPlugin import PerturbNonbondedForce as Force


class BackendAPI(unittest.TestCase):
    def test_default_and_invalid_backend(self):
        force = Force()
        self.assertEqual(Force.Legacy, Force.OMM)
        self.assertEqual(Force.OMM, 0)
        force.setBackend(Force.Legacy)
        self.assertEqual(force.getBackend(), Force.OMM)
        force.setBackend(Force.CuPO)
        self.assertEqual(force.getBackend(), Force.CuPO)
        with self.assertRaises(Exception):
            force.setBackend(99)
        self.assertEqual(force.getBackend(), Force.CuPO)

    def test_xml_round_trip_and_deepcopy(self):
        for backend in (Force.OMM, Force.CuPO):
            force = Force()
            force.setBackend(backend)
            system = mm.System()
            system.addParticle(12)
            force.addParticle(0, 0.3, 0, 0, 0.3, 0, False, False)
            system.addForce(force)
            xml = mm.XmlSerializer.serialize(system)
            for cloned in (mm.XmlSerializer.deserialize(xml), copy.deepcopy(system)):
                root = ET.fromstring(mm.XmlSerializer.serialize(cloned))
                node = root.find('Forces')[0]
                self.assertEqual(int(node.get('backend')), backend)
                self.assertEqual(node.get('version'), '6')

    def test_historical_xml_and_invalid_selection(self):
        force = Force()
        xml = mm.XmlSerializer.serialize(force)
        for version, expected in ((4, Force.OMM), (5, Force.CuPO)):
            root = ET.fromstring(xml)
            root.set('version', str(version))
            root.attrib.pop('backend')
            restored = mm.XmlSerializer.deserialize(ET.tostring(root, encoding='unicode'))
            encoded = ET.fromstring(mm.XmlSerializer.serialize(restored))
            self.assertEqual(int(encoded.get('backend')), expected)
        for value in ('99', None):
            root = ET.fromstring(xml)
            if value is None:
                root.attrib.pop('backend')
            else:
                root.set('backend', value)
            with self.assertRaises(Exception):
                mm.XmlSerializer.deserialize(ET.tostring(root, encoding='unicode'))


@unittest.skipUnless(os.environ.get('PERTURB_PLUGIN_LIBRARY'), 'CUDA plugin path not supplied')
class BackendCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mm.Platform.loadPluginLibrary(os.environ['PERTURB_PLUGIN_LIBRARY'])

    @staticmethod
    def force(backend, group=0):
        f = Force()
        f.setBackend(backend)
        f.setForceGroup(group)
        f.setNonbondedMethod(Force.PME)
        f.setCutoffDistance(0.8)
        f.setUseDispersionCorrection(False)
        f.setExceptionsUsePeriodicBoundaryConditions(True)
        for charge in (0.5, -0.5):
            f.addParticle(charge, 0.3, 0.2, 0, 0.3, 0, True, False)
        for name, value in [('lambdaA_charge', 1), ('lambdaB_charge', 0), ('lambdaC_charge', 0),
                            ('lambdaA_vdw', 1), ('lambdaB_vdw', 0), ('rest2_scale', 1)]:
            f.addGlobalParameter(name, value)
        return f

    def context(self, forces, precision='mixed'):
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(mm.Vec3(3.2, 0, 0), mm.Vec3(0, 3.2, 0), mm.Vec3(0, 0, 3.2))
        system.addParticle(12)
        system.addParticle(12)
        for f in forces:
            system.addForce(f)
        itg = mm.VerletIntegrator(0.0001)
        ctx = mm.Context(system, itg, mm.Platform.getPlatformByName('CUDA'),
                         {'DeviceIndex': '0', 'Precision': precision})
        ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.35, 0, 0)])
        return system, itg, ctx

    @staticmethod
    def energy(ctx, groups=-1):
        energy = ctx.getState(getEnergy=True, groups=groups).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert math.isfinite(energy)
        return energy

    def test_two_backends_in_one_system(self):
        objects = self.context([self.force(Force.OMM, 1), self.force(Force.CuPO, 2)])
        ctx = objects[2]
        legacy = self.energy(ctx, 1 << 1)
        cupo = self.energy(ctx, 1 << 2)
        self.assertAlmostEqual(self.energy(ctx), legacy+cupo, delta=0.01)
        for backend, reference in ((Force.OMM, legacy), (Force.CuPO, cupo)):
            single = self.context([self.force(backend)])
            self.assertAlmostEqual(self.energy(single[2]), reference, delta=0.01)

    def test_reinitialize_and_update_guard(self):
        force = self.force(Force.OMM)
        objects = self.context([force])
        ctx = objects[2]
        legacy = self.energy(ctx)
        alpha, nx, ny, nz = force.getPMEParametersInContext(ctx)
        self.assertTrue(alpha > 0 and nx > 0 and ny > 0 and nz > 0)
        force.setBackend(Force.CuPO)
        self.assertAlmostEqual(self.energy(ctx), legacy, delta=1e-5)
        with self.assertRaisesRegex(Exception, 'reinitialize'):
            force.updateParametersInContext(ctx)
        ctx.reinitialize(preserveState=True)
        self.assertTrue(math.isfinite(self.energy(ctx)))
        force.setBackend(Force.OMM)
        ctx.reinitialize(preserveState=True)
        self.assertAlmostEqual(self.energy(ctx), legacy, delta=1e-5)

    def test_legacy_double_and_cupo_rejection(self):
        legacy = self.context([self.force(Force.OMM)], 'double')
        self.assertTrue(math.isfinite(self.energy(legacy[2])))
        with self.assertRaisesRegex(Exception, 'single|mixed|double'):
            self.context([self.force(Force.CuPO)], 'double')


if __name__ == '__main__':
    unittest.main(verbosity=2)
