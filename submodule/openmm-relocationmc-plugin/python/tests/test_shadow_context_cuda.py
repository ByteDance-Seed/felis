# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Opt-in real CUDA regression (not mocked): RMC_TEST_CUDA=1.
Requires freshly rebuilt Perturb/RMC bindings and explicit plugin library paths.
Set RMC_TEST_NV=1 and supply a compatible nv_openmm_plugin to test NV dynamics.
Run with python -P to avoid importing unbuilt source bindings.
"""
import gc
import math
import os
import tempfile
import unittest
# GPU dependencies are imported only when explicitly enabled, so the existing
# headers-only CPU/SWIG test discovery does not require installed plugin wheels.


@unittest.skipUnless(os.environ.get('RMC_TEST_CUDA') == '1', 'GPU test explicitly disabled')
class ShadowCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np, mm, unit, PF, RelocationMC, LabileMolSiteParameters
        import numpy as np
        import openmm as mm
        from openmm import unit
        from PerturbNonbondedPlugin import PerturbNonbondedForce as PF
        from RelocationMCPlugin import RelocationMC, LabileMolSiteParameters
        mm.Platform.loadPluginLibrary(os.environ['PERTURB_PLUGIN_LIBRARY'])
        mm.Platform.loadPluginLibrary(os.environ['RMC_PLUGIN_LIBRARY'])

    def make(self, dynamics='openmm', shadow=True, backend=None):
        s=mm.System();s.setDefaultPeriodicBoxVectors(mm.Vec3(4,0,0),mm.Vec3(0,4,0),mm.Vec3(0,0,4))
        s.addParticle(12)
        f=PF();f.setBackend(PF.CuPO if backend is None else backend);f.setNonbondedMethod(PF.PME)
        f.setCutoffDistance(1.0);f.setUseDispersionCorrection(True);f.setExceptionsUsePeriodicBoundaryConditions(True)
        for name,value in [('lambdaA_charge',1),('lambdaB_charge',0),('lambdaC_charge',0),('lambdaA_vdw',1),('lambdaB_vdw',0),('rest2_scale',1)]:f.addGlobalParameter(name,value)
        f.addParticle(0,.3,0,0,.3,0,False,False)
        ref=[mm.Vec3(0,0,0),mm.Vec3(.09572,0,0),mm.Vec3(-.02399872,.09266272,0)]
        params=[(-.834,.315,.65),(.417,.1,0),(.417,.1,0)]
        positions=[mm.Vec3(2,2,2)]
        for first,anchor in [(1,mm.Vec3(2.3,2.2,2)),(4,mm.Vec3(.4,.5,.3))]:
            for mass,(q,sigma,epsilon),r in zip([16,1,1],params,ref):
                s.addParticle(mass);f.addParticle(q,sigma,epsilon,q,sigma,epsilon,False,False);positions.append(anchor+r)
            for a,b in [(0,1),(0,2),(1,2)]:
                delta=ref[a]-ref[b];s.addConstraint(first+a,first+b,math.sqrt(sum(t*t for t in delta)))
                f.addException(first+a,first+b,0,.3,0)
        s.addForce(f)
        r=RelocationMC(300,.75,5,256);r.setUseCavityBias(False);r.setProtocolVersion(RelocationMC.MTM)
        r.setRandomSeed(32123);r.setLigandAtoms([0]);r.setLabileMolSiteParameters([LabileMolSiteParameters(*p) for p in params])
        r.setLabileMolReferencePositions(ref);r.addLabileMol([1,2,3],1);r.addLabileMol([4,5,6],4);r.setUseOMMShadowContext(shadow);s.addForce(r)
        if dynamics=='nv':
            import nv_openmm_plugin as nv
            i=nv.LangevinMiddleIntegrator(300,.5,.001,comFrequency=1,seed=731)
            s.addForce(nv.MonteCarloBarostat(1,300,25,seed=732))
        else:
            i=mm.LangevinMiddleIntegrator(300,.5,.001);i.setRandomNumberSeed(731)
            s.addForce(mm.CMMotionRemover(1));s.addForce(mm.MonteCarloBarostat(1,300,25))
        i.setConstraintTolerance(1e-8)
        return s,i,f,r,positions

    def check_timing(self, answer):
        fields = ("totalWallSeconds", "parentSyncSeconds", "stateDownloadSeconds",
                  "stateUploadSeconds", "energyPreparationSeconds", "kernelWallSeconds",
                  "shadowInnerWallSeconds", "parentCommitSeconds")
        for field in fields:
            self.assertTrue(math.isfinite(getattr(answer, field)), field)
            self.assertGreaterEqual(getattr(answer, field), 0.0, field)
        exclusive = sum(getattr(answer, field) for field in fields
                        if field not in ("totalWallSeconds", "shadowInnerWallSeconds"))
        self.assertLessEqual(exclusive, answer.totalWallSeconds+1e-9)
        self.assertLessEqual(answer.energyPreparationSeconds+answer.kernelWallSeconds,
                             answer.shadowInnerWallSeconds+1e-9)
        self.assertLessEqual(answer.shadowInnerWallSeconds, answer.totalWallSeconds+1e-9)
        if not answer.accepted:
            self.assertEqual(answer.parentCommitSeconds, 0.0)

    def exercise(self, dynamics):
        s,i,f,r,pos=self.make(dynamics)
        c=mm.Context(s,i,mm.Platform.getPlatformByName('CUDA'),{'DeviceIndex':'0','Precision':'mixed','DeterministicForces':'true'})
        c.setPositions(pos);c.setVelocitiesToTemperature(300,231);c.applyVelocityConstraints(1e-8)
        accepted=0
        for attempt in range(48):
            # Keep a nonempty inner/outer population and verify genuine rigid
            # rotations, not merely the one-site CUDA decision-oracle fixture.
            c.setPositions(pos)
            before=c.getState(getPositions=True,getVelocities=True)
            answer=r.attemptExchange(c);self.assertTrue(answer.usedOMMShadowContext)
            self.check_timing(answer)
            after=c.getState(getPositions=True,getVelocities=True)
            x=np.asarray(after.getPositions().value_in_unit(unit.nanometer));v=np.asarray(after.getVelocities().value_in_unit(unit.nanometer/unit.picosecond))
            x0=np.asarray(before.getPositions().value_in_unit(unit.nanometer));v0=np.asarray(before.getVelocities().value_in_unit(unit.nanometer/unit.picosecond))
            moved=set(answer.movedAtomIndices) if answer.accepted else set()
            for atom in set(range(7))-moved:
                np.testing.assert_array_equal(x[atom],x0[atom]);np.testing.assert_array_equal(v[atom],v0[atom])
            if answer.accepted:
                accepted+=1;ids=list(answer.movedAtomIndices);m=np.array([s.getParticleMass(a).value_in_unit(unit.dalton) for a in ids])
                np.testing.assert_allclose((v[ids]*m[:,None]).sum(axis=0),(v0[ids]*m[:,None]).sum(axis=0),atol=2e-6,rtol=2e-6)
                self.assertAlmostEqual(float((v[ids]**2*m[:,None]).sum()),float((v0[ids]**2*m[:,None]).sum()),delta=2e-5)
                for a in ids:
                    for b in ids:self.assertAlmostEqual(np.linalg.norm(x[a]-x[b]),np.linalg.norm(x0[a]-x0[b]),delta=2e-7)
        self.assertGreater(accepted,0,'Must observe an accepted rigid-water relocation')
        # Directly test subsequent MD, automatic RMC, and both barostat classes.
        c.setPositions(pos);i.step(100)
        state=c.getState(getEnergy=True,getForces=True,getPositions=True)
        self.assertTrue(np.isfinite(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)).all())
        self.assertTrue(math.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)))
        self.assertEqual(c.getStepCount(),100)
        # Construction-only flag cannot be hot-switched.
        r.setUseOMMShadowContext(False)
        with self.assertRaisesRegex(Exception,'reinitialization'):r.updateParametersInContext(c)
        r.setUseOMMShadowContext(True)
        print('RIGID_WATER_SHADOW_PASS',dynamics,'accepted',accepted,flush=True)
        del c,i,s;gc.collect()

    def next_step_matches_fresh_context(self, dynamics):
        import xml.etree.ElementTree as ET
        s,i,f,r,pos=self.make(dynamics)
        i.setFriction(0.0)
        props={'DeviceIndex':'0','Precision':'mixed','DeterministicForces':'true'}
        c=mm.Context(s,i,mm.Platform.getPlatformByName('CUDA'),props)
        c.setPositions(pos);c.setVelocitiesToTemperature(300,133);c.applyVelocityConstraints(1e-8)
        i.step(1)  # establish integrator retained forces before the relocation
        found=False
        for _ in range(64):
            if r.attemptExchange(c).accepted:
                found=True;break
        self.assertTrue(found,'Need an accepted relocation to test force invalidation')
        initial=c.getState(getPositions=True,getVelocities=True,getParameters=True)
        root=ET.fromstring(mm.XmlSerializer.serialize(s));fs=root.find('Forces')
        for force in list(fs):
            if force.get('type')=='RelocationMC':fs.remove(force)
        fresh_system=mm.XmlSerializer.deserialize(ET.tostring(root,encoding='unicode'))
        fresh_integrator=mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(i))
        fresh=mm.Context(fresh_system,fresh_integrator,mm.Platform.getPlatformByName('CUDA'),props)
        fresh.setPeriodicBoxVectors(*initial.getPeriodicBoxVectors());fresh.setPositions(initial.getPositions());fresh.setVelocities(initial.getVelocities())
        fresh.setTime(c.getTime());fresh.setStepCount(c.getStepCount())
        for k,v in c.getParameters().items():fresh.setParameter(k,v)
        # No main getEnergy/getForces between accepted RMC and this MD step.
        i.step(1);fresh_integrator.step(1)
        a=c.getState(getPositions=True,getVelocities=True);b=fresh.getState(getPositions=True,getVelocities=True)
        np.testing.assert_allclose(a.getPositions(asNumpy=True).value_in_unit(unit.nanometer),b.getPositions(asNumpy=True).value_in_unit(unit.nanometer),rtol=0,atol=2e-7)
        np.testing.assert_allclose(a.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond),b.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond),rtol=2e-5,atol=2e-5)
        del fresh,c,fresh_integrator,i,fresh_system,s;gc.collect()

    def test_next_step_openmm(self):self.next_step_matches_fresh_context('openmm')

    @unittest.skipUnless(os.environ.get('RMC_TEST_NV')=='1','Compatible NV dynamics not supplied')
    def test_next_step_nv(self):self.next_step_matches_fresh_context('nv')

    def test_openmm_dynamics(self):self.exercise('openmm')

    @unittest.skipUnless(os.environ.get('RMC_TEST_NV')=='1','Compatible NV dynamics not supplied')
    def test_nv_dynamics(self):self.exercise('nv')

    def test_shadow_rejects_omm_parent(self):
        s,i,f,r,pos=self.make(backend=PF.OMM)
        with self.assertRaisesRegex(Exception,'CuPO parent'):
            mm.Context(s,i,mm.Platform.getPlatformByName('CUDA'),{'DeviceIndex':'0','Precision':'mixed'})

if __name__=='__main__':unittest.main(verbosity=2)
