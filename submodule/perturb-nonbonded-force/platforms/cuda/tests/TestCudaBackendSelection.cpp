// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

// Public API regression: both backends coexist without global factory replacement.
#include "PerturbNonbondedForce.h"
#include "openmm/Context.h"
#include "openmm/Platform.h"
#include "openmm/State.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/internal/AssertionUtilities.h"
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <memory>

using namespace OpenMM;
using namespace PerturbNonbondedPlugin;
using namespace std;
extern "C" void registerPerturbNonbondedCudaKernelFactories();

struct Fixture {
    System system;
    VerletIntegrator integrator{0.0001};
    PerturbNonbondedForce* force;
    unique_ptr<Context> context;
    Fixture(PerturbNonbondedForce::Backend backend, bool schedule, const string& precision) {
        system.setDefaultPeriodicBoxVectors(Vec3(3.2, 0, 0), Vec3(0, 3.2, 0), Vec3(0, 0, 3.2));
        system.addParticle(12); system.addParticle(12);
        force = new PerturbNonbondedForce();
        force->setBackend(backend);
        force->setNonbondedMethod(PerturbNonbondedForce::PME);
        force->setCutoffDistance(0.8);
        force->setExceptionsUsePeriodicBoundaryConditions(true);
        force->setUseDispersionCorrection(false);
        force->addParticle(0.5, 0.3, 0.2, 0.2, 0.3, 0.1, true, false);
        force->addParticle(-0.5, 0.3, 0.2, -0.2, 0.3, 0.1, true, false);
        if (schedule) {
            force->addGlobalParameter("replica_id", 0);
            force->enableEnergyConstantCache(true);
            force->setLambdaSchedules({1, 0.5}, {0, 0.5}, {0, 0}, {1, 0.5}, {0, 0.5}, {1, 1});
        } else {
            force->addGlobalParameter("lambdaA_charge", 1);
            force->addGlobalParameter("lambdaB_charge", 0);
            force->addGlobalParameter("lambdaC_charge", 0);
            force->addGlobalParameter("lambdaA_vdw", 1);
            force->addGlobalParameter("lambdaB_vdw", 0);
            force->addGlobalParameter("rest2_scale", 1);
        }
        system.addForce(force);
        context.reset(new Context(system, integrator, Platform::getPlatformByName("CUDA"),
            {{"Precision", precision}, {"DeviceIndex", "0"}}));
        context->setPositions({Vec3(0, 0, 0), Vec3(0.35, 0, 0)});
        context->setVelocities({Vec3(), Vec3()});
    }
    double energy() {
        State s = context->getState(State::Energy | State::Forces);
        ASSERT_EQUAL(true, isfinite(s.getPotentialEnergy()));
        for (const auto& f : s.getForces())
            for (int i = 0; i < 3; ++i) ASSERT_EQUAL(true, isfinite(f[i]));
        return s.getPotentialEnergy();
    }
};

void testCupoQueriesRejected(Fixture& cupo) {
    // Null device pointers are deliberate: rejection must precede GPU access.
    const double before = cupo.energy();
    const vector<function<void()>> queries = {
        [&] { cupo.force->getInteractionEnergyForRealParticlesCuda(*cupo.context, 0, 0, 0, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getDirectEnergyForCandidateParticlesCuda(*cupo.context, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getDirectEnergyForCandidateParticlesCudaContextPrecision(*cupo.context, 0, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getPMEPotentialAtPositionsCuda(*cupo.context, 0, 0, 0); },
        [&] { cupo.force->getPMEPotentialAtPositionsCudaContextPrecision(*cupo.context, 0, 0, 0, 0); },
        [&] { cupo.force->getSymmetricPMEReciprocalAtomicEnergiesCuda(*cupo.context, 0, 0); },
        [&] { cupo.force->getPMEPotentialFromParticlesCuda(*cupo.context, 0, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getPMEPotentialFromParticlesCudaContextPrecision(*cupo.context, 0, 0, 0, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getPMECandidateSelfEnergiesCuda(*cupo.context, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getPMECandidateSelfEnergiesCudaContextPrecision(*cupo.context, 0, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getDirectEnergyForCandidateSubsetCuda(*cupo.context, 0, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getDirectEnergyForCandidateSubsetCudaContextPrecision(*cupo.context, 0, 0, 0, 0, 0, 0, 0); },
        [&] { cupo.force->getDirectEnergyForRealParticlesPmeCuda(*cupo.context, 0, 0, 0, 0); },
        [&] { cupo.force->setCudaParticleQueryBlockPruningForTesting(*cupo.context, false); },
    };
    for (const auto& query : queries) {
        bool rejected = false;
        try { query(); }
        catch (const exception& e) {
            rejected = string(e.what()).find("OMM backend") != string::npos;
        }
        ASSERT_EQUAL(true, rejected);
    }
    ASSERT_EQUAL_TOL(before, cupo.energy(), 1e-7);
}

void exercise(const string& precision, bool scheduled) {
    Fixture legacy(PerturbNonbondedForce::OMM, scheduled, precision);
    const double legacyInitial = legacy.energy();
    Fixture cupo(PerturbNonbondedForce::CuPO, scheduled, precision);
    const double cupoInitial = cupo.energy();
    testCupoQueriesRejected(cupo);
    // Constructing CuPO must not replace the kernel of an existing OMM Context.
    ASSERT_EQUAL_TOL(legacyInitial, legacy.energy(), 1e-7);
    ASSERT_EQUAL(true, fabs(legacyInitial-cupoInitial) < 0.1);
    if (scheduled) {
        legacy.context->setParameter("replica_id", 1);
        cupo.context->setParameter("replica_id", 1);
    } else {
        legacy.context->setParameter("lambdaA_charge", 0.5);
        cupo.context->setParameter("lambdaA_charge", 0.5);
    }
    ASSERT_EQUAL(true, fabs(legacy.energy()-legacyInitial) > 1);
    ASSERT_EQUAL(true, fabs(cupo.energy()-cupoInitial) > 1);
    // Updating Force configuration is not an implicit live backend switch.
    const double before = legacy.energy();
    legacy.force->setBackend(PerturbNonbondedForce::CuPO);
    ASSERT_EQUAL_TOL(before, legacy.energy(), 1e-7);
    bool rejected = false;
    try { legacy.force->updateParametersInContext(*legacy.context); }
    catch (const exception& e) { rejected = string(e.what()).find("reinitialize") != string::npos; }
    ASSERT_EQUAL(true, rejected);
    legacy.context->reinitialize(true);
    ASSERT_EQUAL_TOL(cupo.energy(), legacy.energy(), 1e-6);
    legacy.force->setBackend(PerturbNonbondedForce::OMM);
    legacy.context->reinitialize(true);
    ASSERT_EQUAL_TOL(before, legacy.energy(), 1e-6);
    legacy.force->setParticleParameters(0, 0.4, 0.3, 0.2, 0.2, 0.3, 0.1, true, false);
    legacy.force->updateParametersInContext(*legacy.context);
    cupo.force->setParticleParameters(0, 0.4, 0.3, 0.2, 0.2, 0.3, 0.1, true, false);
    cupo.force->updateParametersInContext(*cupo.context);
    legacy.energy(); cupo.energy();
    legacy.integrator.step(100); cupo.integrator.step(100);
    legacy.energy(); cupo.energy();
}

int main(int argc, char** argv) {
    try {
        // This executable links CUDA directly. Register only that platform;
        // loading every optional platform can interpose their kernel-source
        // globals when CUDA is already a linked dependency of the executable.
        registerPerturbNonbondedCudaKernelFactories();
        const string precision = argc > 1 ? argv[1] : "mixed";
        exercise(precision, false);
        exercise(precision, true);
        cout << "PASS: OMM/CuPO coexistence, lambda updates, particle updates and bidirectional reinitialize (" << precision << ")" << endl;
    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }
    return 0;
}
