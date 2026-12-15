/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2015 Stanford University and the Authors.           *
 * Authors: Peter Eastman                                                     *
 * Contributors:                                                              *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included in *
 * all copies or substantial portions of the Software.                        *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,    *
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR      *
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE  *
 * USE OR OTHER DEALINGS IN THE SOFTWARE.                                     *
 * -------------------------------------------------------------------------- */

#include "openmm/OpenMMException.h"
#include "openmm/reference/ReferencePlatform.h"
#include "PerturbNonbondedForce.h"
#include "PerturbNonbondedKernels.h"
#include "TestReferencePerturbNonbondedForce.h"
#include "TestPerturbNonbondedForce.h"
#include <limits>
#include <memory>
#include <string>


namespace {

struct ScheduleFixture {
    const vector<double> lAq = {1.0, 0.0, 0.0, 0.0};
    const vector<double> lBq = {0.0, 1.0, 1.0, 1.0};
    const vector<double> lCq = {0.0, 0.0, 0.0, 0.0};
    const vector<double> lAv = {1.0, 1.0, 0.4, 0.0};
    const vector<double> lBv = {0.0, 0.0, 0.6, 1.0};
    const vector<double> r2s = {1.0, 1.0, 1.0, 1.0};

    System system;
    VerletIntegrator integrator{0.001};
    PerturbNonbondedForce* force = nullptr;
    unique_ptr<Context> context;

    explicit ScheduleFixture(bool cached) {
        force = new PerturbNonbondedForce();
        force->setNonbondedMethod(PerturbNonbondedForce::NoCutoff);
        force->setUseSwitchingFunction(false);
        force->setUseDispersionCorrection(false);
        force->setSoftcoreAlpha(1.0);
        force->enableEnergyConstantCache(cached);
        if (cached) {
            force->setLambdaSchedules(lAq, lBq, lCq, lAv, lBv, r2s);
            force->addGlobalParameter("replica_id", 0.0);
        }
        else {
            force->addGlobalParameter("lambdaA_charge", lAq[0]);
            force->addGlobalParameter("lambdaB_charge", lBq[0]);
            force->addGlobalParameter("lambdaC_charge", lCq[0]);
            force->addGlobalParameter("lambdaA_vdw", lAv[0]);
            force->addGlobalParameter("lambdaB_vdw", lBv[0]);
            force->addGlobalParameter("rest2_scale", r2s[0]);
        }
        for (double q : {0.2, -0.2}) {
            system.addParticle(12.0);
            force->addParticle(q, 0.3, 0.5, 0.0, 0.3, 0.0, true, false);
        }
        system.addForce(force);
        context.reset(new Context(system, integrator, platform));
        context->setPositions({Vec3(0.0, 0.0, 0.0), Vec3(0.45, 0.0, 0.0)});
    }

    void setLegacyReplica(int replica) {
        context->setParameter("lambdaA_charge", lAq[replica]);
        context->setParameter("lambdaB_charge", lBq[replica]);
        context->setParameter("lambdaC_charge", lCq[replica]);
        context->setParameter("lambdaA_vdw", lAv[replica]);
        context->setParameter("lambdaB_vdw", lBv[replica]);
        context->setParameter("rest2_scale", r2s[replica]);
    }

    double energy() const {
        return context->getState(State::Energy).getPotentialEnergy();
    }
};

void assertInvalidReplicaThrows(ScheduleFixture& fixture, double invalidIndex) {
    fixture.context->setParameter("replica_id", invalidIndex);
    bool threw = false;
    try {
        (void) fixture.energy();
    }
    catch (const OpenMMException& e) {
        threw = string(e.what()).find("replica_id") != string::npos;
    }
    ASSERT(threw);
}

void testReferenceLambdaSchedules() {
    ScheduleFixture scheduled(true);
    ScheduleFixture legacy(false);
    ASSERT_EQUAL(1, scheduled.force->getNumGlobalParameters());
    ASSERT_EQUAL(string("replica_id"), scheduled.force->getGlobalParameterName(0));

    for (int replica : {0, 1, 2, 3, 1, 0}) {
        scheduled.context->setParameter("replica_id", static_cast<double>(replica));
        legacy.setLegacyReplica(replica);
        State sSched = scheduled.context->getState(State::Energy | State::Forces);
        State sLegacy = legacy.context->getState(State::Energy | State::Forces);
        ASSERT_EQUAL_TOL(sLegacy.getPotentialEnergy(), sSched.getPotentialEnergy(), 1e-6);
        for (size_t i = 0; i < 2; ++i)
            ASSERT_EQUAL_VEC(sLegacy.getForces()[i], sSched.getForces()[i], 1e-6);
    }

    // Verify updateParametersInContext keeps scheduled evaluation consistent.
    scheduled.context->setParameter("replica_id", 0.0);
    scheduled.force->setParticleParameters(0, 0.3, 0.3, 0.5, 0.0, 0.3, 0.0, true, false);
    scheduled.force->updateParametersInContext(*scheduled.context);
    const double expected = ONE_4PI_EPS0 * (-0.06) / 0.45
        + 4.0 * 0.5 * (pow(0.3 / 0.45, 12) - pow(0.3 / 0.45, 6));
    ASSERT_EQUAL_TOL(expected, scheduled.energy(), 1e-6);
}

void testReferenceInvalidReplicaIdAndRecovery() {
    ScheduleFixture legacy(false);
    vector<double> expectedEnergies(4);
    for (int r = 0; r < 4; ++r) {
        legacy.setLegacyReplica(r);
        expectedEnergies[r] = legacy.energy();
    }

    const vector<double> invalidIndices = {
        -1.0,
        4.0,
        0.5,
        -0.5,
        1.25,
        2.999999,
        numeric_limits<double>::quiet_NaN(),
        numeric_limits<double>::infinity(),
        -numeric_limits<double>::infinity(),
    };

    // Case 1: Recovery after a prior valid evaluation (both different and original indices).
    ScheduleFixture scheduled(true);
    ASSERT_EQUAL_TOL(expectedEnergies[0], scheduled.energy(), 1e-6);
    for (double bad : invalidIndices) {
        assertInvalidReplicaThrows(scheduled, bad);
        scheduled.context->setParameter("replica_id", 2.0);
        ASSERT_EQUAL_TOL(expectedEnergies[2], scheduled.energy(), 1e-6);
        scheduled.context->setParameter("replica_id", 0.0);
        ASSERT_EQUAL_TOL(expectedEnergies[0], scheduled.energy(), 1e-6);
    }

    // Case 2: Recovery on a fresh Context whose very first evaluation throws.
    for (double bad : {0.5, numeric_limits<double>::infinity(), -numeric_limits<double>::infinity()}) {
        ScheduleFixture fresh(true);
        assertInvalidReplicaThrows(fresh, bad);
        fresh.context->setParameter("replica_id", 0.0);
        ASSERT_EQUAL_TOL(expectedEnergies[0], fresh.energy(), 1e-6);
        fresh.context->setParameter("replica_id", 2.0);
        ASSERT_EQUAL_TOL(expectedEnergies[2], fresh.energy(), 1e-6);
    }
}

} // namespace

void runPlatformTests() {
    testReferenceLambdaSchedules();
    testReferenceInvalidReplicaIdAndRecovery();
}
