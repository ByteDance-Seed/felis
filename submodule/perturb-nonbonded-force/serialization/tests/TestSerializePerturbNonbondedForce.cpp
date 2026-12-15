/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2010-2021 Stanford University and the Authors.      *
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

#include "openmm/internal/AssertionUtilities.h"
#include "PerturbNonbondedForce.h"
#include "openmm/serialization/XmlSerializer.h"
#include <iostream>
#include <sstream>

using namespace OpenMM;
using namespace std;
using namespace PerturbNonbondedPlugin;

extern "C" void registerPerturbNonbondedSerializationProxies();

void testSerialization(bool cache, PerturbNonbondedForce::Backend backend) {
    // Create a Force.

    PerturbNonbondedForce force;
    force.setBackend(backend);
    force.setForceGroup(3);
    force.setName("custom name");
    force.setNonbondedMethod(PerturbNonbondedForce::CutoffPeriodic);
    force.setSwitchingDistance(1.5);
    force.setUseSwitchingFunction(false);
    force.setCutoffDistance(2.0);
    force.setEwaldErrorTolerance(1e-3);
    force.setReactionFieldDielectric(50.0);
    force.setUseDispersionCorrection(false);
    force.setExceptionsUsePeriodicBoundaryConditions(true);
    force.setIncludeDirectSpace(false);
    force.setIncludeLJ(false);
    force.setDirectSpaceForceGroup(5);
    force.setLJForceGroup(6);
    force.setSoftcoreAlpha(0.7);
    force.enableEnergyConstantCache(cache);
    if (cache) {
        force.addGlobalParameter("replica_id", 0);
        force.setLambdaSchedules({1, 0.2}, {0, 0.3}, {0, 0.5}, {1, 0.7}, {0, 0.4}, {1, 0.6});
    }
    double alpha = 0.5;
    int nx = 3, ny = 5, nz = 7;
    force.setPMEParameters(alpha, nx, ny, nz);
    double dalpha = 0.8;
    int dnx = 4, dny = 6, dnz = 7;
    force.setLJPMEParameters(dalpha, dnx, dny, dnz);
    force.addParticle(1, 0.1, 0.01, 1.0, 0.1, 0.01, false, false);
    force.addParticle(0.5, 0.2, 0.02, 0.5, 0.2, 0.02, false, false);
    force.addParticle(-0.5, 0.3, 0.03, -0.5, 0.3, 0.03, false, false);
    force.addException(0, 1, 0.0, 0.5, 0.0);
    force.addException(1, 2, 0.0, 0.4, 0.0);
    force.addGlobalParameter("scale1", 1.0);
    force.addGlobalParameter("scale2", 2.0);
    force.addGlobalParameter("lambdaA_charge", 1.0);
    force.addGlobalParameter("lambdaB_charge", 0.0);
    force.addGlobalParameter("lambdaC_charge", 0.0);
    force.addGlobalParameter("rest2_scale", 1.0);
    force.addGlobalParameter("lambdaA_vdw", 1.0);
    force.addGlobalParameter("lambdaB_vdw", 0.0);

    // Serialize and then deserialize it.

    stringstream buffer;
    XmlSerializer::serialize<PerturbNonbondedForce>(&force, "Force", buffer);
    PerturbNonbondedForce* copy = XmlSerializer::deserialize<PerturbNonbondedForce>(buffer);

    // Compare the two forces to see if they are identical.

    PerturbNonbondedForce& force2 = *copy;
    ASSERT_EQUAL(force.getBackend(), force2.getBackend());
    ASSERT_EQUAL(force.getForceGroup(), force2.getForceGroup());
    ASSERT_EQUAL(force.getName(), force2.getName());
    ASSERT_EQUAL(force.getNonbondedMethod(), force2.getNonbondedMethod());
    ASSERT_EQUAL(force.getSwitchingDistance(), force2.getSwitchingDistance());
    ASSERT_EQUAL(force.getUseSwitchingFunction(), force2.getUseSwitchingFunction());
    ASSERT_EQUAL(force.getCutoffDistance(), force2.getCutoffDistance());
    ASSERT_EQUAL(force.getEwaldErrorTolerance(), force2.getEwaldErrorTolerance());
    ASSERT_EQUAL(force.getReactionFieldDielectric(), force2.getReactionFieldDielectric());
    ASSERT_EQUAL(force.getUseDispersionCorrection(), force2.getUseDispersionCorrection());
    ASSERT_EQUAL(force.getExceptionsUsePeriodicBoundaryConditions(), force2.getExceptionsUsePeriodicBoundaryConditions());
    ASSERT_EQUAL(force.getNumParticles(), force2.getNumParticles());
    ASSERT_EQUAL(force.getNumExceptions(), force2.getNumExceptions());
    ASSERT_EQUAL(force.getNumGlobalParameters(), force2.getNumGlobalParameters());
    ASSERT_EQUAL(force.getNumParticleParameterOffsets(), force2.getNumParticleParameterOffsets());
    ASSERT_EQUAL(force.getNumExceptionParameterOffsets(), force2.getNumExceptionParameterOffsets());
    ASSERT_EQUAL(force.getIncludeDirectSpace(), force2.getIncludeDirectSpace());
    ASSERT_EQUAL(force.getIncludeLJ(), force2.getIncludeLJ());
    ASSERT_EQUAL(force.getDirectSpaceForceGroup(), force2.getDirectSpaceForceGroup());
    ASSERT_EQUAL(force.getLJForceGroup(), force2.getLJForceGroup());
    ASSERT_EQUAL(force.getSoftcoreAlpha(), force2.getSoftcoreAlpha());
    ASSERT_EQUAL(force.getEnableEnergyConstantCache(), force2.getEnableEnergyConstantCache());
    ASSERT_EQUAL(force.getNumReplicas(), force2.getNumReplicas());
    if (cache)
        ASSERT_EQUAL(true, force.getLambdaSchedules() == force2.getLambdaSchedules());
    double alpha2;
    int nx2, ny2, nz2;
    force2.getPMEParameters(alpha2, nx2, ny2, nz2);
    ASSERT_EQUAL(alpha, alpha2);
    ASSERT_EQUAL(nx, nx2);
    ASSERT_EQUAL(ny, ny2);
    ASSERT_EQUAL(nz, nz2);    
    double dalpha2;
    int dnx2, dny2, dnz2;
    force2.getLJPMEParameters(dalpha2, dnx2, dny2, dnz2);
    ASSERT_EQUAL(dalpha, dalpha2);
    ASSERT_EQUAL(dnx, dnx2);
    ASSERT_EQUAL(dny, dny2);
    ASSERT_EQUAL(dnz, dnz2);
    for (int i = 0; i < force.getNumGlobalParameters(); i++) {
        ASSERT_EQUAL(force.getGlobalParameterName(i), force2.getGlobalParameterName(i));
        ASSERT_EQUAL(force.getGlobalParameterDefaultValue(i), force2.getGlobalParameterDefaultValue(i));
    }
    for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
        int index1, index2;
        string param1, param2;
        double charge1, sigma1, epsilon1;
        double charge2, sigma2, epsilon2;
        force.getParticleParameterOffset(i, param1, index1, charge1, sigma1, epsilon1);
        force2.getParticleParameterOffset(i, param2, index2, charge2, sigma2, epsilon2);
        ASSERT_EQUAL(index1, index1);
        ASSERT_EQUAL(param1, param2);
        ASSERT_EQUAL(charge1, charge2);
        ASSERT_EQUAL(sigma1, sigma2);
        ASSERT_EQUAL(epsilon1, epsilon2);
    }
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        int index1, index2;
        string param1, param2;
        double charge1, sigma1, epsilon1;
        double charge2, sigma2, epsilon2;
        force.getExceptionParameterOffset(i, param1, index1, charge1, sigma1, epsilon1);
        force2.getExceptionParameterOffset(i, param2, index2, charge2, sigma2, epsilon2);
        ASSERT_EQUAL(index1, index1);
        ASSERT_EQUAL(param1, param2);
        ASSERT_EQUAL(charge1, charge2);
        ASSERT_EQUAL(sigma1, sigma2);
        ASSERT_EQUAL(epsilon1, epsilon2);
    }
    for (int i = 0; i < force.getNumParticles(); i++) {
        double charge1A, sigma1A, epsilon1A, charge1B, sigma1B, epsilon1B;
        double charge2A, sigma2A, epsilon2A, charge2B, sigma2B, epsilon2B;
        bool isDummy_1, isREST2_1;
        bool isDummy_2, isREST2_2;
        force.getParticleParameters(i, charge1A, sigma1A, epsilon1A, charge1B, sigma1B, epsilon1B, isDummy_1, isREST2_1);
        force2.getParticleParameters(i, charge2A, sigma2A, epsilon2A, charge2B, sigma2B, epsilon2B, isDummy_2, isREST2_2);
        ASSERT_EQUAL(charge1A, charge2A);
        ASSERT_EQUAL(sigma1A, sigma2A);
        ASSERT_EQUAL(epsilon1A, epsilon2A);
        ASSERT_EQUAL(charge1B, charge2B);
        ASSERT_EQUAL(sigma1B, sigma2B);
        ASSERT_EQUAL(epsilon1B, epsilon2B);
        ASSERT_EQUAL(isDummy_1, isDummy_2);
        ASSERT_EQUAL(isREST2_1, isREST2_2);
    }
    ASSERT_EQUAL(force.getNumExceptions(), force2.getNumExceptions());
    for (int i = 0; i < force.getNumExceptions(); i++) {
        int a1, a2, b1, b2;
        double charge1, sigma1, epsilon1;
        double charge2, sigma2, epsilon2;
        force.getExceptionParameters(i, a1, b1, charge1, sigma1, epsilon1);
        force2.getExceptionParameters(i, a2, b2, charge2, sigma2, epsilon2);
        ASSERT_EQUAL(a1, a2);
        ASSERT_EQUAL(b1, b2);
        ASSERT_EQUAL(charge1, charge2);
        ASSERT_EQUAL(sigma1, sigma2);
        ASSERT_EQUAL(epsilon1, epsilon2);
    }
    delete copy;
}

void testBackendSerializationCompatibility() {
    ASSERT_EQUAL(PerturbNonbondedForce::OMM, PerturbNonbondedForce::Legacy);
    PerturbNonbondedForce force;
    ASSERT_EQUAL(PerturbNonbondedForce::OMM, force.getBackend());
    bool threw = false;
    try { force.setBackend(static_cast<PerturbNonbondedForce::Backend>(99)); }
    catch (const exception&) { threw = true; }
    ASSERT_EQUAL(true, threw);
    stringstream out;
    XmlSerializer::serialize<PerturbNonbondedForce>(&force, "Force", out);
    const string xml = out.str();
    for (int version : {4, 5, 6}) {
        string old = xml;
        old.replace(old.find("version=\"6\""), 11, "version=\""+to_string(version)+"\"");
        if (version < 6)
            old.erase(old.find(" backend=\"0\""), 12);
        stringstream input(old);
        auto* copy = XmlSerializer::deserialize<PerturbNonbondedForce>(input);
        ASSERT_EQUAL(version == 5 ? PerturbNonbondedForce::CuPO : PerturbNonbondedForce::OMM, copy->getBackend());
        delete copy;
    }
    for (const string replacement : {string(" backend=\"99\""), string("")}) {
        string broken = xml;
        broken.replace(broken.find(" backend=\"0\""), 12, replacement);
        threw = false;
        try {
            stringstream input(broken);
            delete XmlSerializer::deserialize<PerturbNonbondedForce>(input);
        } catch (const exception&) { threw = true; }
        ASSERT_EQUAL(true, threw);
    }
}

int main() {
    try {
        testBackendSerializationCompatibility();
        for (auto backend : {PerturbNonbondedForce::OMM, PerturbNonbondedForce::CuPO}) {
            testSerialization(false, backend);
            testSerialization(true, backend);
        }
    }
    catch(const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
