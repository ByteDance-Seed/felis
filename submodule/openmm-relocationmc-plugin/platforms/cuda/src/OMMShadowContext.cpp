// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: CC-BY-NC-4.0

#include "OMMShadowContext.h"
#include "PerturbNonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/State.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/serialization/SerializationProxy.h"
#include "openmm/serialization/XmlSerializer.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <iostream>
#include <map>
#include <mutex>
#include <set>

using namespace OpenMM;
using namespace OpenMM::RelocationMCPlugin;
using namespace PerturbNonbondedPlugin;

namespace {
// These do not contribute to the configurational energy and must not run in
// the query-only Context. In particular, do not require NV integration kernels
// or let a copied barostat modify the shadow box independently.
bool isStateUpdater(const Force& force) {
    const std::string type = SerializationProxy::getProxy(typeid(force)).getTypeName();
    static const std::set<std::string> types = {"CMMotionRemover", "AndersenThermostat",
        "MonteCarloBarostat", "MonteCarloAnisotropicBarostat", "MonteCarloMembraneBarostat",
        "MonteCarloFlexibleBarostat", "NvMonteCarloBarostat"};
    return types.count(type) != 0;
}
bool finite(const Vec3& x) {
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}
}

OMMShadowContext::OMMShadowContext(ContextImpl& parent, const RelocationMC& owner,
        PerturbNonbondedForceImpl& parentNonbonded) : parentNonbonded(parentNonbonded),
        parameterUpdateVersion(parentNonbonded.getParameterUpdateVersion()), relocation(nullptr) {
    if (parentNonbonded.getOwner().getBackend() != PerturbNonbondedForce::CuPO)
        throw OpenMMException("RelocationMC useOMMShadowContext requires a CuPO parent backend.");
    int numRmc = 0;
    for (int f = 0; f < parent.getSystem().getNumForces(); ++f)
        if (dynamic_cast<const RelocationMC*>(&parent.getSystem().getForce(f))) ++numRmc;
    if (numRmc != 1)
        throw OpenMMException("RelocationMC shadow mode requires exactly one RelocationMC force.");

    system.reset(XmlSerializer::clone<System>(parent.getSystem()));
    for (int f = system->getNumForces()-1; f >= 0; --f) {
        Force& force = system->getForce(f);
        if (auto* rmc = dynamic_cast<RelocationMC*>(&force)) {
            relocation = rmc;
            rmc->setUseOMMShadowContext(false); // no recursive shadow
            rmc->setExchangeFrequency(0);       // explicit attempts only
            rmc->setVerbose(false);             // parent owns logging
            rmc->setLogFileName("");
        }
        else if (auto* perturb = dynamic_cast<PerturbNonbondedForce*>(&force))
            perturb->setBackend(PerturbNonbondedForce::OMM);
        else if (isStateUpdater(force))
            system->removeForce(f);
    }
    integrator.reset(new VerletIntegrator(0.001)); // never stepped
    Platform& platform = parent.getOwner().getPlatform();
    std::map<std::string, std::string> properties;
    const auto& names = platform.getPropertyNames();
    for (const std::string& name : {"DeviceIndex", "Precision", "UseBlockingSync",
            "DeterministicForces", "DisablePmeStream", "TempDirectory"})
        if (std::find(names.begin(), names.end(), name) != names.end())
            properties[name] = platform.getPropertyValue(parent.getOwner(), name);
    if (std::find(names.begin(), names.end(), "UseCpuPme") != names.end())
        properties["UseCpuPme"] = "false"; // RMC queries require a GPU PME grid
    context.reset(new Context(*system, *integrator, platform, properties));
    static std::once_flag warningOnce;
    std::call_once(warningOnce, []() {
        std::cerr << "RelocationMC: OMM shadow Context enabled; acceptanceBackend=OMM "
                  << "cupoAcceptanceCorrection=0. This uncorrected mixed-Hamiltonian mode "
                  << "does not guarantee the CuPO equilibrium distribution.\n";
    });
}

ExchangeResult OMMShadowContext::attempt(ContextImpl& parent, std::stringstream& log) {
    // Global lambda/temperature changes are synchronized below. Non-global
    // physical parameter edits need rebuilding both Contexts, never stale PME.
    if (parentNonbonded.getParameterUpdateVersion() != parameterUpdateVersion)
        throw OpenMMException("RelocationMC OMM shadow: non-global Perturb parameters changed; "
                "reinitialize the parent Context to rebuild its shadow. Context lambda parameters are supported.");
    const auto downloadStart = std::chrono::steady_clock::now();
    parent.getPositions(positionsBuffer);
    parent.getVelocities(velocitiesBuffer);
    Vec3 box[3];
    parent.getPeriodicBoxVectors(box[0], box[1], box[2]);
    const auto downloadEnd = std::chrono::steady_clock::now();
    context->setPeriodicBoxVectors(box[0], box[1], box[2]);
    context->setPositions(positionsBuffer);
    context->setVelocities(velocitiesBuffer);
    context->setTime(parent.getTime());
    context->setStepCount(parent.getOwner().getStepCount());
    // Sync every global used by the shadow, not just replica_id. This includes
    // torsionLambda/reslam and external restraint parameters in HREMD.
    const auto& parentParameters = parent.getParameters();
    for (const auto& parameter : context->getParameters()) {
        const auto current = parentParameters.find(parameter.first);
        if (current == parentParameters.end())
            throw OpenMMException("RelocationMC shadow global parameter missing from parent: "+parameter.first);
        context->setParameter(parameter.first, current->second);
    }
    const auto uploadEnd = std::chrono::steady_clock::now();
    // This existing call refreshes OMM direct/neighbor and PME structures before
    // any candidate query, and commits ONLY to the shadow on OMM acceptance.
    // No main-Context energy evaluation or second acceptance test occurs here.
    ExchangeResult result = relocation->attemptExchange(*context);
    result.usedOMMShadowContext = true;
    result.stateDownloadSeconds = std::chrono::duration<double>(downloadEnd-downloadStart).count();
    result.stateUploadSeconds = std::chrono::duration<double>(uploadEnd-downloadEnd).count();
    result.shadowInnerWallSeconds = result.totalWallSeconds; // outer replaces only total

    if (!result.accepted)
        return result; // do not touch parent positions, velocities or caches

    const auto commitStart = std::chrono::steady_clock::now();
    const State accepted = context->getState(State::Positions | State::Velocities);
    const auto& x = accepted.getPositions();
    const auto& v = accepted.getVelocities();
    if (x.size() != positionsBuffer.size() || v.size() != velocitiesBuffer.size() || result.movedAtomIndices.empty())
        throw OpenMMException("RelocationMC shadow returned inconsistent accepted state dimensions.");
    std::set<int> seen;
    for (int atom : result.movedAtomIndices) {
        if (atom < 0 || atom >= (int)positionsBuffer.size() || !seen.insert(atom).second ||
                !finite(x[atom]) || !finite(v[atom]))
            throw OpenMMException("RelocationMC shadow returned invalid moved atom data.");
        positionsBuffer[atom] = x[atom];
        velocitiesBuffer[atom] = v[atom];
    }
    // Use only moved atoms from the shadow: never overwrite unaffected parent
    // atoms with an independently rounded/reordered representation.
    // Public setters notify force/integrator caches. A platform failure is
    // propagated, never disguised as a rejected MC move after partial mutation.
    parent.setPositions(positionsBuffer);
    parent.setVelocities(velocitiesBuffer);
    result.parentCommitSeconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now()-commitStart).count();
    log << "acceptedByOMMShadow=1 cupoAcceptanceCorrection=0 movedAtoms="
        << result.movedAtomIndices.size() << '\n';
    return result;
}

void OMMShadowContext::update(const RelocationMC& owner) {
    if (!owner.getUseOMMShadowContext())
        throw OpenMMException("RelocationMC shadow mode changes require Context reinitialization.");
    // RelocationMC owns only value data; preserve the same Force address and
    // kernel/RNG state. Existing copyParametersToContext validates topology and
    // only resets RNG if the user explicitly changes the seed.
    const RelocationMC previous = *relocation;
    *relocation = owner;
    relocation->setUseOMMShadowContext(false);
    relocation->setExchangeFrequency(0);
    relocation->setVerbose(false);
    relocation->setLogFileName("");
    try { relocation->updateParametersInContext(*context); }
    catch (...) { *relocation = previous; throw; }
}
