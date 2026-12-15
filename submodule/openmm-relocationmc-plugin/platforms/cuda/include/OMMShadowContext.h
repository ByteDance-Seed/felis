// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: CC-BY-NC-4.0

#ifndef OPENMM_RMC_OMM_SHADOW_CONTEXT_H_
#define OPENMM_RMC_OMM_SHADOW_CONTEXT_H_

#include "RelocationMC.h"
#include "internal/PerturbNonbondedForceImpl.h"
#include "openmm/Context.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/Vec3.h"
#include <memory>
#include <sstream>
#include <vector>

namespace OpenMM {
namespace RelocationMCPlugin {

/** Persistent query-only Context. No MD steps and no CuPO acceptance correction.
 * Host transfer deliberately uses original particle order via the public APIs;
 * the two CUDA Contexts must never share raw reordered posq/charge pointers.
 */
class OMMShadowContext {
public:
    OMMShadowContext(ContextImpl& parent, const RelocationMC& owner,
            PerturbNonbondedPlugin::PerturbNonbondedForceImpl& parentNonbonded);
    ExchangeResult attempt(ContextImpl& parent, std::stringstream& log);
    void update(const RelocationMC& owner);
private:
    PerturbNonbondedPlugin::PerturbNonbondedForceImpl& parentNonbonded;
    size_t parameterUpdateVersion;
    std::unique_ptr<System> system;
    std::unique_ptr<VerletIntegrator> integrator;
    std::unique_ptr<Context> context; // destroyed before integrator and System
    RelocationMC* relocation;
    std::vector<Vec3> positionsBuffer;
    std::vector<Vec3> velocitiesBuffer;
};

} // namespace RelocationMCPlugin
} // namespace OpenMM
#endif
