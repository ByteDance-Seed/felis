// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

// GPU-owned effective charges, shared with CuPO without a host charge upload.
#ifndef PERTURB_CUPO_CHARGE_PREPARER_H_
#define PERTURB_CUPO_CHARGE_PREPARER_H_
#include "CupoPerturbModel.h"
#include "openmm/cuda/CudaArray.h"
#include "openmm/cuda/CudaContext.h"
#include <array>
#include <vector>

namespace PerturbNonbondedPlugin {
class CupoChargePreparer {
public:
    CupoChargePreparer(OpenMM::CudaContext& context, int particleCount);
    ~CupoChargePreparer();
    CupoChargePreparer(const CupoChargePreparer&) = delete;
    CupoChargePreparer& operator=(const CupoChargePreparer&) = delete;
    // Only endpoint/flag edits or OpenMM reorders require this H2D upload.
    void uploadEndpoints(const std::vector<CupoPerturb::Particle>& particles,
                         const std::vector<int>& gpuToLogical);
    // Four scalar kernel arguments; no host array of effective charges exists.
    void compute(const CupoPerturb::Lambdas& lambda);
    OpenMM::CudaArray& getCharges() { return charges; }
    // Caller keeps destinations alive and synchronizes the owning stream.
    void downloadStatusAsync(int* destination);
    void downloadSumsAsync(double* destination);
private:
    OpenMM::CudaContext& cu;
    int count, blocks;
    OpenMM::CudaArray endpoints, charges, partialSums, sums, invalid;
    CUmodule module = nullptr;
    CUfunction prepareKernel, reduceKernel;
    std::vector<std::array<double, 4>> hostEndpoints;
    bool trace;
    unsigned long long endpointUploads = 0, chargeUpdates = 0, sumsDownloads = 0;
};
}
#endif
