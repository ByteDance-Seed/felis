// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "CupoChargePreparer.h"
#include "openmm/OpenMMException.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace OpenMM;
using namespace PerturbNonbondedPlugin;
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw OpenMMException(std::string("PerturbNonbondedForce GPU charge preparation: ")+cudaGetErrorString(status));
}
// Only parameter preparation, not a replacement nonbonded implementation.
// Explicit FP64 operations reproduce host interpolation followed by FP32 storage.
// The sums use those STORED FP32 values, matching CuPO's live input weights.
const char* source = R"CUDA(
extern "C" __global__ void computePerturbCharges(int n, const double* endpoints,
        double lambdaA, double lambdaB, double lambdaC, double rest2,
        float* charges, double* partial, int* invalid) {
    double sumQ = 0.0, sumQ2 = 0.0;
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) {
        double qa = endpoints[4*i], qb = endpoints[4*i+1];
        double qc = endpoints[4*i+2] != 0.0 ? 0.0 : __dmul_rn(0.5, __dadd_rn(qa, qb));
        double scale = endpoints[4*i+3] != 0.0 ? rest2 : 1.0;
        double q = __dmul_rn(__dsqrt_rn(scale), __dadd_rn(
            __dadd_rn(__dmul_rn(lambdaA, qa), __dmul_rn(lambdaB, qb)), __dmul_rn(lambdaC, qc)));
        float stored = 0.0f;
        if (!isfinite(q) || fabs(q) > 3.40282346638528859811704183484516925440e38)
            atomicExch(invalid, 1);
        else
            stored = __double2float_rn(q);
        // Invalid outputs stay finite until the host rejects this update. Never
        // submit nonfinite device-column inputs to the expression runtime.
        charges[i] = stored;
        double physical = (double) stored;
        sumQ = __dadd_rn(sumQ, physical);
        sumQ2 = __dadd_rn(sumQ2, __dmul_rn(physical, physical));
    }
    __shared__ double a[128], b[128];
    a[threadIdx.x] = sumQ; b[threadIdx.x] = sumQ2;
    __syncthreads();
    for (int offset = 64; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            a[threadIdx.x] = __dadd_rn(a[threadIdx.x], a[threadIdx.x+offset]);
            b[threadIdx.x] = __dadd_rn(b[threadIdx.x], b[threadIdx.x+offset]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { partial[2*blockIdx.x] = a[0]; partial[2*blockIdx.x+1] = b[0]; }
}
extern "C" __global__ void reducePerturbChargeSums(int blocks, const double* partial, double* sums) {
    double sumQ = 0.0, sumQ2 = 0.0;
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        sumQ = __dadd_rn(sumQ, partial[2*i]);
        sumQ2 = __dadd_rn(sumQ2, partial[2*i+1]);
    }
    __shared__ double a[128], b[128];
    a[threadIdx.x] = sumQ; b[threadIdx.x] = sumQ2;
    __syncthreads();
    for (int offset = 64; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            a[threadIdx.x] = __dadd_rn(a[threadIdx.x], a[threadIdx.x+offset]);
            b[threadIdx.x] = __dadd_rn(b[threadIdx.x], b[threadIdx.x+offset]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { sums[0] = a[0]; sums[1] = b[0]; }
}
)CUDA";
}

CupoChargePreparer::CupoChargePreparer(CudaContext& context, int particleCount) : cu(context),
        count(particleCount), blocks(std::min((particleCount+127)/128, context.getNumThreadBlocks())),
        endpoints(cu, count, 4*sizeof(double), "cupoChargeEndpoints"),
        charges(cu, count, sizeof(float), "cupoEffectiveCharges"),
        partialSums(cu, 2*blocks, sizeof(double), "cupoChargePartials"),
        sums(cu, 2, sizeof(double), "cupoChargeSums"),
        invalid(cu, 1, sizeof(int), "cupoInvalidCharge") {
    const char* setting = std::getenv("PERTURB_CUPO_GRAPH_TRACE");
    trace = setting && std::string(setting) == "1";
    // createModule returns a fresh loaded module (its disk PTX cache is separate).
    // Own/unload it explicitly, including failed construction. These kernels are
    // never captured; Impl drains the owning stream before destroying this object.
    module = cu.createModule(source, "--fmad=false");
    try {
        prepareKernel = cu.getKernel(module, "computePerturbCharges");
        reduceKernel = cu.getKernel(module, "reducePerturbChargeSums");
    } catch (...) {
        cuModuleUnload(module);
        throw;
    }
}
CupoChargePreparer::~CupoChargePreparer() {
    if (module) cuModuleUnload(module); // owning context selected and stream already drained
    if (trace)
        std::fprintf(stderr, "PERTURB_CUPO_CHARGES {\"event\":\"summary\",\"endpoint_uploads\":%llu,\"charge_updates\":%llu,\"charge_h2d_bytes\":0,\"sums_downloads\":%llu}\n",
                     endpointUploads, chargeUpdates, sumsDownloads);
}
void CupoChargePreparer::uploadEndpoints(const std::vector<CupoPerturb::Particle>& particles,
                                       const std::vector<int>& order) {
    CupoPerturb::require(int(particles.size()) == count && int(order.size()) >= count, "GPU charge input size mismatch");
    hostEndpoints.resize(count);
    for (int i = 0; i < count; ++i) {
        CupoPerturb::require(order[i] >= 0 && order[i] < count, "invalid charge input permutation");
        const auto& p = particles[order[i]];
        hostEndpoints[i] = {{p.qA, p.qB, p.dummy ? 1.0 : 0.0, p.rest2 ? 1.0 : 0.0}};
    }
    endpoints.upload(hostEndpoints);
    ++endpointUploads;
}
void CupoChargePreparer::compute(const CupoPerturb::Lambdas& l) {
    CupoPerturb::validate(l);
    auto stream = reinterpret_cast<cudaStream_t>(cu.getCurrentStream());
    check(cudaMemsetAsync(reinterpret_cast<void*>(invalid.getDevicePointer()), 0, sizeof(int), stream));
    double la=l[0], lb=l[1], lc=l[2], rest2=l[5];
    void* args[] = {&count, &endpoints.getDevicePointer(), &la, &lb, &lc, &rest2,
                   &charges.getDevicePointer(), &partialSums.getDevicePointer(), &invalid.getDevicePointer()};
    cu.executeKernel(prepareKernel, args, blocks*128, 128);
    void* sumArgs[] = {&blocks, &partialSums.getDevicePointer(), &sums.getDevicePointer()};
    cu.executeKernel(reduceKernel, sumArgs, 128, 128);
    ++chargeUpdates;
}
void CupoChargePreparer::downloadStatusAsync(int* destination) {
    check(cudaMemcpyAsync(destination, reinterpret_cast<void*>(invalid.getDevicePointer()), sizeof(int),
                          cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(cu.getCurrentStream())));
}
void CupoChargePreparer::downloadSumsAsync(double* destination) {
    check(cudaMemcpyAsync(destination, reinterpret_cast<void*>(sums.getDevicePointer()), 2*sizeof(double),
                          cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(cu.getCurrentStream())));
    ++sumsDownloads;
}
