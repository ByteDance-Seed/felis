// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

// Internal per-Context CuPO execution policy. No public Force/API dependency.
#ifndef PERTURB_CUPO_GRAPH_EXECUTOR_H_
#define PERTURB_CUPO_GRAPH_EXECUTOR_H_

#include "cupo/cell_list.h"
#include "cupo/dspace.h"
#include "cupo/kspace.h"
#include <cuda_runtime.h>
#include <array>

namespace PerturbNonbondedPlugin {

class CupoGraphExecutor {
public:
    struct Inputs {
        cupo_cell_list_handle cells;
        cupo_dspace_handle direct;
        cupo_kspace_handle reciprocal;
        float* box;
        const float* positions;
        const void* particles;
        unsigned long long particleStride;
        double* energy; // two slots: direct, reciprocal
        unsigned long long* forces; // OpenMM fixed64 accumulator
        int paddedAtoms;
        bool operator==(const Inputs& other) const;
    };
    // Reads PERTURB_CUPO_CUDA_GRAPH (default 1) and PERTURB_CUPO_GRAPH_TRACE (0).
    // Construction does no CUDA work. All methods/destruction require the owning
    // CUDA context current. Workspaces and their storage must outlive this object.
    CupoGraphExecutor();
    ~CupoGraphExecutor();
    CupoGraphExecutor(const CupoGraphExecutor&) = delete;
    CupoGraphExecutor& operator=(const CupoGraphExecutor&) = delete;

    // Energy/eager calls enqueue completion on callerStream. Compatible graph
    // force-only calls may defer that join to the registered force-post hook.
    // Caller owns host parameter/box updates, correction scalars and energy reads.
    void execute(const Inputs& inputs, bool forces, bool energy, bool direct,
                 bool reciprocal, cudaStream_t callerStream);
    // Caller drains prior work before mutating captured inputs. Invalidation also
    // drains internal streams; it never leaves graphs referencing freed modules.
    void invalidate(const char* reason);
    void finishPending(cudaStream_t caller);
    void allowDeferredJoin(bool compatible);

private:
    struct Slot { cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr; int seen = 0; };
    std::array<Slot, 16> slots{};
    bool enabled, trace, ready = false, haveInputs = false;
    bool pending = false, poisoned = false;
    bool overlapRequested = false, deferredJoin = false;
    Inputs previous{};
    cudaStream_t origin = nullptr, directStream = nullptr, reciprocalStream = nullptr;
    cudaEvent_t incoming = nullptr, outgoing = nullptr, fork = nullptr;
    cudaEvent_t cellsReady = nullptr, directDone = nullptr, reciprocalDone = nullptr;
    unsigned long long captures = 0, replays = 0, eager = 0, invalidations = 0;
    int warmup = 0;
    void initializeStreams();
    void drain() noexcept;
    void clear() noexcept;
    void dispatch(const Inputs&, bool forces, bool energy, bool direct, bool reciprocal);
    void log(const char* event, int key = -1, const char* reason = "") const;
};

} // namespace PerturbNonbondedPlugin
#endif
