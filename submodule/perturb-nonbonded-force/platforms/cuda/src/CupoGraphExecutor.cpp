// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "CupoGraphExecutor.h"
#include "openmm/OpenMMException.h"
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace PerturbNonbondedPlugin;

namespace {
void cudaCheck(cudaError_t status) {
    if (status != cudaSuccess)
        throw OpenMM::OpenMMException(std::string("PerturbNonbondedForce graph CUDA: ")+cudaGetErrorString(status));
}
void cupoCheck(cupo_status status) {
    if (status != CUPO_SUCCESS)
        throw OpenMM::OpenMMException(std::string("PerturbNonbondedForce graph CuPO: ")+cupo_last_error());
}
bool flag(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    if (std::string(value) == "0") return false;
    if (std::string(value) == "1") return true;
    throw OpenMM::OpenMMException(std::string(name)+" must be 0 or 1");
}
}

bool CupoGraphExecutor::Inputs::operator==(const Inputs& b) const {
    return cells == b.cells && direct == b.direct && reciprocal == b.reciprocal &&
        box == b.box && positions == b.positions && particles == b.particles &&
        particleStride == b.particleStride && energy == b.energy && forces == b.forces &&
        paddedAtoms == b.paddedAtoms;
}

CupoGraphExecutor::CupoGraphExecutor() : enabled(flag("PERTURB_CUPO_CUDA_GRAPH", true)),
        trace(flag("PERTURB_CUPO_GRAPH_TRACE", false)) {
    overlapRequested = flag("PERTURB_CUPO_BONDED_OVERLAP", true);
    log("configure");
}

void CupoGraphExecutor::allowDeferredJoin(bool compatible) {
    deferredJoin = overlapRequested && compatible;
    if (trace)
        std::fprintf(stderr, "PERTURB_CUPO_OVERLAP {\"compatible\":%s,\"requested\":%s,\"enabled\":%s}\n",
                     compatible ? "true" : "false", overlapRequested ? "true" : "false",
                     enabled && deferredJoin ? "true" : "false");
}

void CupoGraphExecutor::log(const char* event, int key, const char* reason) const {
    if (trace)
        std::fprintf(stderr, "PERTURB_CUPO_GRAPH {\"event\":\"%s\",\"executor\":\"%p\",\"enabled\":%s,\"key\":%d,\"reason\":\"%s\",\"captures\":%llu,\"replays\":%llu,\"eager\":%llu,\"invalidations\":%llu}\n",
                     event, static_cast<const void*>(this), enabled ? "true" : "false", key, reason,
                     captures, replays, eager, invalidations);
}

void CupoGraphExecutor::initializeStreams() {
    if (ready) return;
    // Null-initialized handles make partial initialization safe to destroy. A
    // failure poisons the owning force instance; initialization is never retried.
    cudaCheck(cudaStreamCreateWithFlags(&origin, cudaStreamNonBlocking));
    cudaCheck(cudaStreamCreateWithFlags(&directStream, cudaStreamNonBlocking));
    cudaCheck(cudaStreamCreateWithFlags(&reciprocalStream, cudaStreamNonBlocking));
    for (auto* event : {&incoming, &outgoing, &fork, &cellsReady, &directDone, &reciprocalDone})
        cudaCheck(cudaEventCreateWithFlags(event, cudaEventDisableTiming));
    ready = true;
}

void CupoGraphExecutor::drain() noexcept {
    for (auto stream : {origin, directStream, reciprocalStream})
        if (stream) cudaStreamSynchronize(stream);
}
void CupoGraphExecutor::clear() noexcept {
    for (auto& slot : slots) {
        if (slot.exec) cudaGraphExecDestroy(slot.exec);
        if (slot.graph) cudaGraphDestroy(slot.graph);
        slot = Slot{};
    }
}
CupoGraphExecutor::~CupoGraphExecutor() {
    drain();
    clear();
    log("summary");
    for (auto event : {incoming, outgoing, fork, cellsReady, directDone, reciprocalDone})
        if (event) cudaEventDestroy(event);
    for (auto stream : {origin, directStream, reciprocalStream})
        if (stream) cudaStreamDestroy(stream);
}
void CupoGraphExecutor::invalidate(const char* reason) {
    // Unlike destructor cleanup, runtime synchronization errors must surface.
    for (auto stream : {origin, directStream, reciprocalStream})
        if (stream) cudaCheck(cudaStreamSynchronize(stream));
    bool populated = false;
    for (const auto& slot : slots) populated = populated || slot.exec != nullptr;
    clear();
    if (populated) { ++invalidations; log("invalidate", -1, reason); }
}

void CupoGraphExecutor::dispatch(const Inputs& in, bool forces, bool energy,
                                 bool direct, bool reciprocal) {
    // Fork only the enabled branches. All readers follow the cell build; both
    // force producers add atomically to OpenMM's fixed64 buffer. The caller's
    // autoclear precedes incoming, and outgoing joins BOTH producers.
    cudaCheck(cudaEventRecord(fork, origin));
    if (direct) {
        cudaCheck(cudaStreamWaitEvent(directStream, fork, 0));
        cupoCheck(cupo_dspace_prepare(in.direct, energy, forces, directStream));
    }
    cupoCheck(cupo_cell_list_execute(in.cells, in.box, in.positions, 4,
                                    in.particles, in.particleStride, origin));
    cudaCheck(cudaEventRecord(cellsReady, origin));
    if (reciprocal) {
        cudaCheck(cudaStreamWaitEvent(reciprocalStream, cellsReady, 0));
        cupoCheck(cupo_kspace_execute(in.reciprocal, in.box, energy ? in.energy+1 : nullptr,
                                     forces ? in.forces : nullptr, in.paddedAtoms, reciprocalStream));
        cudaCheck(cudaEventRecord(reciprocalDone, reciprocalStream));
    }
    if (direct) {
        cudaCheck(cudaStreamWaitEvent(directStream, cellsReady, 0));
        cupoCheck(cupo_dspace_execute(in.direct, in.box, energy, forces, directStream));
        cupoCheck(cupo_dspace_finish(in.direct, energy ? in.energy : nullptr,
                                    forces ? in.forces : nullptr, in.paddedAtoms, 1.0f, directStream));
        cudaCheck(cudaEventRecord(directDone, directStream));
        cudaCheck(cudaStreamWaitEvent(origin, directDone, 0));
    }
    if (reciprocal) cudaCheck(cudaStreamWaitEvent(origin, reciprocalDone, 0));
}

void CupoGraphExecutor::execute(const Inputs& in, bool forces, bool energy,
                               bool direct, bool reciprocal, cudaStream_t caller) {
    finishPending(caller);
    if ((!direct && !reciprocal) || (!forces && !energy)) return;
    // This component owns capture. An enclosing capture would skip host lambda /
    // box preparation during replay, so do not silently accept one.
    if (caller) {
        cudaStreamCaptureStatus status;
        cudaCheck(cudaStreamIsCapturing(caller, &status));
        if (status != cudaStreamCaptureStatusNone)
            throw OpenMM::OpenMMException("PerturbNonbondedForce does not support enclosing CUDA graph capture");
    }
    if (!enabled) {
        // The diagnostic off path is the original sequential execution, not a
        // different numerical approximation or a legacy PME fallback.
        if (direct) cupoCheck(cupo_dspace_prepare(in.direct, energy, forces, caller));
        cupoCheck(cupo_cell_list_execute(in.cells, in.box, in.positions, 4, in.particles, in.particleStride, caller));
        if (direct) {
            cupoCheck(cupo_dspace_execute(in.direct, in.box, energy, forces, caller));
            cupoCheck(cupo_dspace_finish(in.direct, energy ? in.energy : nullptr,
                                        forces ? in.forces : nullptr, in.paddedAtoms, 1.0f, caller));
        }
        if (reciprocal)
            cupoCheck(cupo_kspace_execute(in.reciprocal, in.box, energy ? in.energy+1 : nullptr,
                                         forces ? in.forces : nullptr, in.paddedAtoms, caller));
        ++eager;
        return;
    }
    initializeStreams();
    if (haveInputs && !(in == previous)) {
        cudaCheck(cudaStreamSynchronize(caller));
        invalidate("storage");
    }
    previous = in;
    haveInputs = true;
    const int key = (forces ? 1 : 0) | (energy ? 2 : 0) | (direct ? 4 : 0) | (reciprocal ? 8 : 0);
    auto& slot = slots[key];
    // Use a private capturable stream even if OpenMM supplied the default stream.
    cudaCheck(cudaEventRecord(incoming, caller));
    cudaCheck(cudaStreamWaitEvent(origin, incoming, 0));
    if (slot.exec) {
        cudaCheck(cudaGraphLaunch(slot.exec, origin));
        ++replays;
    } else if (warmup >= 50 && slot.seen >= 2) {
        cudaCheck(cudaStreamBeginCapture(origin, cudaStreamCaptureModeThreadLocal));
        bool capturing = true;
        try {
            dispatch(in, forces, energy, direct, reciprocal);
            cudaGraph_t captured = nullptr;
            const auto status = cudaStreamEndCapture(origin, &captured);
            capturing = false;
            slot.graph = captured; // owned even if EndCapture reports failure
            cudaCheck(status);
            if (!slot.graph) throw OpenMM::OpenMMException("PerturbNonbondedForce captured an empty graph handle");
            cudaCheck(cudaGraphInstantiate(&slot.exec, slot.graph, 0));
            cudaCheck(cudaGraphLaunch(slot.exec, origin));
            ++captures;
            log("capture", key);
        } catch (...) {
            // End an invalid/unjoined capture too. Never continue eagerly after
            // partially submitted/captured work: the force's failed flag remains
            // set and the Context must be reinitialized.
            if (capturing) {
                cudaGraph_t abandoned = nullptr;
                cudaStreamEndCapture(origin, &abandoned);
                if (abandoned) cudaGraphDestroy(abandoned);
            }
            log("error", key);
            throw;
        }
    } else {
        dispatch(in, forces, energy, direct, reciprocal);
        if (warmup < 50) ++warmup;
        ++slot.seen;
        ++eager;
    }
    cudaCheck(cudaEventRecord(outgoing, origin));
    pending = true;
    if (energy || !deferredJoin) finishPending(caller);
}

void CupoGraphExecutor::finishPending(cudaStream_t caller) {
    if (poisoned) throw OpenMM::OpenMMException("CuPO deferred force join failed; reinitialize Context");
    if (!pending) return;
    try {
        cudaCheck(cudaStreamWaitEvent(caller, outgoing, 0));
        pending = false;
    } catch (...) { poisoned = true; throw; }
}
