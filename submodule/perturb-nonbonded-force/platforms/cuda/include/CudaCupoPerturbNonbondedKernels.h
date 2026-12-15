// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef PERTURB_CUDA_CUPO_KERNELS_H_
#define PERTURB_CUDA_CUPO_KERNELS_H_

#include "PerturbNonbondedKernels.h"
#include <memory>
#include "openmm/OpenMMException.h"

namespace OpenMM { class CudaContext; }
namespace PerturbNonbondedPlugin {

/** Full CuPO direct/reciprocal implementation. No legacy OpenMM PME kernels. */
class CudaCalcCupoPerturbNonbondedForceKernel : public CalcPerturbNonbondedForceKernel {
public:
    CudaCalcCupoPerturbNonbondedForceKernel(std::string name, const OpenMM::Platform& platform,
                                         OpenMM::CudaContext& cu);
    ~CudaCalcCupoPerturbNonbondedForceKernel() override;
    void initialize(const OpenMM::System& system, const PerturbNonbondedForce& force) override;
    double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy,
                   bool includeDirect, bool includeReciprocal) override;
    void copyParametersToContext(OpenMM::ContextImpl& context, const PerturbNonbondedForce& force,
                                 int firstParticle, int lastParticle, int firstException, int lastException) override;
    void getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const override;
    void getLJPMEParameters(double& alpha, int& nx, int& ny, int& nz) const override;

    // RelocationMC uses the OMM PME query Hamiltonian, not CuPO.
    void getInteractionEnergyForRealParticlesCuda(ContextImpl& context, int numRealAtoms,
            CudaArrayDevicePointer positions, CudaArrayDevicePointer parameters,
            CudaArrayDevicePointer excludedAtomStarts, CudaArrayDevicePointer excludedAtomCounts,
            CudaArrayDevicePointer excludedAtoms, CudaArrayDevicePointer forces,
            CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getDirectEnergyForCandidateParticlesCuda(ContextImpl& context, int numCandidateAtoms,
            CudaArrayDevicePointer positions, CudaArrayDevicePointer parameters,
            CudaArrayDevicePointer forces, CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getPMEPotentialAtPositionsCuda(ContextImpl& context, int numPositions,
            CudaArrayDevicePointer positions, CudaArrayDevicePointer potentials) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getSymmetricPMEReciprocalAtomicEnergiesCuda(ContextImpl& context,
            CudaArrayDevicePointer energies, CudaArrayDevicePointer sum) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getPMEPotentialFromParticlesCuda(ContextImpl& context, int numSourceParticles,
            CudaArrayDevicePointer sourcePositions, CudaArrayDevicePointer sourceCharges,
            int numQueryPositions, CudaArrayDevicePointer queryPositions,
            CudaArrayDevicePointer queryPotentials) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getPMECandidateSelfEnergiesCuda(ContextImpl& context, int numCandidates,
            int numAtomsPerCandidate, CudaArrayDevicePointer candidatePositions,
            CudaArrayDevicePointer candidateCharges, CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getDirectEnergyForCandidateSubsetCuda(ContextImpl& context, int numCandidateAtoms,
            CudaArrayDevicePointer candidatePositions, CudaArrayDevicePointer candidateParameters,
            int numSourceAtoms, CudaArrayDevicePointer sourceAtomIndices,
            CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getDirectEnergyForRealParticlesPmeCuda(ContextImpl& context, int numRealAtoms,
            CudaArrayDevicePointer realAtomIndices, int numAtomsPerMolecule,
            CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void setParticleQueryBlockPruning(bool enabled) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getDirectEnergyForCandidateParticlesCudaContextPrecision(ContextImpl& context,
            int numCandidateAtoms, CudaArrayDevicePointer positionBase,
            CudaArrayDevicePointer positionCorrection, CudaArrayDevicePointer parameters,
            CudaArrayDevicePointer forces, CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getPMEPotentialAtPositionsCudaContextPrecision(ContextImpl& context, int numPositions,
            CudaArrayDevicePointer positionBase, CudaArrayDevicePointer positionCorrection,
            CudaArrayDevicePointer potentials) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getPMEPotentialFromParticlesCudaContextPrecision(ContextImpl& context,
            int numSourceParticles, CudaArrayDevicePointer sourcePositionBase,
            CudaArrayDevicePointer sourcePositionCorrection, CudaArrayDevicePointer sourceCharges,
            int numQueryPositions, CudaArrayDevicePointer queryPositionBase,
            CudaArrayDevicePointer queryPositionCorrection,
            CudaArrayDevicePointer queryPotentials) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getPMECandidateSelfEnergiesCudaContextPrecision(ContextImpl& context,
            int numCandidates, int numAtomsPerCandidate,
            CudaArrayDevicePointer candidatePositionBase,
            CudaArrayDevicePointer candidatePositionCorrection,
            CudaArrayDevicePointer candidateCharges, CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
    void getDirectEnergyForCandidateSubsetCudaContextPrecision(ContextImpl& context,
            int numCandidateAtoms, CudaArrayDevicePointer candidatePositionBase,
            CudaArrayDevicePointer candidatePositionCorrection,
            CudaArrayDevicePointer candidateParameters, int numSourceAtoms,
            CudaArrayDevicePointer sourceAtomIndices, CudaArrayDevicePointer energies) override {
        throw OpenMM::OpenMMException("CuPO does not support RelocationMC particle queries; select the OMM backend");
    }
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace PerturbNonbondedPlugin
#endif
