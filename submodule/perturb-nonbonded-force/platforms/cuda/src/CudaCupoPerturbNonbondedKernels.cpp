// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

// Full cuPotential implementation of the PerturbNonbondedForce Hamiltonian.
// The public force owns the alchemical model; libcupo owns all pair/mesh kernels.
#include "CudaCupoPerturbNonbondedKernels.h"
#include "CupoPerturbModel.h"
#include "CupoGraphExecutor.h"
#include "CupoChargePreparer.h"
#include "PerturbNonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/PeriodicTorsionForce.h"
#include "openmm/CMAPTorsionForce.h"
#include "openmm/CustomBondForce.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/CMMotionRemover.h"
#include <typeinfo>
#include "openmm/internal/ContextImpl.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/common/ComputeForceInfo.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaArray.h"
#include "cupo/box.h"
#include "cupo/cell_list.h"
#include "cupo/dspace.h"
#include "cupo/expression.h"
#include "cupo/kspace.h"
#include "cupo/version.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>

using namespace OpenMM;
using namespace PerturbNonbondedPlugin;
namespace Model = PerturbNonbondedPlugin::CupoPerturb;

namespace {
constexpr double COULOMB = 138.93545764498; // kJ nm / mol / e^2, OpenMM units.
void check(cupo_status status) {
    if (status != CUPO_SUCCESS)
        throw OpenMMException(std::string("PerturbNonbondedForce CuPO: ")+cupo_last_error());
}
void checkCuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw OpenMMException(std::string("PerturbNonbondedForce CuPO CUDA: ")+cudaGetErrorString(status));
}
void require(bool value, const std::string& message) {
    if (!value) throw OpenMMException("PerturbNonbondedForce CuPO: "+message);
}
double environmentNumber(const char* name, double defaultValue) {
    const char* value = std::getenv(name);
    if (!value) return defaultValue;
    char* end = nullptr;
    double result = std::strtod(value, &end);
    require(end != value && *end == '\0' && std::isfinite(result), std::string("invalid ")+name);
    return result;
}
std::array<float, CUPO_BOX_FLOATS> boxValues(const Vec3& a, const Vec3& b, const Vec3& c) {
    require(a[1] == 0 && a[2] == 0 && b[2] == 0, "box must have OpenMM reduced lower-triangular form");
    std::array<float, CUPO_BOX_FLOATS> box{};
    for (double value : {a[0], b[0], b[1], c[0], c[1], c[2]}) Model::checkedFloat(value);
    cupo_box_from_vectors(a[0], b[0], b[1], c[0], c[1], c[2], box.data());
    require(cupo_box_is_reduced(box.data()), "box must be finite, positive, and reduced");
    return box;
}
std::vector<Model::Particle> readParticles(const PerturbNonbondedForce& force) {
    std::vector<Model::Particle> particles(force.getNumParticles());
    for (int i = 0; i < force.getNumParticles(); ++i) {
        auto& p = particles[i];
        force.getParticleParameters(i, p.qA, p.sigmaA, p.epsilonA, p.qB, p.sigmaB, p.epsilonB, p.dummy, p.rest2);
        Model::validate(p);
    }
    return particles;
}
std::vector<int> readExclusions(const PerturbNonbondedForce& force) {
    std::vector<int> pairs;
    std::set<std::pair<int, int>> seen;
    for (int i = 0; i < force.getNumExceptions(); ++i) {
        int a, b;
        double q, sigma, epsilon;
        force.getExceptionParameters(i, a, b, q, sigma, epsilon);
        require(a >= 0 && b >= 0 && a < force.getNumParticles() && b < force.getNumParticles() && a != b,
                "invalid exclusion indices");
        require(q == 0 && epsilon == 0, "only zero exceptions are supported; use CustomBondForce for replacements");
        if (a > b) std::swap(a, b);
        require(seen.insert({a, b}).second, "duplicate exclusion");
        pairs.push_back(a);
        pairs.push_back(b);
    }
    // The binary's reciprocal correction is always nearest-image. Refuse to
    // silently reinterpret an explicit raw-distance exception convention.
    require(pairs.empty() || force.getExceptionsUsePeriodicBoundaryConditions(),
            "exclusions require setExceptionsUsePeriodicBoundaryConditions(true); CuPO uses minimum-image corrections");
    return pairs;
}
class ForceInfo : public ComputeForceInfo {
public:
    explicit ForceInfo(const PerturbNonbondedForce& force) : force(force) {}
    int getNumParticleGroups() override { return force.getNumExceptions(); }
    void getParticlesInGroup(int index, std::vector<int>& particles) override {
        int a, b; double q, sigma, epsilon;
        force.getExceptionParameters(index, a, b, q, sigma, epsilon);
        particles = {a, b};
    }
    bool areGroupsIdentical(int, int) override { return true; }
    bool areParticlesIdentical(int a, int b) override {
        Model::Particle p, q;
        force.getParticleParameters(a, p.qA, p.sigmaA, p.epsilonA, p.qB, p.sigmaB, p.epsilonB, p.dummy, p.rest2);
        force.getParticleParameters(b, q.qA, q.sigmaA, q.epsilonA, q.qB, q.sigmaB, q.epsilonB, q.dummy, q.rest2);
        return p == q;
    }
private:
    const PerturbNonbondedForce& force;
};
class ReorderListener : public ComputeContext::ReorderListener {
public:
    explicit ReorderListener(const std::shared_ptr<bool>& dirty) : dirty(dirty) {}
    void execute() override { if (auto flag = dirty.lock()) *flag = true; }
private:
    std::weak_ptr<bool> dirty;
};
} // namespace

struct CudaCalcCupoPerturbNonbondedForceKernel::Impl {
    explicit Impl(CudaContext& cu) : cu(cu), orderDirty(std::make_shared<bool>(true)) {}
    CudaContext& cu;
    std::shared_ptr<bool> orderDirty;
    bool initialized = false, deviceReady = false, failed = false;
    bool overlapSystemCompatible = false, overlapResolved = false;
    bool prolate = true, includeLJ = true, tailEnabled = false, scheduleMode = false;
    bool includeDirectSetting = true, exceptionPBC = false;
    int forceGroup = 0, reciprocalGroup = -1, directGroup = -1, ljGroup = -1;
    double cutoff = 0, softcoreAlpha = 0, boxSafety = 1.2;
    int mesh[3] = {0, 0, 0};
    std::array<float, CUPO_BOX_FLOATS> initialBox{}, currentBox{};
    std::vector<Model::Particle> particles;
    std::vector<int> exclusions;
    std::vector<Model::Lambdas> schedules;
    Model::Lambdas active{};
    bool haveActive = false, parametersDirty = true;
    std::vector<Model::Record> logicalRecords;
    std::vector<float> reorderedRecords;
    std::vector<int> reorderedExclusions;
    struct Constants { double tail = 0; bool tailReady = false; } constants;
    Model::EndpointTailCache endpointTailCache;
    std::array<double, 2> chargeSums{};
    bool chargeSumsDirty = true;
    int chargeStatus = 0; // stable destination, including preparation-error paths
    std::vector<Constants> constantsCache;
    std::vector<bool> constantsValid;
    cupo_splitting_plan_handle plan = nullptr;
    cupo_expression_program_handle program = nullptr;
    cupo_expression_instance_handle expression = nullptr;
    cupo_expression_binding binding{};
    cupo_cell_list_handle cellList = nullptr;
    cupo_dspace_handle dspace = nullptr;
    cupo_kspace_handle kspace = nullptr;
    void *cellArena = nullptr, *directArena = nullptr, *reciprocalArena = nullptr;
    float *dCharges = nullptr, *dBox = nullptr;
    int* dExclusions = nullptr;
    double* dEnergy = nullptr;
    std::shared_ptr<CupoGraphExecutor> graph;
    std::unique_ptr<CupoChargePreparer> chargePreparer; // owns dCharges (borrowed by CuPO)

    cudaStream_t stream() const { return reinterpret_cast<cudaStream_t>(cu.getCurrentStream()); }
    ~Impl() {
        // Never throw during partial construction or Context teardown.
        try {
            ContextSelector selector(cu);
            cudaStreamSynchronize(stream());
            // Captured kernels borrow CuPO/cuFFT modules and all device storage.
            // Drain and destroy graph execution BEFORE destroying any workspace.
            graph.reset();
            if (dspace) cupo_dspace_destroy(dspace);
            if (kspace) cupo_kspace_destroy(kspace);
            if (cellList) cupo_cell_list_destroy(cellList);
            if (expression) cupo_expression_instance_destroy(expression);
            if (program) cupo_expression_program_destroy(program);
            if (plan) cupo_splitting_plan_destroy(plan);
            chargePreparer.reset(); // release weights only after all their CuPO readers
            for (void* p : {cellArena, directArena, reciprocalArena,
                            static_cast<void*>(dBox), static_cast<void*>(dExclusions), static_cast<void*>(dEnergy)})
                if (p) cudaFree(p);
        } catch (...) { /* Best effort: never mask the original setup/runtime error. */ }
    }
    void validateConfiguration(const PerturbNonbondedForce& force) const {
        require(force.getNonbondedMethod() == PerturbNonbondedForce::PME,
                "the CuPO CUDA backend requires PME periodic electrostatics (choose its splitting with PERTURB_CUPO_SPLITTING)");
        require(std::isfinite(force.getCutoffDistance()) && force.getCutoffDistance() > 0, "cutoff must be positive");
        Model::checkedFloat(force.getCutoffDistance());
        require(std::isfinite(force.getSoftcoreAlpha()) && force.getSoftcoreAlpha() >= 0, "softcore alpha must be nonnegative");
        Model::checkedFloat(force.getSoftcoreAlpha());
        require(!force.getUseSwitchingFunction(), "LJ switching is not supported");
        require(force.getLJForceGroup() < 0 || force.getLJForceGroup() == force.getForceGroup(),
                "a separate LJ force group is not supported");
        require(force.getDirectSpaceForceGroup() < 0 || force.getDirectSpaceForceGroup() == force.getForceGroup(),
                "a separate custom direct force group is not supported; setForceGroup and reciprocal group are supported");
        double alpha; int nx, ny, nz;
        force.getPMEParameters(alpha, nx, ny, nz);
        require(alpha == 0 && nx == 0 && ny == 0 && nz == 0,
                "pinned PME alpha/mesh is unsupported; use setPMEParameters(0, 0, 0, 0)");
        require(std::isfinite(force.getEwaldErrorTolerance()) && std::abs(force.getEwaldErrorTolerance()-5e-4) < 1e-12,
                "CuPO's supplied splitting plans use fixed accuracy; EwaldErrorTolerance must remain 5e-4");
        require(force.getNumParticleParameterOffsets() == 0 && force.getNumExceptionParameterOffsets() == 0,
                "parameter offsets are unsupported; use the endpoint/lambda API");
    }
    void readSchedules(const PerturbNonbondedForce& force, std::vector<Model::Lambdas>& result) const {
        std::set<std::string> names;
        for (int i = 0; i < force.getNumGlobalParameters(); ++i) {
            require(names.insert(force.getGlobalParameterName(i)).second, "duplicate global parameter name");
            require(std::isfinite(force.getGlobalParameterDefaultValue(i)), "global defaults must be finite");
        }
        if (force.getEnableEnergyConstantCache()) {
            require(names.count("replica_id"), "cache mode requires a replica_id Context global");
            result = Model::validateSchedules(force.getLambdaSchedules());
        } else {
            for (const auto& name : Model::lambdaNames())
                require(names.count(name), "missing Context global '"+name+"'");
        }
    }
    void initialize(const System& system, const PerturbNonbondedForce& force) {
        ContextSelector selector(cu);
        require(!initialized, "kernel already initialized");
        require(!cu.getUseDoublePrecision(), "only single or mixed precision is supported");
        require(cu.getNumContexts() == 1, "only one CUDA device per Context is supported");
        require(cupo_abi_version() == CUPO_ABI_VERSION, "libcupo ABI mismatch; rebuild against the installed runtime");
        validateConfiguration(force);
        graph = std::make_shared<CupoGraphExecutor>();
        // Only established additive CUDA force paths may run during the deferred
        // join window, with a single PerturbNonbondedForce and no other force
        // post-computations. Exact types avoid assuming subclass behavior.
        // Post-computation count is finalized lazily on first execute() after
        // every force in the System has finished initialize().
        int numPerturbForces = 0;
        overlapSystemCompatible = true;
        for (int i = 0; i < system.getNumForces(); ++i) {
            const auto& type = typeid(system.getForce(i));
            if (type == typeid(PerturbNonbondedForce))
                ++numPerturbForces;
            overlapSystemCompatible &= type == typeid(PerturbNonbondedForce) ||
                type == typeid(HarmonicBondForce) || type == typeid(HarmonicAngleForce) ||
                type == typeid(PeriodicTorsionForce) || type == typeid(CMAPTorsionForce) ||
                type == typeid(CustomBondForce) || type == typeid(CustomNonbondedForce) ||
                type == typeid(CMMotionRemover);
        }
        overlapSystemCompatible &= (numPerturbForces == 1);
        // OpenMM enqueues bonded/native-nonbonded work before post-computations,
        // and distributes virtual-site forces/reduces energy only after them.
        // The weak pointer prevents this Context-owned callback retaining CuPO
        // resources or dereferencing a destroyed Force kernel during teardown.
        class ForceJoin : public ComputeContext::ForcePostComputation {
        public:
            ForceJoin(CudaContext& cu, const std::shared_ptr<CupoGraphExecutor>& graph) : cu(cu), graph(graph) {}
            double computeForceAndEnergy(bool, bool, int) override {
                if (auto alive = graph.lock())
                    alive->finishPending(reinterpret_cast<cudaStream_t>(cu.getCurrentStream()));
                return 0;
            }
        private:
            CudaContext& cu;
            std::weak_ptr<CupoGraphExecutor> graph;
        };
        cu.addPostComputation(new ForceJoin(cu, graph));
        require(force.getNumParticles() > 0 && force.getNumParticles() <= INT_MAX/6, "invalid particle count");
        particles = readParticles(force);
        exclusions = readExclusions(force);
        readSchedules(force, schedules);
        includeLJ = force.getIncludeLJ();
        tailEnabled = includeLJ && force.getUseDispersionCorrection();
        scheduleMode = force.getEnableEnergyConstantCache();
        includeDirectSetting = force.getIncludeDirectSpace();
        exceptionPBC = force.getExceptionsUsePeriodicBoundaryConditions();
        forceGroup = force.getForceGroup();
        reciprocalGroup = force.getReciprocalSpaceForceGroup();
        directGroup = force.getDirectSpaceForceGroup();
        ljGroup = force.getLJForceGroup();
        cutoff = force.getCutoffDistance();
        softcoreAlpha = force.getSoftcoreAlpha();
        const char* splitting = std::getenv("PERTURB_CUPO_SPLITTING");
        const std::string choice = splitting ? splitting : "prolate";
        require(choice == "ewald" || choice == "prolate", "PERTURB_CUPO_SPLITTING must be ewald or prolate");
        prolate = choice == "prolate";
        boxSafety = environmentNumber("PERTURB_CUPO_BOX_SAFETY", 1.2);
        require(boxSafety >= 1, "PERTURB_CUPO_BOX_SAFETY must be at least 1");
        Model::checkedFloat(boxSafety);
        Vec3 a, b, c;
        system.getDefaultPeriodicBoxVectors(a, b, c);
        initialBox = boxValues(a, b, c);
        plan = prolate ? cupo_create_prolate_plan(cutoff, COULOMB) : cupo_create_ewald_plan(cutoff, COULOMB);
        require(plan != nullptr, "failed to create splitting plan");
        const auto extent = [&](const Vec3& v, int i) { return prolate ? std::sqrt(v.dot(v)) : v[i]; };
#if CUPO_ABI_VERSION >= 32
        // ABI32 moves Prolate NPT headroom to the caller; preserve dense support.
        const double meshScale = prolate ? boxSafety : 1.0;
        const double meshBox[] = {extent(a,0)*meshScale, extent(b,1)*meshScale, extent(c,2)*meshScale};
        check(cupo_plan_grid(plan, meshBox, CUPO_GRID_DENSE, mesh));
#else
        cupo_splitting_plan_mesh_dimensions(plan, extent(a,0), extent(b,1), extent(c,2), boxSafety,
                                            &mesh[0], &mesh[1], &mesh[2]);
#endif
        const char* particleNames[] = {"q", "sigmaA", "epsilonA", "sigmaB", "epsilonB", "dummy"};
        const char* globalNames[] = {"lambdaA_vdw", "lambdaB_vdw", "softcore_alpha"};
        std::ostringstream energy;
        // Match the compiler's FP32 coupling to enable its stable Coulomb SR path.
        energy << std::setprecision(17) << static_cast<double>(static_cast<float>(COULOMB))
               << "*q1*q2/r+" << Model::ljExpression(includeLJ);
        const std::string source = energy.str();
        cupo_expression_lattice_direct_term lattice{};
        lattice.plan = plan;
        lattice.weight_expression = "q";
        int device;
        cudaDeviceProp props{};
        checkCuda(cudaGetDevice(&device));
        checkCuda(cudaGetDeviceProperties(&props, device));
        cupo_expression_desc desc{};
        desc.struct_bytes = sizeof(desc);
        desc.abi_version = CUPO_EXPRESSION_DESC_VERSION;
        desc.energy = source.c_str();
        desc.particle_names = particleNames;
        desc.particle_parameter_count = 6;
        desc.global_names = globalNames;
        desc.global_count = 3;
        desc.compute_capability = props.major*10+props.minor;
        desc.cutoff = cutoff;
        desc.lattice_direct_terms = &lattice;
        desc.lattice_direct_term_count = 1;
        check(cupo_expression_compile(&desc, &program));
        constantsCache.resize(schedules.size());
        constantsValid.assign(schedules.size(), false);
        cu.addForce(new ForceInfo(force));
        cu.addReorderListener(new ReorderListener(orderDirty));
        initialized = true;
    }
    Model::Lambdas resolve(ContextImpl& context, size_t& replica) const {
        Model::Lambdas l{};
        if (scheduleMode) {
            replica = Model::replicaIndex(context.getParameter("replica_id"), schedules.size());
            l = schedules[replica];
        } else {
            for (size_t i = 0; i < l.size(); ++i) l[i] = context.getParameter(Model::lambdaNames()[i]);
        }
        Model::validate(l);
        return l;
    }
    void prepareHost(const Model::Lambdas& l, size_t replica, bool needTail, bool prepareRecords) {
        // Charge-only lambda changes do not walk particles on the host. Only LJ
        // records (REST2/particle changes) and the optional legacy tail remain here.
        if (prepareRecords) {
            std::vector<Model::Record> records(particles.size());
            for (size_t i = 0; i < particles.size(); ++i)
                records[i] = Model::prepareLJRecord(particles[i], l[5]);
            logicalRecords = std::move(records);
        }
        Constants next;
        // A charge-only change cannot change the legacy LJ tail. Reuse it even
        // across different replica rows, rather than rewalking particles.
        if (haveActive && !parametersDirty && l[3] == active[3] && l[4] == active[4] && l[5] == active[5])
            next = constants;
        if (scheduleMode && constantsValid[replica] && constantsCache[replica].tailReady)
            next = constantsCache[replica];
        if (needTail && !next.tailReady) {
            next.tail = endpointTailCache.coefficient(particles, l, cutoff);
            next.tailReady = true;
        }
        if (scheduleMode) {
            constantsCache[replica] = next;
            constantsValid[replica] = true;
        }
        constants = next;
    }
    void reorderAndUpload(bool uploadEndpoints, bool uploadExclusions) {
        const int n = static_cast<int>(particles.size());
        const auto& order = cu.getAtomIndex(); // GPU -> System indices, excludes CuPO's internal sort.
        require(order.size() >= particles.size(), "OpenMM atom order is not initialized");
        std::vector<int> inverse(n, -1);
        reorderedRecords.resize(static_cast<size_t>(n)*6);
        for (int gpu = 0; gpu < n; ++gpu) {
            const int logical = order[gpu];
            require(logical >= 0 && logical < n && inverse[logical] == -1, "invalid OpenMM atom permutation");
            inverse[logical] = gpu;
            std::copy(logicalRecords[logical].begin(), logicalRecords[logical].end(), reorderedRecords.begin()+6*gpu);
        }
        if (uploadExclusions) {
            reorderedExclusions.resize(exclusions.size());
            for (size_t i = 0; i < exclusions.size(); ++i) reorderedExclusions[i] = inverse[exclusions[i]];
        }
        // Static endpoints/flags are uploaded only for initialization, particle
        // edits or input-order changes, never for lambda-only changes.
        if (uploadEndpoints) chargePreparer->uploadEndpoints(particles, order);
        if (uploadExclusions && !exclusions.empty())
            checkCuda(cudaMemcpyAsync(dExclusions, reorderedExclusions.data(), exclusions.size()*sizeof(int), cudaMemcpyHostToDevice, stream()));
    }
    void setupDevice() {
        // Any setup failure poisons this instance; partial resources are owned by
        // Impl and cleaned during Context destruction, never overwritten on retry.
        failed = true;
        check(cupo_expression_instantiate(program, static_cast<int>(particles.size()), &expression, &binding));
        chargePreparer = std::make_unique<CupoChargePreparer>(cu, static_cast<int>(particles.size()));
        dCharges = reinterpret_cast<float*>(chargePreparer->getCharges().getDevicePointer());
        // The workspace borrows this stable CudaArray address for its lifetime.
        checkCuda(cudaMemsetAsync(dCharges, 0, particles.size()*sizeof(float), stream()));
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dBox), sizeof(currentBox)));
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dEnergy), 2*sizeof(double)));
        if (!exclusions.empty()) checkCuda(cudaMalloc(reinterpret_cast<void**>(&dExclusions), exclusions.size()*sizeof(int)));
        reorderAndUpload(true, true);
        checkCuda(cudaStreamSynchronize(stream())); // create validates initial exclusion indices
        unsigned long long bytes = 0, hostBytes = 0;
        check(cupo_cell_list_workspace_size(cutoff, boxSafety, static_cast<int>(particles.size()), initialBox.data(),
                                           &binding.pair, &bytes, &hostBytes));
        checkCuda(cudaMalloc(&cellArena, bytes));
        check(cupo_cell_list_create(cutoff, boxSafety, static_cast<int>(particles.size()), initialBox.data(),
                                   &binding.pair, cellArena, bytes, &cellList));
        cupo_dspace_desc direct{};
        direct.struct_bytes = sizeof(direct);
        direct.abi_version = CUPO_DSPACE_DESC_VERSION;
        direct.pair = binding.pair;
        direct.cell_list = cellList;
        direct.n_exclusion_pairs = static_cast<int>(exclusions.size()/2);
        direct.d_exclusion_pairs = dExclusions;
        direct.reciprocal_exclusions = 1;
        direct.coulomb_exclusions.plan = plan;
        direct.coulomb_exclusions.d_weights = dCharges;
        direct.coulomb_exclusions.weight_stride_bytes = sizeof(float);
        direct.coulomb_exclusions.weight_count = particles.size();
        check(cupo_dspace_workspace_size(&direct, &bytes));
        checkCuda(cudaMalloc(&directArena, bytes));
        check(cupo_dspace_create(&direct, directArena, bytes, &dspace));
        cupo_kspace_desc reciprocal{};
        reciprocal.struct_bytes = sizeof(reciprocal);
        reciprocal.abi_version = CUPO_KSPACE_DESC_VERSION;
        reciprocal.grid_nx = mesh[0]; reciprocal.grid_ny = mesh[1]; reciprocal.grid_nz = mesh[2];
        reciprocal.plan = plan;
        reciprocal.cell_list = cellList;
        reciprocal.d_charges = dCharges;
        reciprocal.charge_stride_bytes = sizeof(float);
        reciprocal.charge_count = particles.size();
        check(cupo_kspace_workspace_size(&reciprocal, &bytes, &hostBytes));
        checkCuda(cudaMalloc(&reciprocalArena, bytes));
        check(cupo_kspace_create(&reciprocal, reciprocalArena, bytes, &kspace));
        // Deliberately retain dense/full-support convolution initially. Auto
        // compact Prolate adds a radial truncation policy; it is not a free tuning knob.
        deviceReady = true;
        failed = false;
    }
    double execute(ContextImpl& context, bool forces, bool energy, bool direct, bool reciprocal) {
        require(initialized && !failed, "kernel setup/evaluation failed; reinitialize the Context");
        if ((!direct && !reciprocal) || (!forces && !energy)) return 0;
        ContextSelector selector(cu);
        size_t replica = 0;
        const auto l = resolve(context, replica);
        Vec3 a, b, c;
        cu.getPeriodicBoxVectors(a, b, c);
        const auto box = boxValues(a, b, c);
        const bool changed = !haveActive || parametersDirty || l != active;
        const bool recordsChanged = !haveActive || parametersDirty || l[5] != active[5];
        const bool chargesChanged = !haveActive || parametersDirty || l[0] != active[0] ||
                                    l[1] != active[1] || l[2] != active[2] || l[5] != active[5];
        const bool needTail = direct && energy && tailEnabled;
        if (changed || (needTail && !constants.tailReady)) prepareHost(l, replica, needTail, recordsChanged);
        const bool first = !deviceReady;
        if (first) setupDevice();
        if (!overlapResolved) {
            // All System forces have initialized by the first execute() call;
            // allow deferred join only if ForceJoin is the sole post-computation.
            graph->allowDeferredJoin(overlapSystemCompatible && cu.getPostComputations().size() == 1);
            overlapResolved = true;
        }
        failed = true; // Any partial device update/evaluation requires Context reinitialization.
        if (changed || *orderDirty || first) {
            // Drain all graph readers before updating their live inputs. Charge-only
            // lambda changes have no per-particle CPU preparation or H2D array copy.
            graph->finishPending(stream());
            checkCuda(cudaStreamSynchronize(stream()));
            graph->invalidate("parameters-or-order");
            const bool uploadRecords = recordsChanged || *orderDirty || first;
            if (!first && uploadRecords)
                reorderAndUpload(parametersDirty || *orderDirty, parametersDirty || *orderDirty);
            chargeStatus = 0;
            const bool updateCharges = chargesChanged || *orderDirty || first;
            if (updateCharges) {
                chargePreparer->compute(l);
                chargePreparer->downloadStatusAsync(&chargeStatus);
                chargeSumsDirty = true;
            }
            const float globals[] = {Model::checkedFloat(l[3]), Model::checkedFloat(l[4]), Model::checkedFloat(softcoreAlpha)};
            cupo_expression_update update{};
            update.particles = uploadRecords ? reorderedRecords.data() : nullptr;
            update.globals = globals;
            if (updateCharges || uploadRecords) {
                // Column 0 is replaced on-device AFTER any host LJ-record update.
                // This is the same live CudaArray field bound to KSpace/exclusions;
                // CuPO may pack/copy it internally on-device, never via the host.
                update.d_column = dCharges;
                update.column_stride_bytes = sizeof(float);
                update.column_index = 0;
            }
            check(cupo_expression_prepare(expression, &update, stream()));
            checkCuda(cudaStreamSynchronize(stream()));
            if (chargeStatus != 0) {
                // A numerical-input rejection, not a CUDA failure. No force work
                // has consumed this update. Require full preparation on retry,
                // so correcting a lambda also restores the former active state.
                haveActive = false;
                failed = false;
                require(false, "effective charge is not finite and representable in FP32");
            }
            active = l;
            haveActive = true;
            parametersDirty = false;
            *orderDirty = false;
        }
        if (first || box != currentBox) {
            cupo_cell_list_box_status status{};
            graph->finishPending(stream());
            checkCuda(cudaStreamSynchronize(stream()));
            const cupo_status boxStatus = cupo_cell_list_update_box(cellList, box.data(), &status);
            if (boxStatus != CUPO_SUCCESS) {
                // Box validation failed before mutating dBox or KSpace state.
                failed = false;
                check(boxStatus);
            }
            currentBox = box;
            checkCuda(cudaMemcpyAsync(dBox, currentBox.data(), sizeof(currentBox), cudaMemcpyHostToDevice, stream()));
            check(cupo_kspace_refresh_influence(kspace, dBox, stream()));
        }
        // Box geometry and allocation are fixed from initialization. CuPO's
        // persistent launches read dBox and absorb accepted cell-grid band
        // crossings on-device. In-band box updates need an influence refresh
        // above, not graph invalidation or changes to the numerical policy.
        CupoGraphExecutor::Inputs inputs{cellList, dspace, kspace, dBox,
            reinterpret_cast<const float*>(cu.getPosq().getDevicePointer()),
            binding.d_particles, binding.particle_stride_bytes, dEnergy,
            reinterpret_cast<unsigned long long*>(cu.getLongForceBuffer().getDevicePointer()),
            cu.getPaddedNumAtoms()};
        graph->execute(inputs, forces, energy, direct, reciprocal, stream());
        if (!energy) {
            failed = false;
            return 0;
        }
        double values[2] = {0, 0};
        if (direct) checkCuda(cudaMemcpyAsync(values, dEnergy, sizeof(double), cudaMemcpyDeviceToHost, stream()));
        if (reciprocal) checkCuda(cudaMemcpyAsync(values+1, dEnergy+1, sizeof(double), cudaMemcpyDeviceToHost, stream()));
        // Only two reduced scalars cross to the host, and only when an energy
        // request needs fresh self/background corrections. Never download q[].
        if (reciprocal && chargeSumsDirty) chargePreparer->downloadSumsAsync(chargeSums.data());
        checkCuda(cudaStreamSynchronize(stream()));
        if (reciprocal) chargeSumsDirty = false;
        const double volume = cupo_box_volume(currentBox.data());
        double result = values[0]+values[1];
        if (reciprocal) {
            result += cupo_splitting_plan_self_energy(plan, chargeSums[1]);
            result += cupo_splitting_plan_net_charge_energy(plan, chargeSums[0], volume);
        }
        if (direct && tailEnabled) result += constants.tail/volume;
        failed = false;
        return result;
    }
    void update(const PerturbNonbondedForce& force) {
        validateConfiguration(force);
        require(force.getNumParticles() == static_cast<int>(particles.size()) &&
                force.getNumExceptions()*2 == static_cast<int>(exclusions.size()), "particle/exclusion counts changed; reinitialize Context");
        require(force.getCutoffDistance() == cutoff && force.getSoftcoreAlpha() == softcoreAlpha &&
                force.getIncludeLJ() == includeLJ && force.getIncludeDirectSpace() == includeDirectSetting &&
                force.getForceGroup() == forceGroup && force.getReciprocalSpaceForceGroup() == reciprocalGroup &&
                force.getDirectSpaceForceGroup() == directGroup && force.getLJForceGroup() == ljGroup &&
                force.getExceptionsUsePeriodicBoundaryConditions() == exceptionPBC &&
                force.getEnableEnergyConstantCache() == scheduleMode,
                "structural force settings changed; reinitialize Context");
        auto nextParticles = readParticles(force);
        auto nextExclusions = readExclusions(force);
        require(nextExclusions == exclusions, "exclusion topology changed; reinitialize Context");
        std::vector<Model::Lambdas> nextSchedules;
        readSchedules(force, nextSchedules);
        // Commit only after all host validation succeeds. Device preparation is
        // deferred to the next evaluation, also for previously uninitialized Contexts.
        particles = std::move(nextParticles);
        endpointTailCache.clear();
        schedules = std::move(nextSchedules);
        constantsCache.resize(schedules.size());
        constantsValid.assign(schedules.size(), false);
        tailEnabled = includeLJ && force.getUseDispersionCorrection();
        parametersDirty = true;
        *orderDirty = true;
        cu.invalidateMolecules();
    }
};

CudaCalcCupoPerturbNonbondedForceKernel::CudaCalcCupoPerturbNonbondedForceKernel(
        std::string name, const Platform& platform, CudaContext& cu)
    : CalcPerturbNonbondedForceKernel(name, platform), impl(new Impl(cu)) {}
CudaCalcCupoPerturbNonbondedForceKernel::~CudaCalcCupoPerturbNonbondedForceKernel() = default;
void CudaCalcCupoPerturbNonbondedForceKernel::initialize(const System& system, const PerturbNonbondedForce& force) {
    try { impl->initialize(system, force); }
    catch (const std::invalid_argument& e) { throw OpenMMException(e.what()); }
}
double CudaCalcCupoPerturbNonbondedForceKernel::execute(ContextImpl& context, bool forces, bool energy,
                                                      bool direct, bool reciprocal) {
    try { return impl->execute(context, forces, energy, direct, reciprocal); }
    catch (const std::invalid_argument& e) { throw OpenMMException(e.what()); }
}
void CudaCalcCupoPerturbNonbondedForceKernel::copyParametersToContext(ContextImpl&, const PerturbNonbondedForce& force,
        int, int, int, int) {
    ContextSelector selector(impl->cu);
    try { impl->update(force); }
    catch (const std::invalid_argument& e) { throw OpenMMException(e.what()); }
}
void CudaCalcCupoPerturbNonbondedForceKernel::getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    require(!impl->prolate, "Prolate has no Ewald alpha; PME parameter query is unavailable");
    alpha = std::sqrt(-std::log(2*5e-4))/impl->cutoff;
    nx = impl->mesh[0]; ny = impl->mesh[1]; nz = impl->mesh[2];
}
void CudaCalcCupoPerturbNonbondedForceKernel::getLJPMEParameters(double&, int&, int&, int&) const {
    throw OpenMMException("PerturbNonbondedForce CuPO: LJPME is not supported");
}
