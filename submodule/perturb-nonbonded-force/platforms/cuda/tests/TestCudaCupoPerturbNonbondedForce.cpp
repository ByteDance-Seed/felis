// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

// Run with PERTURB_CUPO_SPLITTING=ewald TestCudaCupoPerturbNonbondedForce single|mixed.
// The force oracle intentionally does NOT call CupoPerturbModel or Perturb Reference.
#include "PerturbNonbondedForce.h"
#include "CupoChargePreparer.h"
#include "openmm/CustomIntegrator.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/NonbondedForce.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaPlatform.h"
#include "openmm/internal/ContextImpl.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

extern "C" void registerPerturbNonbondedCudaKernelFactories();
using namespace OpenMM;
using PerturbNonbondedPlugin::PerturbNonbondedForce;

namespace {
const double cutoff = 0.8;
const double alpha = 0.7;
const int directMask = 1<<1, reciprocalMask = 1<<2;
const char* names[] = {"lambdaA_charge", "lambdaB_charge", "lambdaC_charge",
                       "lambdaA_vdw", "lambdaB_vdw", "rest2_scale"};
using Weights = std::array<double, 6>;
const std::vector<Weights> schedule = {
    {{1, 0, 0, 1, 0, 1}},
    {{0.63, 0.28, 0.41, 0.32, 0.79, 0.49}}, // deliberately not normalized
    {{-0.15, 0.82, 0.23, 0.71, 0.18, 0.81}},
    {{0.63, 0.28, 0.41, 0.32, 0.79, 0.81}} // same endpoint weights, different REST2
};
struct Atom { double qa, sa, ea, qb, sb, eb; bool dummy, rest; };

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}
void near(double actual, double expected, double atol, double rtol, const std::string& what) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual-expected) > atol+rtol*std::abs(expected)) {
        std::ostringstream s;
        s << what << ": got " << actual << ", expected " << expected
          << " (absolute tolerance " << atol << ", relative tolerance " << rtol << ")";
        throw std::runtime_error(s.str());
    }
}
void compare(const State& actual, const State& expected, const std::string& label,
             double energyAbs=0.03, double forceAbs=0.08, double relative=0.004) {
    // CuPO and OpenMM use independently chosen meshes/splittings, not identical PME arithmetic.
    near(actual.getPotentialEnergy(), expected.getPotentialEnergy(), energyAbs, relative, label+" energy");
    const auto& a = actual.getForces();
    const auto& b = expected.getForces();
    check(a.size() == b.size(), label+" force count");
    double error2 = 0, norm2 = 0;
    for (size_t i = 0; i < a.size(); ++i) for (int d = 0; d < 3; ++d) {
        near(a[i][d], b[i][d], forceAbs, 2*relative, label+" force "+std::to_string(i)+":"+std::to_string(d));
        error2 += std::pow(a[i][d]-b[i][d], 2);
        norm2 += b[i][d]*b[i][d];
    }
    check(std::sqrt(error2/std::max(1.0, norm2)) < relative,
          label+" force RMS relative error exceeds tolerance");
}
State evaluate(Context& c, int groups=directMask|reciprocalMask) {
    return c.getState(State::Forces|State::Energy, false, groups);
}
std::vector<Atom> atoms() {
    std::vector<Atom> result;
    for (int i = 0; i < 32; ++i)
        result.push_back({0.13+0.07*(i%4), 0.20+0.012*(i%5), 0.12+0.03*(i%3),
                          -0.21+0.09*(i%6), 0.24+0.01*(i%4), 0.18+0.04*(i%5),
                          i%3 == 0, i%2 == 0});
    // Includes inactive endpoint LJ and different epsilon/sigma orderings.
    result[4].ea = 0;
    result[7].eb = 0;
    return result;
}
std::vector<Vec3> positions() {
    std::vector<Vec3> p;
    for (int i = 0; i < 32; ++i)
        p.push_back(Vec3(0.15+0.55*(i%4), 0.15+0.60*((i/4)%4), 0.15+0.65*(i/16)));
    // Excluded 0--1 pair crosses the periodic boundary (minimum image 0.35 nm).
    p[1] = Vec3(3.0, 0.15, 0.15);
    return p;
}
const std::vector<std::pair<int, int>> exclusions = {{0, 1}, {3, 7}, {10, 26}, {16, 17}};
void configure(PerturbNonbondedForce& f, const std::vector<Atom>& p, bool cached, bool lj) {
    f.setNonbondedMethod(PerturbNonbondedForce::PME);
    f.setCutoffDistance(cutoff);
    f.setEwaldErrorTolerance(5e-4);
    f.setSoftcoreAlpha(alpha);
    f.setUseDispersionCorrection(false);
    f.setExceptionsUsePeriodicBoundaryConditions(true);
    f.setIncludeLJ(lj);
    f.setForceGroup(1);
    f.setReciprocalSpaceForceGroup(2);
    for (const auto& a : p)
        f.addParticle(a.qa, a.sa, a.ea, a.qb, a.sb, a.eb, a.dummy, a.rest);
    for (const auto& e : exclusions) f.addException(e.first, e.second, 0, 1, 0);
    for (int k = 0; k < 6; ++k) f.addGlobalParameter(names[k], schedule[0][k]);
    if (cached) {
        f.addGlobalParameter("replica_id", 0);
        std::vector<double> columns[6];
        for (const auto& row : schedule)
            for (int k = 0; k < 6; ++k) columns[k].push_back(row[k]);
        f.setLambdaSchedules(columns[0], columns[1], columns[2], columns[3], columns[4], columns[5]);
        f.enableEnergyConstantCache(true);
    }
}
void addMasses(System& s, size_t n, bool triclinic=false) {
    for (size_t i = 0; i < n; ++i) s.addParticle(12);
    s.setDefaultPeriodicBoxVectors(Vec3(3.2, 0, 0), Vec3(triclinic ? 0.1 : 0, 3.2, 0),
                                   Vec3(triclinic ? 0.05 : 0, triclinic ? 0.1 : 0, 3.2));
}
std::map<std::string, std::string> properties(const std::string& precision) {
    return {{"Precision", precision}, {"DeviceIndex", "0"}};
}

struct PerturbSystem {
    System system;
    VerletIntegrator integrator;
    PerturbNonbondedForce* force;
    std::unique_ptr<Context> context;
    PerturbSystem(Platform& platform, const std::string& precision, const std::vector<Atom>& p,
                  bool cache=false, bool lj=true, bool dispersion=false, bool triclinic=false) : integrator(0.0001) {
        addMasses(system, p.size(), triclinic);
        force = new PerturbNonbondedForce();
        force->setBackend(PerturbNonbondedForce::CuPO);
        system.addForce(force);
        configure(*force, p, cache, lj);
        force->setUseDispersionCorrection(dispersion);
        context.reset(new Context(system, integrator, platform, properties(precision)));
        context->setPositions(positions());
    }
    void weights(const Weights& l) {
        for (int k = 0; k < 6; ++k) context->setParameter(names[k], l[k]);
    }
    void update(const std::vector<Atom>& p) {
        for (size_t i = 0; i < p.size(); ++i) {
            const auto& a = p[i];
            force->setParticleParameters(i, a.qa, a.sa, a.ea, a.qb, a.sb, a.eb, a.dummy, a.rest);
        }
        force->updateParametersInContext(*context);
    }
};

struct Oracle {
    System system;
    VerletIntegrator integrator;
    NonbondedForce* coulomb;
    CustomNonbondedForce* lj;
    std::unique_ptr<Context> context;
    Oracle(Platform& platform, const std::string& precision, const std::vector<Atom>& p,
           bool includeLJ=true, bool triclinic=false) : integrator(0.0001) {
        addMasses(system, p.size(), triclinic);
        coulomb = new NonbondedForce();
        system.addForce(coulomb);
        coulomb->setNonbondedMethod(NonbondedForce::PME);
        coulomb->setCutoffDistance(cutoff);
        coulomb->setEwaldErrorTolerance(5e-4);
        coulomb->setUseDispersionCorrection(false);
        coulomb->setExceptionsUsePeriodicBoundaryConditions(true);
        coulomb->setForceGroup(1);
        coulomb->setReciprocalSpaceForceGroup(2);
        // Algebraically independent form: softcore u=(r/sigma)^6+alpha*(1-lambda)^2.
        // Non-dummy pairs use full endpoint-A LJ, regardless of the LJ lambdas.
        lj = new CustomNonbondedForce(includeLJ ?
            "4*((1-d)*sqrt(ea1*ea2)*(za^2-za)+d*(a*sqrt(ea1*ea2)*(ua^(-2)-ua^(-1))"
            "+b*sqrt(eb1*eb2)*(ub^(-2)-ub^(-1))));"
            "za=(sa/r)^6;ua=(r/sa)^6+alpha*(1-a)^2;ub=(r/sb)^6+alpha*(1-b)^2;"
            "sa=(sa1+sa2)/2;sb=(sb1+sb2)/2;d=1-(1-dummy1)*(1-dummy2)" : "0");
        system.addForce(lj);
        lj->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
        lj->setCutoffDistance(cutoff);
        lj->setUseLongRangeCorrection(false);
        lj->setForceGroup(1);
        for (const char* name : {"sa", "ea", "sb", "eb", "dummy"}) lj->addPerParticleParameter(name);
        lj->addGlobalParameter("a", schedule[0][3]);
        lj->addGlobalParameter("b", schedule[0][4]);
        lj->addGlobalParameter("alpha", alpha);
        for (const auto& atom : p) {
            coulomb->addParticle(atom.qa, 1, 0);
            lj->addParticle({atom.sa, atom.ea, atom.sb, atom.eb, atom.dummy ? 1.0 : 0.0});
        }
        for (const auto& e : exclusions) {
            coulomb->addException(e.first, e.second, 0, 1, 0);
            lj->addExclusion(e.first, e.second);
        }
        context.reset(new Context(system, integrator, platform, properties(precision)));
        context->setPositions(positions());
        update(p, schedule[0]);
    }
    void update(const std::vector<Atom>& p, const Weights& l) {
        for (size_t i = 0; i < p.size(); ++i) {
            const auto& atom = p[i];
            const double scale = atom.rest ? l[5] : 1;
            const double qc = atom.dummy ? 0 : (atom.qa+atom.qb)/2;
            coulomb->setParticleParameters(i, std::sqrt(scale)*(l[0]*atom.qa+l[1]*atom.qb+l[2]*qc), 1, 0);
            lj->setParticleParameters(i, {atom.sa, atom.ea*scale, atom.sb, atom.eb*scale, atom.dummy ? 1.0 : 0.0});
        }
        context->setParameter("a", l[3]);
        context->setParameter("b", l[4]);
        coulomb->updateParametersInContext(*context);
        lj->updateParametersInContext(*context);
    }
};

void testFlagsAndGroups(Context& context) {
    const State all = evaluate(context);
    const State energy = context.getState(State::Energy, false, directMask|reciprocalMask);
    const State force = context.getState(State::Forces, false, directMask|reciprocalMask);
    near(energy.getPotentialEnergy(), all.getPotentialEnergy(), 2e-4, 1e-6, "energy-only flag");
    for (size_t i = 0; i < all.getForces().size(); ++i) for (int d = 0; d < 3; ++d)
        near(force.getForces()[i][d], all.getForces()[i][d], 2e-4, 1e-6, "force-only flag");
    const State direct = evaluate(context, directMask);
    const State reciprocal = evaluate(context, reciprocalMask);
    near(direct.getPotentialEnergy()+reciprocal.getPotentialEnergy(), all.getPotentialEnergy(), 3e-4, 1e-6,
         "direct/reciprocal energy additivity");
    for (size_t i = 0; i < all.getForces().size(); ++i) for (int d = 0; d < 3; ++d)
        near(direct.getForces()[i][d]+reciprocal.getForces()[i][d], all.getForces()[i][d], 3e-4, 1e-6,
             "direct/reciprocal force additivity");
    const State none = evaluate(context, 1<<3);
    near(none.getPotentialEnergy(), 0, 1e-10, 0, "unselected group energy");
    for (const auto& f : none.getForces()) for (int d = 0; d < 3; ++d)
        near(f[d], 0, 1e-10, 0, "unselected group force");
    context.getState(State::Positions); // neither energy nor forces
    compare(evaluate(context), all, "evaluation after neither flag", 3e-4, 3e-4, 1e-5);
}

void testFiniteDifferences(Context& context, const std::vector<Vec3>& p) {
    const auto force = evaluate(context).getForces();
    const double h = 0.001; // FP32-friendly and well away from cutoff/exclusion boundaries
    for (int i : {0, 5, 19}) for (int d = 0; d < 3; ++d) {
        auto shifted = p;
        shifted[i][d] += h;
        context.setPositions(shifted);
        const double plus = context.getState(State::Energy).getPotentialEnergy();
        shifted[i][d] -= 2*h;
        context.setPositions(shifted);
        const double minus = context.getState(State::Energy).getPotentialEnergy();
        near(-(plus-minus)/(2*h), force[i][d], 0.10, 0.012,
             "spatial finite difference "+std::to_string(i)+":"+std::to_string(d));
    }
    context.setPositions(p);
}

void testOracle(Platform& platform, const std::string& precision, bool includeLJ) {
    auto p = atoms();
    // CuPO specializes geometry at Context creation: start triclinic, rather
    // than attempting the unsupported orthorhombic-to-triclinic transition.
    PerturbSystem actual(platform, precision, p, false, includeLJ, false, true);
    Oracle expected(platform, precision, p, includeLJ, true);
    for (size_t row = 0; row < schedule.size(); ++row) {
        actual.weights(schedule[row]);
        expected.update(p, schedule[row]);
        compare(evaluate(*actual.context), evaluate(*expected.context), "PME/LJ oracle row "+std::to_string(row));
    }
    // Exercise dependency-isolated updates, including globals-only preparation
    // after a device-column update and lazy sums after a force-only evaluation.
    Weights isolated = schedule[1];
    actual.weights(isolated);
    evaluate(*actual.context);
    for (int column : {0, 1, 2, 3, 4, 5, 0}) {
        isolated[column] += 0.17;
        actual.weights(isolated);
        actual.context->getState(State::Forces, false, directMask|reciprocalMask);
        actual.context->getState(State::Energy, false, directMask);
        expected.update(p, isolated);
        compare(evaluate(*actual.context), evaluate(*expected.context),
                "isolated lambda update column "+std::to_string(column));
    }
    isolated[5] = 0;
    actual.weights(isolated); expected.update(p, isolated);
    compare(evaluate(*actual.context), evaluate(*expected.context), "zero REST2 device charges");
    // All endpoint-A charges are positive: this is deliberately a net-charged
    // system, so the oracle checks the Ewald neutralizing-background contribution.
    actual.weights(schedule[0]); expected.update(p, schedule[0]);
    testFlagsAndGroups(*actual.context);
    testFiniteDifferences(*actual.context, positions());
    p[5].qa += 0.17; p[5].qb -= 0.12; p[5].ea *= 1.3; p[5].sb += 0.025;
    p[8].dummy = !p[8].dummy; p[8].rest = !p[8].rest;
    actual.update(p); actual.weights(schedule[1]); expected.update(p, schedule[1]);
    compare(evaluate(*actual.context), evaluate(*expected.context), "particle parameter update");
    // Changing the cell exercises geometry replanning and the volume-dependent
    // net-charge background, with every cell width still >= 3*cutoff.
    for (Context* c : {actual.context.get(), expected.context.get()})
        c->setPeriodicBoxVectors(Vec3(3.4, 0, 0), Vec3(0.2, 3.3, 0), Vec3(0.1, 0.15, 3.5));
    compare(evaluate(*actual.context), evaluate(*expected.context), "triclinic box update");
    auto moved = positions();
    // Exchange spatial locations of heterogeneous, unbonded particles. Any
    // internal atom reorder must preserve parameter and exclusion ownership.
    std::swap(moved[5], moved[24]); std::swap(moved[9], moved[30]);
    actual.context->setPositions(moved); expected.context->setPositions(moved);
    compare(evaluate(*actual.context), evaluate(*expected.context), "heterogeneous spatial permutation");
    // Exercise integration and any reorder opportunities it creates, then compare
    // at identical coordinates rather than diverging trajectories. This does not
    // force or verify an internal reorder; the platform's interval may exceed 30 steps.
    actual.context->setVelocities(std::vector<Vec3>(p.size(), Vec3()));
    actual.integrator.step(30);
    moved = actual.context->getState(State::Positions).getPositions();
    expected.context->setPositions(moved);
    compare(evaluate(*actual.context), evaluate(*expected.context), "post-integration reorder opportunity");
}

void testSchedules(Platform& platform, const std::string& precision, bool dispersion) {
    auto p = atoms();
    PerturbSystem cached(platform, precision, p, true, true, dispersion);
    PerturbSystem direct(platform, precision, p, false, true, dispersion);
    // Visit out of order and revisit an old row: cache must key REST2 and invalidate
    // both per-particle constants and dispersion coefficients on updates.
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) {
            p[2].qa += 0.21; p[2].ea *= 1.8; p[6].rest = false;
            cached.update(p); direct.update(p);
        }
        for (int row : {1, 3, 0, 2, 1, 3}) {
            cached.context->setParameter("replica_id", row);
            direct.weights(schedule[row]);
            compare(evaluate(*cached.context), evaluate(*direct.context), "schedule/global equivalence", 3e-4, 3e-4, 1e-5);
        }
    }
    for (double invalid : {-1.0, 0.5, double(schedule.size()), std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try {
            cached.context->setParameter("replica_id", invalid);
            evaluate(*cached.context);
        }
        catch (const std::exception& e) {
            check(std::string(e.what()).find("replica_id") != std::string::npos,
                  "replica rejected for wrong reason: "+std::string(e.what()));
            rejected = true;
        }
        check(rejected, "invalid runtime replica_id was accepted");
    }
}

void testLazyTail(Platform& platform, const std::string& precision) {
    auto p = atoms();
    PerturbSystem actual(platform, precision, p, false, true, true);
    PerturbSystem withoutTail(platform, precision, p, false, true, false);
    Oracle expected(platform, precision, p);
    Weights l = schedule[1];
    actual.weights(l); withoutTail.weights(l);
    const double tail = evaluate(*actual.context).getPotentialEnergy()-evaluate(*withoutTail.context).getPotentialEnergy();
    l[0] += 0.11; l[2] -= 0.07;
    actual.weights(l); withoutTail.weights(l);
    actual.context->getState(State::Forces);
    near(evaluate(*actual.context).getPotentialEnergy()-evaluate(*withoutTail.context).getPotentialEnergy(),
         tail, 3e-4, 1e-5, "charge-only updates preserve the cached LJ tail");
    l[3] = l[4] = 0;
    actual.weights(l); withoutTail.weights(l); expected.update(p, l);
    // An undefined energy-only dispersion constant must not prevent evaluating
    // forces, or reciprocal-only energy (which contains no LJ tail). Compare
    // reciprocal terms within the same CuPO splitting: Prolate and stock Ewald
    // have different decompositions, even though their full forces should agree.
    compare(evaluate(*actual.context, reciprocalMask), evaluate(*withoutTail.context, reciprocalMask),
            "undefined tail reciprocal-only evaluation", 3e-4, 3e-4, 1e-5);
    const auto force = actual.context->getState(State::Forces).getForces();
    const auto reference = expected.context->getState(State::Forces).getForces();
    for (size_t i = 0; i < force.size(); ++i) for (int d = 0; d < 3; ++d)
        near(force[i][d], reference[i][d], 0.08, 0.008, "undefined tail force-only evaluation");
    // For a Coulomb-only parameter set both endpoint tails are identically zero;
    // the empty LJ contribution has no undefined normalization to evaluate.
    for (auto& atom : p) atom.ea = atom.eb = 0;
    actual.update(p); expected.update(p, l);
    compare(evaluate(*actual.context), evaluate(*expected.context), "zero epsilon tail with zero LJ lambdas");
}

void rejectedContext(Platform& platform, const std::string& precision,
                     const std::function<void(PerturbNonbondedForce&)>& modify,
                     const std::string& diagnostic) {
    System system;
    addMasses(system, atoms().size());
    auto* f = new PerturbNonbondedForce();
    f->setBackend(PerturbNonbondedForce::CuPO);
    system.addForce(f);
    configure(*f, atoms(), false, true);
    modify(*f);
    VerletIntegrator integrator(0.001);
    try {
        Context context(system, integrator, platform, properties(precision));
        context.setPositions(positions());
        evaluate(context);
    }
    catch (const std::exception& e) {
        check(std::string(e.what()).find(diagnostic) != std::string::npos,
              "configuration rejected for wrong reason (expected '"+diagnostic+"'): "+e.what());
        return;
    }
    throw std::runtime_error("Unsupported configuration accepted: "+diagnostic);
}
// The graph switch is read by a fresh Context. Keep it set for the whole run,
// and restore the caller's setting (including an originally unset variable), so
// the independent oracle/rejection suite can still run under either global mode.
class ScopedEnvironment {
    std::string name;
    bool hadValue;
    std::string previous;
public:
    ScopedEnvironment(const std::string& name, const char* value) : name(name) {
        const char* oldValue = std::getenv(name.c_str());
        hadValue = oldValue != nullptr;
        if (hadValue) previous = oldValue;
#ifdef _WIN32
        check(_putenv_s(name.c_str(), value) == 0, "setting "+name);
#else
        check(setenv(name.c_str(), value, 1) == 0, "setting "+name);
#endif
    }
    ~ScopedEnvironment() {
#ifdef _WIN32
        _putenv_s(name.c_str(), hadValue ? previous.c_str() : "");
#else
        if (hadValue) setenv(name.c_str(), previous.c_str(), 1);
        else unsetenv(name.c_str());
#endif
    }
};

struct GraphSample {
    std::string label;
    int types;
    State state;
};

void sampleGraphFlags(Context& context, const std::string& label, std::vector<GraphSample>& samples) {
    // Four visits per key allow two eager slot warmups, capture, then replay,
    // including after updates that invalidate all slots. Interleave E, F, F+E
    // and group selections to catch stale output or incorrectly shared keys.
    // The unselected group and positions-only requests must not execute a graph.
    for (int repeat = 0; repeat < 4; ++repeat) {
        for (int groups : {directMask|reciprocalMask, reciprocalMask, directMask, 1<<3}) {
            for (int types : {int(State::Energy), int(State::Forces), int(State::Forces|State::Energy)}) {
                const std::string key = label+" repeat="+std::to_string(repeat)+
                    " groups="+std::to_string(groups)+" types="+std::to_string(types);
                samples.push_back({key, types, context.getState(types, false, groups)});
            }
        }
        samples.push_back({label+" neither flag "+std::to_string(repeat), State::Positions,
                           context.getState(State::Positions)});
    }
}

std::vector<GraphSample> graphSamples(Platform& platform, const std::string& precision,
                                     bool enabled, bool cached) {
    ScopedEnvironment mode("PERTURB_CUPO_CUDA_GRAPH", enabled ? "1" : "0");
    auto p = atoms();
    // Start triclinic: CuPO specializes geometry at Context creation and does
    // not support switching from an orthorhombic to a triclinic cell later.
    // Cached mode also exercises the host-side, volume-dependent LJ tail.
    PerturbSystem actual(platform, precision, p, cached, true, cached, true);
    Context& context = *actual.context;
    std::vector<GraphSample> samples;
    // Exceed the native 50-evaluation global warmup before testing individual
    // graph slots. Compare every warmup result as well, including first capture.
    for (int repeat = 0; repeat < 60; ++repeat)
        samples.push_back({"warmup "+std::to_string(repeat), State::Forces|State::Energy, evaluate(context)});
    sampleGraphFlags(context, "initial", samples);
    for (int row : {1, 3, 2, 0, 1}) {
        if (cached) context.setParameter("replica_id", row);
        else actual.weights(schedule[row]);
        // Visit out of order, change only REST2, then revisit old lambda values.
        // Consecutive identical F+E calls exercise steady-state replay as well.
        for (int repeat = 0; repeat < 4; ++repeat)
            samples.push_back({"lambda row="+std::to_string(row)+" repeat="+std::to_string(repeat),
                               State::Forces|State::Energy, evaluate(context)});
    }
    sampleGraphFlags(context, "changed lambda", samples);

    p[5].qa += 0.17; p[5].qb -= 0.12; p[5].ea *= 1.3; p[5].sb += 0.025;
    p[8].dummy = !p[8].dummy; p[8].rest = !p[8].rest;
    actual.update(p);
    sampleGraphFlags(context, "updated particle parameters", samples);
    if (cached) context.setParameter("replica_id", 3);
    else actual.weights(schedule[3]);
    sampleGraphFlags(context, "updated parameters and REST2", samples);

    // Change only the tilt first (constant determinant), then the volume, and
    // restore the original cell. Already captured graph keys must use fresh
    // geometry, reciprocal plans, net-charge background and dispersion energy.
    context.setPeriodicBoxVectors(Vec3(3.2, 0, 0), Vec3(0.25, 3.2, 0), Vec3(0.15, 0.2, 3.2));
    sampleGraphFlags(context, "tilt only", samples);
    context.setPeriodicBoxVectors(Vec3(3.4, 0, 0), Vec3(0.2, 3.3, 0), Vec3(0.1, 0.15, 3.5));
    sampleGraphFlags(context, "changed volume", samples);
    context.setPeriodicBoxVectors(Vec3(3.2, 0, 0), Vec3(0.1, 3.2, 0), Vec3(0.05, 0.1, 3.2));
    sampleGraphFlags(context, "restored box", samples);

    auto moved = positions();
    std::swap(moved[5], moved[24]); std::swap(moved[9], moved[30]);
    context.setPositions(moved);
    sampleGraphFlags(context, "spatial permutation", samples);

    // Identical seeded velocities and deterministic Verlet integration compare
    // actual trajectories, not just forces at coordinates copied between modes.
    // This creates reorder opportunities but does not assert an internal reorder.
    context.setVelocitiesToTemperature(50.0, 202405);
    const int trajectoryTypes = State::Positions|State::Velocities|State::Forces|State::Energy;
    samples.push_back({"seeded initial state", trajectoryTypes, context.getState(trajectoryTypes)});
    for (int steps : {1, 9, 20}) {
        actual.integrator.step(steps);
        samples.push_back({"trajectory block="+std::to_string(steps), trajectoryTypes,
                           context.getState(trajectoryTypes)});
    }
    sampleGraphFlags(context, "post integration", samples);
    return samples;
}

void testGraphParity(Platform& platform, const std::string& precision) {
    // Numerical parity is deliberately independent of diagnostic stderr. Run
    // with PERTURB_CUPO_GRAPH_TRACE=1 externally to inspect capture/replay usage;
    // there is no public graph-counter API and parity alone cannot prove capture.
    for (bool cached : {false, true}) {
        const auto eager = graphSamples(platform, precision, false, cached);
        const auto graph = graphSamples(platform, precision, true, cached);
        check(graph.size() == eager.size(), "graph/eager sample count");
        for (size_t i = 0; i < eager.size(); ++i) {
            const auto& a = graph[i];
            const auto& b = eager[i];
            const std::string label = std::string(cached ? "graph cached " : "graph globals ")+a.label;
            check(a.label == b.label && a.types == b.types, label+" sample ordering");
            // Same kernel/splitting, unlike the stock PME oracle: use much
            // tighter tolerances, but allow FP32 reduction-order differences.
            if (a.types & State::Energy)
                near(a.state.getPotentialEnergy(), b.state.getPotentialEnergy(), 3e-4, 1e-5, label+" energy");
            if (a.types & State::Forces) {
                const auto& af = a.state.getForces();
                const auto& bf = b.state.getForces();
                check(af.size() == bf.size(), label+" force count");
                double error2 = 0, norm2 = 0;
                for (size_t j = 0; j < af.size(); ++j) for (int d = 0; d < 3; ++d) {
                    near(af[j][d], bf[j][d], 3e-4, 2e-5,
                         label+" force "+std::to_string(j)+":"+std::to_string(d));
                    error2 += std::pow(af[j][d]-bf[j][d], 2);
                    norm2 += bf[j][d]*bf[j][d];
                }
                check(std::sqrt(error2/std::max(1.0, norm2)) < 1e-5, label+" force RMS relative error");
            }
            if (a.types & State::Positions) {
                const auto& ap = a.state.getPositions();
                const auto& bp = b.state.getPositions();
                check(ap.size() == bp.size(), label+" position count");
                for (size_t j = 0; j < ap.size(); ++j) for (int d = 0; d < 3; ++d)
                    near(ap[j][d], bp[j][d], 2e-6, 1e-6, label+" position "+std::to_string(j)+":"+std::to_string(d));
            }
            if (a.types & State::Velocities) {
                const auto& av = a.state.getVelocities();
                const auto& bv = b.state.getVelocities();
                check(av.size() == bv.size(), label+" velocity count");
                for (size_t j = 0; j < av.size(); ++j) for (int d = 0; d < 3; ++d)
                    near(av[j][d], bv[j][d], 3e-5, 2e-5, label+" velocity "+std::to_string(j)+":"+std::to_string(d));
            }
        }
    }
}

// Integrator::context is protected specifically for integrator implementations.
// This test-only subclass exposes the CUDA context without changing plugin APIs.
class ReorderTestIntegrator : public CustomIntegrator {
public:
    ReorderTestIntegrator() : CustomIntegrator(0.0001) {}
    CudaContext& cudaContext() {
        auto* data = static_cast<CudaPlatform::PlatformData*>(context->getPlatformData());
        check(data->contexts.size() == 1, "reorder test requires one CUDA device");
        return *data->contexts[0];
    }
};
class ReorderCounter : public ComputeContext::ReorderListener {
public:
    int count = 0;
    void execute() override { ++count; }
};

void testDeviceCharges(Platform& platform, const std::string& precision) {
    // Non-power-of-two, multi-block reduction; heterogeneous flags and a changed
    // input permutation. The expected arithmetic is independent of prepare().
    const int n = 777;
    System system;
    addMasses(system, n);
    ReorderTestIntegrator integrator;
    Context context(system, integrator, platform, properties(precision));
    CudaContext& cu = integrator.cudaContext();
    ContextSelector selector(cu);
    PerturbNonbondedPlugin::CupoChargePreparer preparer(cu, n);
    const CUdeviceptr address = preparer.getCharges().getDevicePointer();
    std::vector<PerturbNonbondedPlugin::CupoPerturb::Particle> p;
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) {
        p.push_back({0.03+0.071*(i%11), 0.3, 0.2, -0.17+0.057*(i%7), 0.4, 0.1,
                     i%3 == 0, i%5 == 0});
        order[i] = i;
    }
    auto rows = schedule;
    rows.push_back({{2, -3, 4, 0.1, 1.7, 0}});
    rows.push_back({{0, 0, 0, 0.1, 1.7, 1}});
    for (int phase = 0; phase < 3; ++phase) {
        if (phase == 1) std::reverse(order.begin(), order.end());
        if (phase == 2) { p[15].qA += 0.17; p[16].dummy = !p[16].dummy; p[17].rest2 = !p[17].rest2; }
        preparer.uploadEndpoints(p, order);
        for (const auto& l : rows) {
            preparer.compute(l);
            int invalid = -1;
            double sums[2];
            preparer.downloadStatusAsync(&invalid);
            preparer.downloadSumsAsync(sums);
            check(cuStreamSynchronize(cu.getCurrentStream()) == CUDA_SUCCESS, "charge preparation stream");
            check(invalid == 0, "valid device charges rejected");
            std::vector<float> q;
            preparer.getCharges().download(q); // test-only full download; production never does this.
            double sumQ = 0, sumQ2 = 0;
            for (int i = 0; i < n; ++i) {
                const auto& atom = p[order[i]];
                const double qc = atom.dummy ? 0 : 0.5*(atom.qA+atom.qB);
                const float expected = static_cast<float>(std::sqrt(atom.rest2 ? l[5] : 1)*
                    (l[0]*atom.qA+l[1]*atom.qB+l[2]*qc));
                near(q[i], expected, 0, 0, "exact device FP32 effective charge");
                sumQ += double(expected);
                sumQ2 += double(expected)*double(expected);
            }
            near(sums[0], sumQ, 1e-12, 2e-14, "GPU sum(q)");
            near(sums[1], sumQ2, 1e-12, 2e-14, "GPU sum(q*q) from stored FP32 weights");
            check(preparer.getCharges().getDevicePointer() == address, "charge pointer changed");
        }
    }
    p[0].qA = std::numeric_limits<float>::max();
    preparer.uploadEndpoints(p, order);
    preparer.compute({{2, 0, 0, 1, 0, 1}});
    int invalid = 0;
    preparer.downloadStatusAsync(&invalid);
    check(cuStreamSynchronize(cu.getCurrentStream()) == CUDA_SUCCESS, "overflow validation stream");
    check(invalid == 1, "derived device charge overflow was not rejected");
    std::vector<float> safe;
    preparer.getCharges().download(safe);
    for (float q : safe) check(std::isfinite(q), "invalid update left a nonfinite device-column value");
}

std::vector<GraphSample> graphEnergySamples(Platform& platform, const std::string& precision, bool enabled) {
    ScopedEnvironment mode("PERTURB_CUPO_CUDA_GRAPH", enabled ? "1" : "0");
    auto p = atoms();
    // Equivalent unbonded particles permit a real OpenMM spatial permutation;
    // keep the remaining particles heterogeneous and retain all exclusions.
    p[24] = p[5]; p[30] = p[9];
    System system;
    addMasses(system, p.size(), true);
    auto* force = new PerturbNonbondedForce();
    force->setBackend(PerturbNonbondedForce::CuPO);
    system.addForce(force);
    configure(*force, p, false, true);
    force->setUseDispersionCorrection(true);
    // OpenMM's reorder routine is gated on its native nonbonded cutoff utility.
    // CuPO has its own neighbor lists, so enable that utility with a zero-energy
    // force. This contributes nothing and introduces no extra particle groups.
    auto* reorderForce = new CustomNonbondedForce("0");
    system.addForce(reorderForce);
    reorderForce->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
    reorderForce->setCutoffDistance(cutoff);
    for (size_t i = 0; i < p.size(); ++i) reorderForce->addParticle({});
    // Stock Verlet's kinetic-energy calculation requests forces even for
    // getState(Energy). Full-step velocity Verlet with an explicitly force-free
    // kinetic expression exercises the genuinely energy-only graph keys instead.
    ReorderTestIntegrator integrator;
    integrator.addComputePerDof("v", "v+0.5*dt*f/m");
    integrator.addComputePerDof("x", "x+dt*v");
    integrator.addComputePerDof("v", "v+0.5*dt*f/m");
    integrator.setKineticEnergyExpression("0.5*m*v*v");
    Context context(system, integrator, platform, properties(precision));
    context.setPositions(positions());
    context.setVelocities(std::vector<Vec3>(p.size(), Vec3()));
    std::vector<GraphSample> samples;
    for (int repeat = 0; repeat < 60; ++repeat)
        samples.push_back({"energy warmup "+std::to_string(repeat), State::Energy,
                           context.getState(State::Energy, false, directMask|reciprocalMask)});
    const auto sample = [&](const std::string& label) {
        // Two eager slot warmups, capture and replay, including after invalidation.
        for (int repeat = 0; repeat < 4; ++repeat)
            for (int groups : {directMask|reciprocalMask, reciprocalMask, directMask})
                samples.push_back({label+" repeat="+std::to_string(repeat)+" groups="+std::to_string(groups),
                                   State::Energy, context.getState(State::Energy, false, groups)});
    };
    sample("energy initial");
    CudaContext& cu = integrator.cudaContext();
    auto* reorderCounter = new ReorderCounter();
    cu.addReorderListener(reorderCounter); // CUDA context owns the listener.
    const auto oldOrder = cu.getAtomIndex();
    auto moved = positions();
    std::swap(moved[5], moved[24]); std::swap(moved[9], moved[30]);
    context.setPositions(moved);
    {
        ContextSelector selector(cu);
        cu.forceReorder();
        cu.reorderAtoms();
    }
    check(reorderCounter->count > 0, "forced reorder did not notify listeners");
    check(cu.getAtomIndex() != oldOrder, "forced reorder did not change the atom permutation");
    bool nonidentity = false;
    for (size_t i = 0; i < p.size(); ++i)
        nonidentity |= cu.getAtomIndex()[i] != int(i);
    check(nonidentity, "forced reorder left an identity atom permutation");
    sample("energy after verified reorder");
    for (int repeat = 0; repeat < 4; ++repeat)
        samples.push_back({"verified reorder forces "+std::to_string(repeat),
                           State::Forces|State::Energy, evaluate(context)});
    for (int k = 0; k < 6; ++k) context.setParameter(names[k], schedule[1][k]);
    sample("energy changed globals");
    p[5].qa += 0.17; p[5].qb -= 0.12; p[5].ea *= 1.3; p[5].sb += 0.025;
    const auto& a = p[5];
    force->setParticleParameters(5, a.qa, a.sa, a.ea, a.qb, a.sb, a.eb, a.dummy, a.rest);
    force->updateParametersInContext(context);
    sample("energy updated particles");
    context.setPeriodicBoxVectors(Vec3(3.2, 0, 0), Vec3(0.25, 3.2, 0), Vec3(0.15, 0.2, 3.2));
    sample("energy tilt only");
    context.setPeriodicBoxVectors(Vec3(3.4, 0, 0), Vec3(0.2, 3.3, 0), Vec3(0.1, 0.15, 3.5));
    sample("energy changed volume");
    return samples;
}

void testGraphEnergyParity(Platform& platform, const std::string& precision) {
    const auto eager = graphEnergySamples(platform, precision, false);
    const auto graph = graphEnergySamples(platform, precision, true);
    check(graph.size() == eager.size(), "energy-only graph/eager sample count");
    for (size_t i = 0; i < eager.size(); ++i) {
        check(graph[i].label == eager[i].label && graph[i].types == eager[i].types,
              "energy-only graph/eager sample ordering");
        if (graph[i].types & State::Forces)
            compare(graph[i].state, eager[i].state, "graph "+graph[i].label, 3e-4, 3e-4, 1e-5);
        else
            near(graph[i].state.getPotentialEnergy(), eager[i].state.getPotentialEnergy(), 3e-4, 1e-5,
                 "graph "+graph[i].label);
    }
}

void testBondedOverlapParity(Platform& platform, const std::string& precision) {
    std::vector<GraphSample> immediate, deferred;
    {
        ScopedEnvironment off("PERTURB_CUPO_BONDED_OVERLAP", "0");
        immediate = graphSamples(platform, precision, true, false);
    }
    {
        ScopedEnvironment on("PERTURB_CUPO_BONDED_OVERLAP", "1");
        deferred = graphSamples(platform, precision, true, false);
    }
    check(immediate.size() == deferred.size(), "overlap sample count");
    for (size_t i = 0; i < immediate.size(); ++i) {
        const auto& a = immediate[i]; const auto& b = deferred[i];
        check(a.label == b.label && a.types == b.types, "overlap sample identity");
        if (a.types & State::Energy)
            near(a.state.getPotentialEnergy(), b.state.getPotentialEnergy(), 3e-4, 1e-5, "overlap energy "+a.label);
        if (a.types & State::Forces)
            for (size_t j = 0; j < a.state.getForces().size(); ++j) for (int d = 0; d < 3; ++d)
                near(a.state.getForces()[j][d], b.state.getForces()[j][d], 3e-4, 2e-5, "overlap force "+a.label);
        if (a.types & State::Positions)
            for (size_t j = 0; j < a.state.getPositions().size(); ++j) for (int d = 0; d < 3; ++d)
                near(a.state.getPositions()[j][d], b.state.getPositions()[j][d], 3e-5, 2e-5, "overlap position "+a.label);
        if (a.types & State::Velocities)
            for (size_t j = 0; j < a.state.getVelocities().size(); ++j) for (int d = 0; d < 3; ++d)
                near(a.state.getVelocities()[j][d], b.state.getVelocities()[j][d], 3e-5, 2e-5, "overlap velocity "+a.label);
    }
}

void testGraphEnvironmentRejections(Platform& platform, const std::string& precision) {
    ScopedEnvironment graph("PERTURB_CUPO_CUDA_GRAPH", "0");
    ScopedEnvironment trace("PERTURB_CUPO_GRAPH_TRACE", "0");
    for (const char* name : {"PERTURB_CUPO_CUDA_GRAPH", "PERTURB_CUPO_GRAPH_TRACE", "PERTURB_CUPO_BONDED_OVERLAP"}) {
        for (const char* value : {"", "true", "2", "-1"}) {
#ifdef _WIN32
            // _putenv_s(name, "") unsets the variable rather than storing empty.
            if (std::string(value).empty()) continue;
#endif
            ScopedEnvironment invalid(name, value);
            const std::string diagnostic = std::string(name)+" must be 0 or 1";
            bool rejected = false;
            try {
                PerturbSystem actual(platform, precision, atoms());
            }
            catch (const std::exception& e) {
                check(std::string(e.what()).find(diagnostic) != std::string::npos,
                      "invalid graph control rejected for wrong reason: "+std::string(e.what()));
                rejected = true;
            }
            check(rejected, std::string("invalid graph control accepted: ")+name+"='"+value+"'");
        }
    }
}

void testRejections(Platform& platform, const std::string& precision) {
    for (auto method : {PerturbNonbondedForce::NoCutoff, PerturbNonbondedForce::CutoffNonPeriodic,
                        PerturbNonbondedForce::CutoffPeriodic, PerturbNonbondedForce::Ewald,
                        PerturbNonbondedForce::LJPME})
        rejectedContext(platform, precision, [=](PerturbNonbondedForce& f) { f.setNonbondedMethod(method); }, "requires PME");
    rejectedContext(platform, "double", [](PerturbNonbondedForce&) {}, "single or mixed");
    rejectedContext(platform, precision, [](PerturbNonbondedForce& f) { f.setLJForceGroup(3); }, "LJ force group");
    rejectedContext(platform, precision, [](PerturbNonbondedForce& f) { f.setDirectSpaceForceGroup(3); }, "direct force group");
    rejectedContext(platform, precision, [](PerturbNonbondedForce& f) { f.setPMEParameters(2.5, 32, 32, 32); }, "pinned PME");
    rejectedContext(platform, precision, [](PerturbNonbondedForce& f) { f.setPMEParameters(0, 32, 32, 32); }, "pinned PME");
    rejectedContext(platform, precision, [](PerturbNonbondedForce& f) { f.setPMEParameters(2.5, 0, 0, 0); }, "pinned PME");
    rejectedContext(platform, precision, [](PerturbNonbondedForce& f) {
        f.setExceptionsUsePeriodicBoundaryConditions(false);
    }, "setExceptionsUsePeriodicBoundaryConditions");
    rejectedContext(platform, precision, [](PerturbNonbondedForce& f) {
        f.setUseDispersionCorrection(true);
        f.setGlobalParameterDefaultValue(3, 0);
        f.setGlobalParameterDefaultValue(4, 0);
    }, "lambdaA_vdw+lambdaB_vdw");
    auto p = atoms();
    p[0].qa = 2; // finite endpoints/lambda, but their effective product can overflow FP32
    PerturbSystem actual(platform, precision, p);
    const State initial = evaluate(*actual.context);
    actual.context->setParameter(names[0], std::numeric_limits<float>::max());
    bool rejected = false;
    try { evaluate(*actual.context); }
    catch (const std::exception& e) {
        check(std::string(e.what()).find("effective charge is not finite and representable in FP32") != std::string::npos,
              "derived charge rejected for wrong reason: "+std::string(e.what()));
        rejected = true;
    }
    check(rejected, "derived effective-charge overflow accepted");
    actual.context->setParameter(names[0], schedule[0][0]);
    compare(evaluate(*actual.context), initial, "recovery after numerical charge rejection", 3e-4, 3e-4, 1e-5);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string precision = argc > 1 ? argv[1] : "single";
        check(precision == "single" || precision == "mixed", "usage: TestCudaCupoPerturbNonbondedForce [single|mixed]");
        registerPerturbNonbondedCudaKernelFactories();
        Platform& platform = Platform::getPlatformByName("CUDA");
        testDeviceCharges(platform, precision);
        testOracle(platform, precision, true);
        testOracle(platform, precision, false);
        testSchedules(platform, precision, false);
        testSchedules(platform, precision, true);
        testLazyTail(platform, precision);
        testGraphParity(platform, precision);
        testGraphEnergyParity(platform, precision);
        testBondedOverlapParity(platform, precision);
        testGraphEnvironmentRejections(platform, precision);
        testRejections(platform, precision);
        std::cout << "CuPO perturb CUDA tests passed (" << precision << ", splitting="
                  << (std::getenv("PERTURB_CUPO_SPLITTING") ? std::getenv("PERTURB_CUPO_SPLITTING") : "prolate")
                  << ")" << std::endl;
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "CuPO perturb CUDA test failed: " << e.what() << std::endl;
        return 1; // Missing GPU/runtime is a failure, never silently reported as a pass.
    }
}
