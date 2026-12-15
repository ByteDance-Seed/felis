// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

// CPU-only regression tests: no OpenMM, CUDA, or CuPO runtime required.
#include "CupoPerturbModel.h"
#include <algorithm>
#include <iostream>
#include <sstream>

using namespace PerturbNonbondedPlugin::CupoPerturb;

namespace {
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
void near(double actual, double expected, const std::string& what, double tol=2e-7) {
    if (!std::isfinite(actual) || std::abs(actual-expected) > tol*std::max(1.0, std::abs(expected))) {
        std::ostringstream s;
        s << what << ": expected " << expected << ", got " << actual;
        throw std::runtime_error(s.str());
    }
}
template<class F> void rejects(F f, const std::string& what) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument: "+what);
}

void testPreparation() {
    const Lambdas l = {{0.7, -0.2, 0.9, 0.35, 0.8, 0.36}};
    const Particle base = {0.8, 0.31, 0.7, -0.3, 0.42, 0.2, false, false};
    for (bool dummy : {false, true}) for (bool rest : {false, true}) {
        Particle p = base;
        p.dummy = dummy;
        p.rest2 = rest;
        const Record r = prepare(p, l);
        const double q = 0.7*0.8 + (-0.2)*(-0.3) + (dummy ? 0 : 0.9*0.25);
        near(r[0], q*(rest ? 0.6 : 1), "charge, dummy, REST2");
        near(r[1], 0.31, "sigmaA unchanged");
        near(r[2], 0.7*(rest ? 0.36 : 1), "epsilonA REST2");
        near(r[3], 0.42, "sigmaB unchanged");
        near(r[4], 0.2*(rest ? 0.36 : 1), "epsilonB REST2");
        near(r[5], dummy ? 1 : 0, "dummy flag");
        const auto ljOnly = prepareLJRecord(p, l[5]);
        check(ljOnly[0] == 0, "host LJ schema must not compute effective charges");
        for (size_t column = 1; column < r.size(); ++column)
            check(ljOnly[column] == r[column], "non-charge columns retain the original preparation law");
    }
    // Expand every charge cross term independently, rather than multiplying the
    // same effective-charge expression as prepare(). This catches endpoint-only PME.
    Particle a = base, b = {-0.5, 0.2, 0.3, 0.9, 0.4, 0.8, false, true};
    const double qa[3] = {a.qA, a.qB, (a.qA+a.qB)/2};
    const double qb[3] = {b.qA, b.qB, (b.qA+b.qB)/2};
    double expanded = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) expanded += l[i]*l[j]*qa[i]*qb[j]*0.6;
    near(double(prepare(a, l)[0])*prepare(b, l)[0], expanded, "all nine charge cross terms");
    a.rest2 = true;
    near(double(prepare(a, l)[0])*prepare(b, l)[0], expanded*0.6, "REST2 solute-solute product");
    Lambdas zeroRest = l;
    zeroRest[5] = 0;
    const Record zero = prepare(a, zeroRest);
    near(zero[0], 0, "zero REST2 charge");
    near(zero[2], 0, "zero REST2 epsilon");
    // Lambdas need not sum to one and may be negative (except REST2).
    const Lambdas independent = {{2, 3, 4, -0.2, 1.7, 1}};
    near(prepare(base, independent)[0], 1.7, "charge weights are not normalized");
    check(prepare(base, independent)[0] != prepare(base, {{2.0/9, 3.0/9, 4.0/9, -0.2, 1.7, 1}})[0],
          "normalizing charge lambdas must change the Hamiltonian");
}

// Explicit unordered particle-pair sum INCLUDING self pairs. This intentionally
// preserves the historical class-average convention, not N*(N-1)/2 averaging.
double explicitTail(const std::vector<Particle>& p, double rest, bool endB, double cutoff) {
    if (p.empty()) return 0;
    double integral = 0;
    for (size_t i = 0; i < p.size(); ++i) for (size_t j = i; j < p.size(); ++j) {
        const double si = endB ? p[i].sigmaB : p[i].sigmaA;
        const double sj = endB ? p[j].sigmaB : p[j].sigmaA;
        const double ei = (endB ? p[i].epsilonB : p[i].epsilonA)*(p[i].rest2 ? rest : 1);
        const double ej = (endB ? p[j].epsilonB : p[j].epsilonA)*(p[j].rest2 ? rest : 1);
        const double s6 = std::pow((si+sj)/2, 6);
        integral += std::sqrt(ei*ej)*(s6*s6/(9*std::pow(cutoff, 9))-s6/(3*std::pow(cutoff, 3)));
    }
    const double n = p.size();
    return 8*std::acos(-1.0)*n*n*integral/(n*(n+1)/2);
}

void testTails() {
    const Particle a = {0.1, 0.27, 0.8, -0.2, 0.36, 0.4, false, true};
    const Particle b = {0.9, 0.32, 0.2, 0.3, 0.41, 1.1, true, false};
    const Particle c = {0, 0.18, 0, 0, 0.22, 0, false, true};
    std::vector<Particle> particles = {a, b, a, c, b, a}; // duplicate and zero-epsilon classes
    for (double rest : {0.0, 0.25, 1.0, 1.6}) for (bool endB : {false, true}) {
        const double expected = explicitTail(particles, rest, endB, 0.8);
        near(endpointTail(particles, rest, endB, 0.8), expected, "explicit class/pair tail", 1e-13);
        std::reverse(particles.begin(), particles.end());
        near(endpointTail(particles, rest, endB, 0.8), expected, "class order independence", 1e-13);
    }
    near(endpointTail({}, 1, false, 0.8), 0, "empty tail");
    near(endpointTail({a}, 0.4, false, 0.8), explicitTail({a}, 0.4, false, 0.8), "one-particle self class", 1e-13);
    const Lambdas l = {{0.1, 0.3, 0.7, 0.2, 0.7, 0.45}};
    const double expected = (0.2*explicitTail(particles, 0.45, false, 0.8)+
                             0.7*explicitTail(particles, 0.45, true, 0.8))/0.9;
    near(tailCoefficient(particles, l, 0.8), expected, "weighted endpoint tails", 1e-13);
    EndpointTailCache cache;
    for (int i = 0; i < 96; ++i) {
        Lambdas window = l;
        window[3] = (i+1)/97.0; window[4] = 1-window[3];
        near(cache.coefficient(particles, window, 0.8), tailCoefficient(particles, window, 0.8),
             "cached endpoint mixture", 1e-13);
    }
    check(cache.getPreparationCount() == 1, "96 windows prepare endpoints once");
    auto changed = l; changed[0] = 0.9;
    cache.coefficient(particles, changed, 0.8);
    check(cache.getPreparationCount() == 1, "charge-only retains endpoint cache");
    changed[5] = 0.75;
    near(cache.coefficient(particles, changed, 0.8), tailCoefficient(particles, changed, 0.8), "REST key", 1e-13);
    check(cache.getPreparationCount() == 2, "REST change prepares endpoints");
    near(cache.coefficient(particles, changed, 0.9), tailCoefficient(particles, changed, 0.9), "cutoff key", 1e-13);
    check(cache.getPreparationCount() == 3, "cutoff change prepares endpoints");
    auto edited = particles; edited[0].epsilonA *= 2;
    cache.clear();
    near(cache.coefficient(edited, changed, 0.9), tailCoefficient(edited, changed, 0.9), "particle invalidation", 1e-13);
    check(cache.getPreparationCount() == 4, "explicit parameter invalidation");
    Lambdas scaled = l;
    scaled[3] *= 3;
    scaled[4] *= 3;
    near(tailCoefficient(particles, scaled, 0.8), expected, "legacy tail weight denominator", 1e-13);
    Schedules schedules;
    for (size_t i = 0; i < 6; ++i) schedules[lambdaNames()[i]] = {l[i], l[i]};
    schedules["rest2_scale"] = {0.25, 0.81};
    auto rows = validateSchedules(schedules);
    const double first = tailCoefficient(particles, rows[0], 0.8);
    const double second = tailCoefficient(particles, rows[1], 0.8);
    check(std::abs(first-second) > 1e-3, "schedule-specific REST2 tails must differ");
    for (int i = 0; i < 2; ++i)
        near(tailCoefficient(particles, rows[i], 0.8),
             (0.2*explicitTail(particles, rows[i][5], false, 0.8)+
              0.7*explicitTail(particles, rows[i][5], true, 0.8))/0.9,
             "schedule REST2 explicit oracle", 1e-13);
    near(tailCoefficient(particles, rows[0], 0.8), first, "tail has no mutable REST2 state", 1e-13);
    scaled[3] = scaled[4] = 0;
    rejects([&] { tailCoefficient(particles, scaled, 0.8); }, "zero LJ-lambda denominator");
    scaled[3] = 0.5; scaled[4] = -0.5;
    rejects([&] { tailCoefficient(particles, scaled, 0.8); }, "canceling LJ-lambda denominator");
    auto noLJ = particles;
    for (auto& p : noLJ) p.epsilonA = p.epsilonB = 0;
    near(tailCoefficient(noLJ, scaled, 0.8), 0, "zero endpoint tails bypass canceled denominator");
    scaled[3] = scaled[4] = 0;
    near(tailCoefficient(noLJ, scaled, 0.8), 0, "zero endpoint tails bypass zero denominator");
    near(tailCoefficient({}, scaled, 0.8), 0, "empty system tail with zero denominator");
}

void testValidation() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const Particle p = {0.8, 0.3, 0.2, -0.4, 0.4, 0.7, false, true};
    const Lambdas l = {{0.2, 0.3, 0.5, 0.4, 0.6, 0.8}};
    for (double bad : {nan, inf, -inf, 2.0*std::numeric_limits<float>::max()}) {
        rejects([&] { checkedFloat(bad); }, "FP32 finite range");
        for (int i = 0; i < 6; ++i) {
            Lambdas invalid = l; invalid[i] = bad;
            rejects([&] { prepare(p, invalid); }, "nonfinite/overflow lambda");
        }
        Particle invalid = p; invalid.qA = bad;
        rejects([&] { prepare(invalid, l); }, "invalid particle charge");
    }
    for (int i = 0; i < 4; ++i) {
        Particle invalid = p;
        double* fields[] = {&invalid.sigmaA, &invalid.epsilonA, &invalid.sigmaB, &invalid.epsilonB};
        *fields[i] = -0.1;
        rejects([&] { prepare(invalid, l); }, "negative LJ parameter");
        *fields[i] = nan;
        rejects([&] { prepare(invalid, l); }, "nonfinite LJ parameter");
    }
    Lambdas invalid = l; invalid[5] = -0.1;
    rejects([&] { prepare(p, invalid); }, "negative REST2");
    invalid = l; invalid[0] = std::numeric_limits<float>::max();
    Particle huge = p; huge.qA = 2;
    rejects([&] { prepare(huge, invalid); }, "derived charge FP32 overflow");
    huge = p; huge.epsilonA = std::numeric_limits<float>::max();
    invalid = l; invalid[5] = 2;
    rejects([&] { prepare(huge, invalid); }, "derived epsilon FP32 overflow");
    rejects([&] { prepareLJRecord(huge, invalid[5]); }, "host LJ derived epsilon FP32 overflow");
    rejects([&] { prepareLJRecord(p, -0.1); }, "host LJ negative REST2");
    Schedules s;
    rejects([&] { validateSchedules(s); }, "missing schedules");
    for (size_t i = 0; i < 6; ++i) s[lambdaNames()[i]] = {l[i], l[i]};
    auto rows = validateSchedules(s);
    check(rows.size() == 2 && rows[0] == l && rows[1] == l, "schedule transposition");
    for (const auto& name : lambdaNames()) {
        auto bad = s; bad.erase(name);
        rejects([&] { validateSchedules(bad); }, "missing lambda schedule");
        bad = s; bad[name].clear();
        rejects([&] { validateSchedules(bad); }, "empty lambda schedule");
        bad = s; bad[name].push_back(1);
        rejects([&] { validateSchedules(bad); }, "unequal schedule lengths");
        bad = s; bad[name][1] = nan;
        rejects([&] { validateSchedules(bad); }, "nonfinite schedule entry");
    }
    s["rest2_scale"][0] = -1;
    rejects([&] { validateSchedules(s); }, "negative schedule REST2");
    check(replicaIndex(0, 2) == 0 && replicaIndex(1, 2) == 1, "valid replica bounds");
    for (double bad : {-1.0, 0.5, 2.0, nan, inf, -inf})
        rejects([&] { replicaIndex(bad, 2); }, "invalid replica index");
    rejects([&] { replicaIndex(0, 0); }, "empty replica range");
    for (double bad : {0.0, -1.0, nan, inf})
        rejects([&] { endpointTail({p}, 1, false, bad); }, "invalid cutoff");
    for (double bad : {-1.0, nan, inf})
        rejects([&] { endpointTail({p}, bad, false, 0.8); }, "invalid tail REST2");
    check(ljExpression(false) == "0", "includeLJ false");
    check(ljExpression(true).find("lambdaA_vdw") != std::string::npos &&
          ljExpression(true).find("lambdaB_vdw") != std::string::npos,
          "both independent softcore lambdas present");
}
} // namespace

int main() {
    try {
        testPreparation();
        testTails();
        testValidation();
        std::cout << "CuPO perturb host model tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "CuPO perturb host model test failed: " << e.what() << std::endl;
        return 1;
    }
}
