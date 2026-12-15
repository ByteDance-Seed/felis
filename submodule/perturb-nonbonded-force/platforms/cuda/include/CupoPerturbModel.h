// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef PERTURB_CUPO_MODEL_H_
#define PERTURB_CUPO_MODEL_H_

// Host-side Hamiltonian preparation, intentionally independent of CUDA and OpenMM.
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PerturbNonbondedPlugin {
namespace CupoPerturb {

struct Particle {
    double qA, sigmaA, epsilonA, qB, sigmaB, epsilonB;
    bool dummy, rest2;
    bool operator==(const Particle& p) const {
        return qA == p.qA && sigmaA == p.sigmaA && epsilonA == p.epsilonA &&
               qB == p.qB && sigmaB == p.sigmaB && epsilonB == p.epsilonB &&
               dummy == p.dummy && rest2 == p.rest2;
    }
};
// qA, qB, qC, vdwA, vdwB, REST2. These are independent, not normalized weights.
using Lambdas = std::array<double, 6>;
using Schedules = std::map<std::string, std::vector<double>>;
inline const std::array<std::string, 6>& lambdaNames() {
    static const std::array<std::string, 6> names = {{"lambdaA_charge", "lambdaB_charge",
        "lambdaC_charge", "lambdaA_vdw", "lambdaB_vdw", "rest2_scale"}};
    return names;
}
inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument("PerturbNonbondedForce CuPO: " + message);
}
inline float checkedFloat(double value) {
    require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max(),
            "parameter is not finite and representable in FP32");
    return static_cast<float>(value);
}
inline void validate(const Particle& p) {
    for (double v : {p.qA, p.qB, p.sigmaA, p.sigmaB, p.epsilonA, p.epsilonB}) checkedFloat(v);
    require(p.sigmaA >= 0 && p.sigmaB >= 0 && p.epsilonA >= 0 && p.epsilonB >= 0,
            "sigma and epsilon must be nonnegative");
}
inline void validate(const Lambdas& l) {
    for (double v : l) checkedFloat(v);
    require(l[5] >= 0, "rest2_scale must be nonnegative");
}
inline std::vector<Lambdas> validateSchedules(const Schedules& schedules) {
    std::vector<Lambdas> result;
    const auto& names = lambdaNames();
    auto first = schedules.find(names[0]);
    require(first != schedules.end() && !first->second.empty(), "cache mode needs six nonempty lambda schedules");
    result.resize(first->second.size());
    for (size_t j = 0; j < names.size(); ++j) {
        auto it = schedules.find(names[j]);
        require(it != schedules.end() && it->second.size() == result.size(), "lambda schedule lengths differ");
        for (size_t i = 0; i < result.size(); ++i) result[i][j] = it->second[i];
    }
    for (const auto& l : result) validate(l);
    return result;
}
inline size_t replicaIndex(double value, size_t count) {
    require(std::isfinite(value) && value >= 0 && value < static_cast<double>(count) && std::floor(value) == value,
            "replica_id must be an integer within the lambda schedules");
    return static_cast<size_t>(value);
}
// q, sigmaA, epsilonA_scaled, sigmaB, epsilonB_scaled, dummy.
using Record = std::array<float, 6>;
inline Record prepare(const Particle& p, const Lambdas& l) {
    validate(p);
    validate(l);
    const double scale = p.rest2 ? l[5] : 1;
    const double qC = p.dummy ? 0 : 0.5*(p.qA+p.qB);
    const double q = std::sqrt(scale)*(l[0]*p.qA+l[1]*p.qB+l[2]*qC);
    return {{checkedFloat(q), checkedFloat(p.sigmaA), checkedFloat(p.epsilonA*scale),
             checkedFloat(p.sigmaB), checkedFloat(p.epsilonB*scale), p.dummy ? 1.0f : 0.0f}};
}

// CUDA frontend's non-charge columns. q is only a finite schema placeholder:
// the GPU field replaces column 0 through cupo_expression_update::d_column.
// Retain prepare() above as an independent host numerical oracle, not the CUDA path.
inline Record prepareLJRecord(const Particle& p, double rest2) {
    validate(p);
    require(std::isfinite(rest2) && rest2 >= 0, "rest2_scale must be nonnegative");
    const double scale = p.rest2 ? rest2 : 1;
    return {{0.0f, checkedFloat(p.sigmaA), checkedFloat(p.epsilonA*scale),
             checkedFloat(p.sigmaB), checkedFloat(p.epsilonB*scale), p.dummy ? 1.0f : 0.0f}};
}

// Preserve the legacy unswitched, homogeneous endpoint-tail convention. It is
// deliberately NOT the integral of the soft-core pair expression. Explicit REST2
// input avoids the legacy cache bug that read a mutable member instead.
inline double endpointTail(const std::vector<Particle>& particles, double rest2, bool endpointB, double cutoff) {
    require(std::isfinite(cutoff) && cutoff > 0, "cutoff must be positive");
    require(std::isfinite(rest2) && rest2 >= 0, "rest2_scale must be nonnegative");
    std::map<std::pair<double, double>, size_t> classes;
    for (const auto& p : particles) {
        const double sigma = endpointB ? p.sigmaB : p.sigmaA;
        const double epsilon = (endpointB ? p.epsilonB : p.epsilonA)*(p.rest2 ? rest2 : 1);
        ++classes[{sigma, epsilon}];
    }
    double sum12 = 0, sum6 = 0;
    for (auto i = classes.begin(); i != classes.end(); ++i) {
        for (auto j = classes.begin(); ; ++j) {
            const double count = i == j ? double(i->second)*(i->second+1)/2 : double(i->second)*j->second;
            const double sigma6 = std::pow(0.5*(i->first.first+j->first.first), 6);
            const double epsilon = std::sqrt(i->first.second)*std::sqrt(j->first.second);
            sum12 += count*epsilon*sigma6*sigma6;
            sum6 += count*epsilon*sigma6;
            if (i == j) break;
        }
    }
    const double n = static_cast<double>(particles.size());
    if (n == 0) return 0;
    const double coefficient = 8*n*n*std::acos(-1.0)/(n*(n+1)/2)*
        (sum12/(9*std::pow(cutoff, 9))-sum6/(3*std::pow(cutoff, 3)));
    require(std::isfinite(coefficient), "dispersion coefficient overflow");
    return coefficient;
}
inline double mixEndpointTails(double tailA, double tailB, const Lambdas& l) {
    if (tailA == 0 && tailB == 0) return 0;
    require(l[3]+l[4] != 0, "legacy dispersion correction is undefined when lambdaA_vdw+lambdaB_vdw is zero; disable it");
    const double result = (l[3]*tailA+l[4]*tailB)/(l[3]+l[4]);
    require(std::isfinite(result), "dispersion coefficient overflow");
    return result;
}

inline double tailCoefficient(const std::vector<Particle>& particles, const Lambdas& l, double cutoff) {
    return mixEndpointTails(endpointTail(particles, l[5], false, cutoff),
                            endpointTail(particles, l[5], true, cutoff), l);
}

// Cache the expensive endpoint class sums, not just each window's mixture.
// Fixed endpoints/REST2/cutoff make every new LJ window an O(1) mixture.
// The owning kernel MUST clear this cache after particle parameter updates.
class EndpointTailCache {
public:
    void clear() { valid = false; }
    size_t getPreparationCount() const { return preparations; }
    double coefficient(const std::vector<Particle>& particles, const Lambdas& l, double cutoff) {
        validate(l);
        if (!valid || rest != l[5] || rc != cutoff) {
            const double a = endpointTail(particles, l[5], false, cutoff);
            const double b = endpointTail(particles, l[5], true, cutoff);
            tailA = a; tailB = b; rest = l[5]; rc = cutoff;
            valid = true;
            ++preparations;
        }
        return mixEndpointTails(tailA, tailB, l);
    }
private:
    bool valid = false;
    double rest = 0, rc = 0, tailA = 0, tailB = 0;
    size_t preparations = 0;
};

// Generated source contains full, UNSPLIT Coulomb exactly once. The expression
// compiler applies the lattice term. select() avoids inactive zero-epsilon LJ
// singularities. No artificial short-distance clamp changes the Hamiltonian.
inline std::string ljExpression(bool includeLJ) {
    return includeLJ ?
        // The overwhelmingly common non-dummy/non-dummy path is the selected
        // (first) branch. CuPO conditionally evaluates select(), including its
        // derivative, so soft-core arithmetic runs only for pairs touching a
        // dummy. Flags are exact FP32 0/1 values prepared by this frontend.
        "select((1-dummy1)*(1-dummy2),normalA,scA+scB);"
        "normalA=select(eA,4*eA*(vA*vA-vA),0);"
        "scA=select(lambdaA_vdw*eA,lambdaA_vdw*4*eA*(wA*wA-wA),0);"
        "scB=select(lambdaB_vdw*eB,lambdaB_vdw*4*eB*(wB*wB-wB),0);"
        "vA=(sA/r)^6;"
        "wA=sA^6/(r^6+softcore_alpha*(1-lambdaA_vdw)^2*sA^6);"
        "wB=sB^6/(r^6+softcore_alpha*(1-lambdaB_vdw)^2*sB^6);"
        "sA=(sigmaA1+sigmaA2)/2;sB=(sigmaB1+sigmaB2)/2;"
        "eA=sqrt(epsilonA1)*sqrt(epsilonA2);eB=sqrt(epsilonB1)*sqrt(epsilonB2)" : "0";
}

} // namespace CupoPerturb
} // namespace PerturbNonbondedPlugin
#endif
