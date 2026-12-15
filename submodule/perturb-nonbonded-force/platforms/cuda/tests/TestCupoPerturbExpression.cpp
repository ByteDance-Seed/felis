// Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
// SPDX-License-Identifier: LGPL-3.0-or-later

// Evaluate the actual generated LJ source on CPU, independently of CuPO/CUDA.
#include "CupoPerturbModel.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include <algorithm>
#include <iostream>
#include <sstream>

namespace Model = PerturbNonbondedPlugin::CupoPerturb;
namespace {
void near(double actual, double expected, const std::string& label, double tol=2e-10) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual-expected) > tol*std::max(1.0, std::abs(expected))) {
        std::ostringstream message;
        message << label << ": got " << actual << ", expected " << expected;
        throw std::runtime_error(message.str());
    }
}
struct PairValue { double energy, derivative; };
PairValue endpoint(double r, double sigma, double epsilon, double lambda, double alpha, bool softcore) {
    if (epsilon == 0 || lambda == 0) return {0, 0};
    // Inverse powers of dimensionless effective separation, deliberately not the
    // sigma^6/(r^6+...) form used by the generated source.
    const double u = std::pow(r/sigma, 6)+(softcore ? alpha*std::pow(1-lambda, 2) : 0);
    const double du = 6*std::pow(r/sigma, 5)/sigma;
    return {4*lambda*epsilon*(1/(u*u)-1/u),
            4*lambda*epsilon*(1/(u*u)-2/(u*u*u))*du};
}
PairValue oracle(const std::map<std::string, double>& v, bool includeLJ) {
    if (!includeLJ) return {0, 0};
    const double sigmaA = (v.at("sigmaA1")+v.at("sigmaA2"))/2;
    const double sigmaB = (v.at("sigmaB1")+v.at("sigmaB2"))/2;
    const double epsA = std::sqrt(v.at("epsilonA1")*v.at("epsilonA2"));
    const double epsB = std::sqrt(v.at("epsilonB1")*v.at("epsilonB2"));
    if (!v.at("dummy1") && !v.at("dummy2"))
        return endpoint(v.at("r"), sigmaA, epsA, 1, 0, false);
    const auto a = endpoint(v.at("r"), sigmaA, epsA, v.at("lambdaA_vdw"), v.at("softcore_alpha"), true);
    const auto b = endpoint(v.at("r"), sigmaB, epsB, v.at("lambdaB_vdw"), v.at("softcore_alpha"), true);
    return {a.energy+b.energy, a.derivative+b.derivative};
}
std::map<std::string, double> variables(bool d1, bool d2, bool rest1, bool rest2, double restScale) {
    return {{"sigmaA1", 0.27}, {"sigmaA2", 0.33}, {"sigmaB1", 0.39}, {"sigmaB2", 0.25},
            {"epsilonA1", 0.24*(rest1 ? restScale : 1)}, {"epsilonA2", 0.57*(rest2 ? restScale : 1)},
            {"epsilonB1", 0.48*(rest1 ? restScale : 1)}, {"epsilonB2", 0.19*(rest2 ? restScale : 1)},
            {"dummy1", d1 ? 1.0 : 0.0}, {"dummy2", d2 ? 1.0 : 0.0},
            {"r", 0.41}, {"lambdaA_vdw", 0.31}, {"lambdaB_vdw", 0.82}, {"softcore_alpha", 0.7}};
}
void testExpression() {
    size_t count = 0;
    for (bool includeLJ : {false, true}) {
        const auto expression = Lepton::Parser::parse(Model::ljExpression(includeLJ)).optimize();
        const auto derivative = expression.differentiate("r").optimize();
        for (bool d1 : {false, true}) for (bool d2 : {false, true})
        for (bool rest1 : {false, true}) for (bool rest2 : {false, true})
        for (double scale : {0.0, 0.36, 1.0, 1.4})
        for (double radius : {0.05, 0.28, 0.43, 0.79})
        for (const auto& weights : std::vector<std::pair<double, double>>{{1, 0}, {0, 1}, {0.31, 0.82}, {1.3, -0.2}, {0, 0}}) {
            auto v = variables(d1, d2, rest1, rest2, scale);
            v["r"] = radius;
            v["lambdaA_vdw"] = weights.first;
            v["lambdaB_vdw"] = weights.second;
            const auto expected = oracle(v, includeLJ);
            near(expression.evaluate(v), expected.energy, "generated LJ energy");
            near(derivative.evaluate(v), expected.derivative, "generated LJ radial derivative");
            if (includeLJ && radius == 0.43) {
                const double h = 1e-6;
                v["r"] += h;
                const double plus = expression.evaluate(v);
                v["r"] -= 2*h;
                const double minus = expression.evaluate(v);
                near((plus-minus)/(2*h), expected.derivative, "finite difference LJ derivative", 2e-7);
            }
            ++count;
        }
        // Inactive zero-epsilon branches must not leak NaN from a singular LJ
        // subexpression, including the deliberately degenerate coincident case.
        for (bool dummy : {false, true}) {
            auto v = variables(dummy, false, false, false, 1);
            v["epsilonA1"] = v["epsilonB1"] = 0;
            v["r"] = 0;
            v["lambdaA_vdw"] = 1; v["lambdaB_vdw"] = 0;
            near(expression.evaluate(v), 0, "zero epsilon singular inactive energy");
            near(derivative.evaluate(v), 0, "zero epsilon singular inactive derivative");
            // Also guard zero-sigma 0/0 in a zero-epsilon endpoint.
            v["sigmaA1"] = v["sigmaA2"] = v["sigmaB1"] = v["sigmaB2"] = 0;
            near(expression.evaluate(v), 0, "zero sigma/epsilon inactive energy");
            near(derivative.evaluate(v), 0, "zero sigma/epsilon inactive derivative");
        }
        // Positive-r one-endpoint-only LJ detects accidental use of B epsilon
        // for the A branch, and independently weighted dummy endpoint branches.
        for (const char* zero : {"epsilonA1", "epsilonB2"}) {
            auto v = variables(true, false, true, false, 0.49);
            v[zero] = 0;
            const auto expected = oracle(v, includeLJ);
            near(expression.evaluate(v), expected.energy, "one zero endpoint energy");
            near(derivative.evaluate(v), expected.derivative, "one zero endpoint derivative");
        }
    }
    std::cout << "CuPO perturb expression tests passed (" << count << " energy/derivative cases)" << std::endl;
}
} // namespace
int main() {
    try { testExpression(); return 0; }
    catch (const std::exception& e) {
        std::cerr << "CuPO perturb expression test failed: " << e.what() << std::endl;
        return 1;
    }
}
