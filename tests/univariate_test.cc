#include "PoseLib/misc/univariate.h"
#include "test.h"
#include "test_rng.h"

#include <algorithm>
#include <cmath>

using namespace poselib;

namespace {
bool test_projective_quadratic() {
    // Zero roots, repeated roots, linear polynomials, and roots at infinity.
    for (double scale : {1e-200, 1.0, 1e200}) {
        for (const Eigen::Vector3d &coeff :
             {Eigen::Vector3d(1, -3, 2), Eigen::Vector3d(1, 0, -1), Eigen::Vector3d(1, -1, 0),
              Eigen::Vector3d(0, 1, -2), Eigen::Vector3d(0, 1, 0), Eigen::Vector3d(1, 2, 1), Eigen::Vector3d(1, 0, 0),
              Eigen::Vector3d(0, 0, 1)}) {
            Eigen::Vector2d roots[2];
            const int count =
                univariate::solve_quadratic_real(scale * coeff(0), scale * coeff(1), scale * coeff(2), roots);
            const double disc = coeff(1) * coeff(1) - 4 * coeff(0) * coeff(2);
            REQUIRE_EQ(count, disc == 0.0 ? 1 : 2);
            for (int i = 0; i < count; ++i) {
                REQUIRE(roots[i].allFinite());
                REQUIRE_SMALL(roots[i].norm() - 1.0, 1e-14);
                const double u = roots[i](0), v = roots[i](1);
                REQUIRE_SMALL(coeff(0) * u * u + coeff(1) * u * v + coeff(2) * v * v, 1e-14);
            }
            if (count == 2)
                REQUIRE(std::abs(roots[0](0) * roots[1](1) - roots[0](1) * roots[1](0)) > 0.1);
        }
    }
    Eigen::Vector2d roots[2];
    REQUIRE_EQ(univariate::solve_quadratic_real(0, 0, 0, roots), 0);
    REQUIRE_EQ(univariate::solve_quadratic_real(1, 0, 1, roots), 0);
    REQUIRE_EQ(univariate::solve_quadratic_real(1, std::numeric_limits<double>::quiet_NaN(), 1, roots), 0);
    double affine[2];
    REQUIRE_EQ(univariate::solve_quadratic_real(1, -2, 1, affine), 2);
    REQUIRE_EQ(affine[0], 1.0);
    REQUIRE_EQ(affine[1], 1.0);
    return true;
}

// solve_cubic_real before the guard of its Newton step, to check that the roots of cubics with simple roots don't
// change
int solve_cubic_real_unguarded(double c2, double c1, double c0, double roots[3]) {
    double a = c1 - c2 * c2 / 3.0;
    double b = (2.0 * c2 * c2 * c2 - 9.0 * c2 * c1) / 27.0 + c0;
    double c = b * b / 4.0 + a * a * a / 27.0;
    int n_roots;
    if (a == 0.0 && b == 0.0) {
        roots[0] = roots[1] = roots[2] = -c2 / 3.0;
        n_roots = 3;
    } else if (c > 0) {
        c = std::sqrt(c);
        b *= -0.5;
        roots[0] = std::cbrt(b + c) + std::cbrt(b - c) - c2 / 3.0;
        n_roots = 1;
    } else {
        c = 3.0 * b / (2.0 * a) * std::sqrt(-3.0 / a);
        double d = 2.0 * std::sqrt(-a / 3.0);
        roots[0] = d * std::cos(std::acos(c) / 3.0) - c2 / 3.0;
        roots[1] = d * std::cos(std::acos(c) / 3.0 - 2.09439510239319526263557236234192) - c2 / 3.0;
        roots[2] = d * std::cos(std::acos(c) / 3.0 - 4.18879020478639052527114472468384) - c2 / 3.0;
        n_roots = 3;
    }
    for (int i = 0; i < n_roots; ++i) {
        double x = roots[i];
        double x2 = x * x;
        double x3 = x * x2;
        double dx = -(x3 + c2 * x2 + c1 * x + c0) / (3 * x2 + 2 * c2 * x + c1);
        roots[i] += dx;
    }
    return n_roots;
}

// A random value with a random sign and a magnitude from 1e-3 to 1e3 (log-uniform)
double random_magnitude(test_rng::Rng &rng) {
    const double sign = rng.uniform(0.0, 1.0) < 0.5 ? -1.0 : 1.0;
    return sign * std::pow(10.0, rng.uniform(-3.0, 3.0));
}

// Checks the roots that solve_cubic_real finds for (x - r)^2 (x - s), r != s: each is finite and within
// tol * max(|r|, |s|) of r or s, and when it finds three, both r and s are among them. (When the discriminant rounds
// above 0, it finds only s: the double root is then a pair of complex roots.)
bool check_double_root(double r, double s, double tol) {
    const double c2 = -(2 * r + s), c1 = r * r + 2 * r * s, c0 = -r * r * s;
    double roots[3];
    const int n = univariate::solve_cubic_real(c2, c1, c0, roots);
    const double scale = std::max(std::abs(r), std::abs(s));
    bool found_r = false, found_s = false;
    for (int i = 0; i < n; ++i) {
        REQUIRE(std::isfinite(roots[i]));
        const bool near_r = std::abs(roots[i] - r) <= tol * scale;
        const bool near_s = std::abs(roots[i] - s) <= tol * scale;
        REQUIRE(near_r || near_s);
        found_r = found_r || near_r;
        found_s = found_s || near_s;
    }
    REQUIRE(found_s);
    REQUIRE(n == 1 || found_r);
    return true;
}

bool test_cubic_double_root_integer() {
    // Before the guard of the Newton step and the clamp of acos's argument, 88 of the 988 roots of these 420 cubics
    // were NaN or infinite (f' = 0 at an exact double root) and 46 were off by up to 4.5: for x (x + 6)^2, the
    // double root -6 came out as -10.5 and -5
    for (int r = -10; r <= 10; ++r) {
        for (int s = -10; s <= 10; ++s) {
            if (r != s)
                REQUIRE_M(check_double_root(r, s, 1e-6),
                          std::string("r = ") + std::to_string(r) + ", s = " + std::to_string(s));
        }
    }
    return true;
}

bool test_cubic_triple_root_integer() {
    // (x - r)^3: the closed form finds r exactly. Before the guard, the Newton step was 0 / 0 there: NaN
    for (int r = -10; r <= 10; ++r) {
        double roots[3];
        REQUIRE_EQ(univariate::solve_cubic_real(-3.0 * r, 3.0 * r * r, -1.0 * r * r * r, roots), 3);
        for (double x : roots)
            REQUIRE_EQ(x, r);
    }
    return true;
}

bool test_cubic_double_root_random() {
    // 10000 cubics (x - r)^2 (x - s), with random signs and magnitudes from 1e-3 to 1e3 (log-uniform) for r and s.
    // A double root is ill-conditioned: rounding the coefficients moves it by up to about sqrt(eps) relative, hence
    // the tolerance (the largest error is about 1e-6 here). Before the guard and the clamp, with the default seed,
    // 3.5% of the roots were off by more than 1e-4 (up to 1.3 times the largest root), and 2.9% were NaN or infinite
    test_rng::Rng rng = test_rng::make_rng("cubic_double_root");
    for (int t = 0; t < 10000; ++t) {
        const double r = random_magnitude(rng), s = random_magnitude(rng);
        REQUIRE_M(check_double_root(r, s, 1e-4), test_rng::case_id("cubic_double_root", t));
    }
    return true;
}

bool test_cubic_simple_roots() {
    // Three real roots at least 5% apart, or one real root and a complex pair: the roots are accurate, and the same,
    // to the last bit, as without the guard of the Newton step
    test_rng::Rng rng = test_rng::make_rng("cubic_simple_roots");
    for (int t = 0; t < 10000; ++t) {
        double c2, c1, c0, scale;
        double expected[3];
        int n_expected;
        if (t % 2 == 0) {
            double r[3];
            bool far = false;
            while (!far) {
                for (double &x : r)
                    x = random_magnitude(rng);
                far = true;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < i; ++j)
                        far = far && std::abs(r[i] - r[j]) > 0.05 * std::max(std::abs(r[i]), std::abs(r[j]));
            }
            c2 = -(r[0] + r[1] + r[2]);
            c1 = r[0] * r[1] + r[0] * r[2] + r[1] * r[2];
            c0 = -r[0] * r[1] * r[2];
            std::sort(r, r + 3, [](double x, double y) { return x > y; });
            std::copy(r, r + 3, expected);
            n_expected = 3;
            scale = std::max({std::abs(r[0]), std::abs(r[1]), std::abs(r[2])});
        } else {
            // (x - s) ((x - a)^2 + b^2), b at least 5% of max(|a|, |s|)
            const double s = random_magnitude(rng), a = random_magnitude(rng);
            const double b = std::max(std::abs(random_magnitude(rng)), 0.05 * std::max(std::abs(a), std::abs(s)));
            const double q1 = -2 * a, q0 = a * a + b * b;
            c2 = q1 - s;
            c1 = q0 - s * q1;
            c0 = -s * q0;
            expected[0] = s;
            n_expected = 1;
            scale = std::max({std::abs(s), std::abs(a), b});
        }
        double roots[3], unguarded[3];
        const int n = univariate::solve_cubic_real(c2, c1, c0, roots);
        REQUIRE_EQ_M(n, n_expected, test_rng::case_id("cubic_simple_roots", t));
        REQUIRE_EQ(solve_cubic_real_unguarded(c2, c1, c0, unguarded), n);
        // The roots come in decreasing order: roots[0] >= roots[1] >= roots[2]
        for (int i = 0; i < n; ++i) {
            REQUIRE_SMALL_M(roots[i] - expected[i], 1e-9 * scale, test_rng::case_id("cubic_simple_roots", t));
            REQUIRE_EQ_M(roots[i], unguarded[i], test_rng::case_id("cubic_simple_roots", t));
        }
    }
    return true;
}

} // namespace

std::vector<Test> register_univariate_test() {
    return {TEST(test_projective_quadratic), TEST(test_cubic_double_root_integer), TEST(test_cubic_triple_root_integer),
            TEST(test_cubic_double_root_random), TEST(test_cubic_simple_roots)};
}
