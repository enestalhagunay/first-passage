/* Brute-force reference for two_components.py: plain Euler-Maruyama steps with a tiny dt.
 *
 * Shares no code or idea with the package, except that the barrier is moved by
 * 0.5826 sigma sqrt(dt) (Broadie, Glasserman & Kou 1997) if the first component has noise of
 * its own. With `plain` as the last argument it is not, which gives what most people simulate.
 *
 *     two_components MODEL DT PATHS T_MAX SEED [plain]
 *
 * prints the mean of min(crossing time, T_MAX) and its standard error.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* xoshiro256** by Blackman and Vigna, seeded with splitmix64. */
static uint64_t s[4];
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static double uniform(void) {
    uint64_t result = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return ((result >> 11) + 0.5) * 0x1.0p-53;
}
static void set_seed(uint64_t x) {
    for (int i = 0; i < 4; i++) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[i] = z ^ (z >> 31);
    }
}
static double normal(void) { /* Marsaglia's polar method */
    static double spare;
    static int has_spare = 0;
    if (has_spare) { has_spare = 0; return spare; }
    double a, b, r;
    do { a = 2 * uniform() - 1; b = 2 * uniform() - 1; r = a * a + b * b; } while (r >= 1 || r == 0);
    double m = sqrt(-2 * log(r) / r);
    spare = b * m; has_spare = 1;
    return a * m;
}

/* Starting point and barrier of each model, numbered from 1 as in two_components.py. */
static const double X0[] = {0, 0, 0, -1, -1, 0, 0.5, 0, 1}, BARRIER[] = {0, 1, 1, 1, 0.5, 0.3, 2.2, 0.3, 2};

int main(int argc, char **argv) {
    if (argc < 6) return 1;
    int model = atoi(argv[1]), move = argc == 6;
    double dt = atof(argv[2]), t_max = atof(argv[4]), root = sqrt(dt), sum = 0, squares = 0;
    long paths = atol(argv[3]), steps = (long)(t_max / dt + 0.5);
    const double Y0[] = {0, 0, 0, -0.4, 0, log(0.09), 0.5, log(0.09), 1};
    set_seed(strtoull(argv[5], 0, 10));
    for (long p = 0; p < paths; p++) {
        double x = X0[model], y = Y0[model], t = t_max;
        for (long k = 0; k < steps; k++) {
            /* a and b are the two Brownian increments, noise is the total noise of x. */
            double a = normal() * root, b = normal() * root, dx = 0, dy = 0, noise = 0, v;
            switch (model) {
            case 1: dx = (0.9 - x + y) * dt; dy = -y / 0.3 * dt + 0.9 * a; break;
            case 2: dx = (0.6 - x + 0.8 * y) * dt + 0.6 * a + 0.3 * b;
                    dy = (-0.5 * y - 0.4 * x) * dt + 0.7 * b; noise = sqrt(0.45); break;
            case 3: dx = (x - x * x * x / 3 - y + 0.35) * dt + 0.35 * a;
                    dy = 0.2 * (x + 0.7 - 0.8 * y) * dt + 0.1 * b; noise = 0.35; break;
            case 4: dx = y * dt; dy = (x - x * x * x - 0.8 * y) * dt + 0.75 * a; break;
            case 5: v = exp(0.5 * y); dx = 0.05 * dt + v * (0.8 * a - 0.6 * b);
                    dy = 1.5 * (log(0.09) - y) * dt + 0.8 * b; noise = v; break;
            case 6: dx = (1.2 + 0.6 * y - x) * dt + 0.45 * sqrt(0.2 + x * x) * a;
                    dy = (0.5 - y) * dt + 0.4 * sqrt(0.2 + y * y) * b;
                    noise = 0.45 * sqrt(0.2 + 2.2 * 2.2); break;
            case 7: v = exp(0.5 * y); dx = 0.05 * dt + v * a;
                    dy = 1.5 * (log(0.09) - y) * dt + 0.8 * b; noise = v; break;
            case 8: v = 0.35 * sqrt(fmax(x, 0) * fmax(y, 0)); dx = (0.8 - 0.5 * x * y) * dt + v * a;
                    dy = (0.5 * x * y - 0.6 * y) * dt + v * b;
                    noise = 0.35 * sqrt(2 * fmax(y, 0)); break;
            }
            x += dx; y += dy;
            if (x >= BARRIER[model] - (move ? 0.5825971579390107 * noise * root : 0)) {
                t = (k + 0.5) * dt;
                break;
            }
        }
        sum += t; squares += t * t;
    }
    double mean = sum / paths;
    printf("%.6f %.6f\n", mean, sqrt((squares / paths - mean * mean) / paths));
    return 0;
}
