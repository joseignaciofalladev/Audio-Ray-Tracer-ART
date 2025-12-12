// Simple, modular acoustic ray-tracing prototype
// Compile with: g++ -std=c++17 -O2 AudioRayTracer.cpp -pthread -o AudioRayTracer
//
// This file implements a configurable acoustic ray tracing system that:
// - shoots acoustic rays from sources,
// - traces reflections with per-material absorption and scattering,
// - accumulates arrivals into an impulse response (IR),
// - provides hooks for async tracing and acceleration structures,
// - and demonstrates a small example scene.
//
// Notes:
// - For production, replace brute-force scene intersection with BVH/spatial grid.
// - Add diffraction (edge-based) and scattering convolution kernels for realism.
// - Integrate with NMC/NTFS/MIRAGE where asset latents or impostors provide geometry.
// - This code focuses on modularity and clarity over maximum performance.

#include <cmath>
#include <vector>
#include <memory>
#include <limits>
#include <algorithm>
#include <iostream>
#include <random>
#include <chrono>
#include <future>
#include <mutex>
#include <atomic>
#include <map>
#include <string>

// ----------------------------- Basic Math ----------------------------------

struct Vec3 {
    double x,y,z;
    Vec3():x(0),y(0),z(0){}
    Vec3(double X,double Y,double Z):x(X),y(Y),z(Z){}
    Vec3 operator+(const Vec3& o) const { return {x+o.x,y+o.y,z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x,y-o.y,z-o.z}; }
    Vec3 operator*(double s) const { return {x*s,y*s,z*s}; }
    Vec3 operator/(double s) const { return {x/s,y/s,z/s}; }
    double dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    Vec3 cross(const Vec3& o) const { return { y*o.z - z*o.y, z*o.x - x*o.z, x*o.y - y*o.x }; }
    double length() const { return std::sqrt(dot(*this)); }
    Vec3 normalized() const { double L=length(); return L>0 ? (*this)/L : Vec3{0,0,0}; }
};

inline Vec3 reflect(const Vec3& I, const Vec3& N) {
    // I: incoming direction (normalized), N: normal (normalized)
    return I - N * (2.0 * I.dot(N));
}

// ------------------------- Acoustic Material --------------------------------
// Simple acoustic material model: per-frequency-band absorbtion & scattering.
// For simplicity we use single-band (broadband) coefficients here.

struct AcousticMaterial {
    // absorption: fraction of energy absorbed on interaction [0,1].
    // scattering: fraction of energy that is scattered (diffuse) vs specular reflection.
    double absorption = 0.2; // 20% absorbed by default
    double scattering = 0.0; // 0: purely specular, 1: purely diffuse
    std::string name = "default";

    AcousticMaterial() = default;
    AcousticMaterial(double a, double s, const std::string& n="mat"): absorption(a), scattering(s), name(n) {}
};

// ------------------------- Scene Objects -----------------------------------

struct HitInfo {
    double t;
    Vec3 position;
    Vec3 normal;
    AcousticMaterial mat;
};

class SceneObject {
public:
    AcousticMaterial material;
    SceneObject(const AcousticMaterial& m): material(m) {}
    virtual ~SceneObject() = default;
    // Returns true if ray hits; fills HitInfo with t (distance along ray), pos, normal
    virtual bool intersect(const Vec3& ray_o, const Vec3& ray_dir, HitInfo& out) const = 0;
};

// Sphere object (simple)
class Sphere : public SceneObject {
public:
    Vec3 center;
    double radius;
    Sphere(const Vec3& c, double r, const AcousticMaterial& m): SceneObject(m), center(c), radius(r) {}
    virtual bool intersect(const Vec3& ray_o, const Vec3& ray_dir, HitInfo& out) const override {
        // Ray: P = ray_o + t * ray_dir
        Vec3 L = center - ray_o;
        double tca = L.dot(ray_dir);
        double d2 = L.dot(L) - tca*tca;
        double r2 = radius*radius;
        if (d2 > r2) return false;
        double thc = std::sqrt(r2 - d2);
        double t0 = tca - thc;
        double t1 = tca + thc;
        double t = (t0 > 1e-6) ? t0 : ((t1 > 1e-6) ? t1 : -1.0);
        if (t < 0) return false;
        out.t = t;
        out.position = ray_o + ray_dir * t;
        out.normal = (out.position - center).normalized();
        out.mat = material;
        return true;
    }
};

// Plane object (infinite plane)
class Plane : public SceneObject {
public:
    Vec3 point; // a point on the plane
    Vec3 normal; // normalized
    Plane(const Vec3& p, const Vec3& n, const AcousticMaterial& m): SceneObject(m), point(p), normal(n.normalized()) {}
    virtual bool intersect(const Vec3& ray_o, const Vec3& ray_dir, HitInfo& out) const override {
        double denom = normal.dot(ray_dir);
        if (std::abs(denom) < 1e-8) return false;
        double t = (point - ray_o).dot(normal) / denom;
        if (t < 1e-6) return false;
        out.t = t;
        out.position = ray_o + ray_dir * t;
        out.normal = normal;
        out.mat = material;
        return true;
    }
};

// ------------------------ Acoustic Ray & Arrivals ----------------------------

struct AcousticArrival {
    double timeSec;     // time of arrival in seconds
    double energy;      // energy contribution (relative)
    Vec3 direction;     // direction of arrival at listener
    int pathLength;     // number of bounces
};

// Simple impulse response accumulator with fixed resolution and length
class ImpulseResponse {
public:
    double sampleRate;      // samples per second for IR
    double durationSec;     // total IR length in seconds
    std::vector<double> bins;
    ImpulseResponse(double sr=48000.0, double dur=2.0): sampleRate(sr), durationSec(dur) {
        size_t n = static_cast<size_t>(std::ceil(sampleRate * durationSec));
        bins.assign(n, 0.0);
    }
    void reset() { std::fill(bins.begin(), bins.end(), 0.0); }
    void addArrival(const AcousticArrival& a) {
        if (a.timeSec < 0.0 || a.timeSec >= durationSec) return;
        size_t idx = static_cast<size_t>(std::round(a.timeSec * sampleRate));
        if (idx < bins.size()) bins[idx] += a.energy;
    }
    // Normalize for display or convolution
    void normalize() {
        double mx = 0.0;
        for (auto v: bins) if (std::abs(v) > mx) mx = std::abs(v);
        if (mx <= 0.0) return;
        for (auto &v: bins) v /= mx;
    }
    size_t size() const { return bins.size(); }
};

// ------------------------- Ray Tracer Configuration -------------------------

struct RayTracerConfig {
    int raysPerSource = 2000;      // number of rays to sample per sound source
    int maxBounces = 8;            // maximum reflections per ray
    double energyThreshold = 1e-4; // when to stop tracing a ray
    double listenerRadius = 0.2;   // radius around listener to consider a hit (in meters)
    double speedOfSound = 343.0;   // m/s
    int cpuWorkerThreads = std::thread::hardware_concurrency()>0 ? (int)std::thread::hardware_concurrency() : 4;
    unsigned int rngSeed = 123456789u;
};

// ------------------------- Sound Source & Listener --------------------------

struct SoundSource {
    Vec3 position;
    double power; // relative emitted power (scalar)
    SoundSource(const Vec3& p, double pw=1.0):position(p), power(pw){}
};

struct Listener {
    Vec3 position;
    Vec3 forward; // not used heavily here but available for directional weighting
    Listener(const Vec3& p, const Vec3& f=Vec3{0,0,1}): position(p), forward(f.normalized()) {}
};

// --------------------------- Acceleration Placeholder -----------------------

// In production you would implement BVH or uniform grid here. For clarity we
// keep a brute-force intersection over scene objects and leave extension hooks.

class Scene {
public:
    std::vector<std::shared_ptr<SceneObject>> objects;

    void addObject(const std::shared_ptr<SceneObject>& o) { objects.push_back(o); }

    // Brute-force intersection. TODO: replace with BVH for large scenes
    bool intersect(const Vec3& ro, const Vec3& rd, HitInfo& best) const {
        bool hitAny = false;
        double bestT = std::numeric_limits<double>::infinity();
        HitInfo temp;
        for (const auto& o : objects) {
            if (o->intersect(ro, rd, temp)) {
                if (temp.t < bestT) {
                    bestT = temp.t;
                    best = temp;
                    hitAny = true;
                }
            }
        }
        return hitAny;
    }
};

// ------------------------ Sampling & Random Utils --------------------------

class RNG {
public:
    std::mt19937_64 gen;
    std::uniform_real_distribution<double> ud;
    RNG(unsigned int seed=123456u): gen(seed), ud(0.0,1.0) {}
    double uniform() { return ud(gen); }
    // cosine-weighted hemisphere sampling around normal N (returns direction)
    Vec3 sampleHemisphereCosine(const Vec3& N) {
        double u1 = uniform();
        double u2 = uniform();
        double r = std::sqrt(u1);
        double phi = 2.0 * M_PI * u2;
        double x = r * cos(phi);
        double y = r * sin(phi);
        double z = std::sqrt(std::max(0.0, 1.0 - u1));
        // build tangent space
        Vec3 up = (std::abs(N.z) < 0.999) ? Vec3{0,0,1} : Vec3{1,0,0};
        Vec3 tangent = N.cross(up).normalized();
        Vec3 bitangent = N.cross(tangent);
        Vec3 dir = tangent * x + bitangent * y + N * z;
        return dir.normalized();
    }
    // uniform direction on sphere
    Vec3 sampleSphere() {
        double z = 2.0*uniform() - 1.0;
        double t = 2.0*M_PI*uniform();
        double r = std::sqrt(std::max(0.0, 1.0 - z*z));
        return Vec3{ r*std::cos(t), r*std::sin(t), z };
    }
};

// -------------------------- Acoustic Ray Tracer -----------------------------

class AcousticRayTracer {
public:
    AcousticRayTracer(const Scene& s, const RayTracerConfig& cfg): scene(s), config(cfg), rng(cfg.rngSeed) {}

    // Primary API: trace from sources and collect IR
    ImpulseResponse traceImpulseResponse(const std::vector<SoundSource>& sources, const Listener& listener, double irDurationSec, double sampleRate) {
        ImpulseResponse ir(sampleRate, irDurationSec);
        ir.reset();

        // Partition work across threads: each source can be traced independently.
        std::vector<std::future<void>> futures;
        std::mutex irMutex; // protect ir when writing arrivals to it
        std::atomic<int> raysLaunched{0};

        int threads = std::max(1, config.cpuWorkerThreads);
        // We'll split rays per source into tasks.
        for (const auto& src : sources) {
            // Launch as async to exploit CPU cores; chunk rays for better scheduling
            int totalRays = config.raysPerSource;
            int chunkSize = std::max(64, totalRays / threads);
            int launched = 0;
            while (launched < totalRays) {
                int thisChunk = std::min(chunkSize, totalRays - launched);
                // capture by value for async
                futures.push_back(std::async(std::launch::async, [this, &ir, &irMutex, &listener, src, launched, thisChunk, &raysLaunched]() {
                    // local RNG per task, seeded differently
                    RNG localRng(static_cast<unsigned int>(config.rngSeed + std::hash<std::thread::id>()(std::this_thread::get_id()) + launched));
                    for (int i=0;i<thisChunk;++i) {
                        // sample ray direction from source (uniform or cosine depending on directivity)
                        Vec3 dir = localRng.sampleSphere(); // omnidirectional for now
                        traceSingleRay(src.position, dir.normalized(), src.power, listener, ir, irMutex, localRng);
                        ++raysLaunched;
                    }
                }));
                launched += thisChunk;
            }
        }

        // Wait all futures
        for (auto &f : futures) f.wait();

        // optional normalization: convert total energy to dB or scale per-source power etc.
        // For now just normalize to max
        ir.normalize();
        return ir;
    }

private:
    const Scene& scene;
    RayTracerConfig config;
    RNG rng;

    // trace a single ray: recursive loop with energy accumulation at listener hits
    void traceSingleRay(const Vec3& origin, const Vec3& dir0, double initialEnergy,
                        const Listener& listener, ImpulseResponse& ir, std::mutex& irMutex, RNG& localRng) const
    {
        Vec3 ro = origin;
        Vec3 dir = dir0.normalized();
        double energy = initialEnergy;
        double traveled = 0.0; // meters
        int pathLen = 0;

        for (int bounce=0;bounce<=config.maxBounces;++bounce) {
            // Intersect scene
            HitInfo hit;
            bool h = scene.intersect(ro, dir, hit);
            double tHit = h ? hit.t : std::numeric_limits<double>::infinity();

            // Compute distance to listener sphere along the ray (direct/early reflection contribution)
            // Solve for intersection of ray with sphere centered at listener.position with radius listenerRadius
            // Solve |ro + dir * t - p|^2 = r^2 -> quadratic
            Vec3 L = listener.position - ro;
            double tca = L.dot(dir);
            double d2 = L.dot(L) - tca*tca;
            double r2 = config.listenerRadius * config.listenerRadius;
            bool listenerHit = false;
            double tListener = std::numeric_limits<double>::infinity();
            if (d2 <= r2) {
                double thc = std::sqrt(std::max(0.0, r2 - d2));
                double t0 = tca - thc;
                double t1 = tca + thc;
                // prefer nearest positive t
                double tCandidate = (t0>1e-6) ? t0 : ((t1>1e-6) ? t1 : std::numeric_limits<double>::infinity());
                if (tCandidate < tHit) {
                    listenerHit = true;
                    tListener = tCandidate;
                }
            }

            if (listenerHit) {
                // arrival at listener
                double dist = traveled + tListener;
                double timeSec = dist / config.speedOfSound;
                // apply distance attenuation: inverse square (simple) and per-path absorption is applied elsewhere
                double attenuation = 1.0 / std::max(1e-3, dist*dist); // avoid infinity
                double arrivalEnergy = energy * attenuation;
                AcousticArrival arrival{ timeSec, arrivalEnergy, dir * -1.0, pathLen };
                // thread-safe add
                {
                    std::lock_guard<std::mutex> lock(irMutex);
                    ir.addArrival(arrival);
                }
                // Important: do not early return; ray continues and can contribute later reflections
            }

            if (!h) {
                // no more hits -> ray escapes to infinity
                break;
            }

            // move to hit point
            ro = hit.position;
            traveled += hit.t;

            // apply absorption by material
            double absorbed = hit.mat.absorption;
            energy *= (1.0 - absorbed);

            if (energy <= config.energyThreshold) break;

            // compute reflection direction: mix specular and diffuse (scattering)
            Vec3 idealRef = reflect(dir, hit.normal).normalized();
            Vec3 newDir;
            double scatter = hit.mat.scattering; // 0..1
            if (scatter <= 0.0) {
                newDir = idealRef;
            } else if (scatter >= 1.0) {
                newDir = localRng.sampleHemisphereCosine(hit.normal);
            } else {
                // importance sample between specular and diffuse
                double r = localRng.uniform();
                if (r < (1.0 - scatter)) {
                    // specular with small perturbation
                    // perturbation amount proportional to scatter
                    Vec3 diff = localRng.sampleHemisphereCosine(hit.normal);
                    // mix with weight scatter to produce glossy reflection
                    newDir = (idealRef*(1.0 - scatter) + diff * scatter).normalized();
                } else {
                    // diffuse
                    newDir = localRng.sampleHemisphereCosine(hit.normal);
                }
            }

            // distance-based air absorption could be added (frequency-dependent)
            // For simplicity, we apply a simple air absorption factor per meter
            const double airAbsorptionPerMeter = 0.0001; // tiny value; tune for realism
            double airLoss = std::exp(-airAbsorptionPerMeter * hit.t);
            energy *= airLoss;

            dir = newDir.normalized();
            pathLen++;
        }
    }
};

// ------------------------ Convolution Utilities (simple) --------------------

// Very naive time-domain convolution (for short IRs). For long IRs use FFT convolution.
std::vector<double> convolveTimeDomain(const std::vector<double>& signal, const std::vector<double>& ir) {
    size_t n = signal.size();
    size_t m = ir.size();
    size_t outN = n + m - 1;
    std::vector<double> out(outN, 0.0);
    for (size_t i=0;i<n;++i) {
        for (size_t j=0;j<m;++j) {
            out[i+j] += signal[i] * ir[j];
        }
    }
    return out;
}

// ----------------------------- Example usage -------------------------------

int main() {
    using namespace std::chrono;
    std::cout << "Audio Ray Tracer Demo — TX Engine Acoustic Module\n";

    // Scene setup
    Scene scene;
    AcousticMaterial wallMat(0.3, 0.05, "concrete"); // 30% absorption
    AcousticMaterial floorMat(0.2, 0.1, "wood");
    AcousticMaterial sphereMat(0.05, 0.6, "metal"); // low absorption, high scattering
    // floor plane at y = 0
    scene.addObject(std::make_shared<Plane>(Vec3{0.0,0.0,0.0}, Vec3{0,1,0}, floorMat));
    // back wall
    scene.addObject(std::make_shared<Plane>(Vec3{0.0,0.0,-10.0}, Vec3{0,0,1}, wallMat));
    // left wall
    scene.addObject(std::make_shared<Plane>(Vec3{-5.0,0.0,0.0}, Vec3{1,0,0}, wallMat));
    // right wall
    scene.addObject(std::make_shared<Plane>(Vec3{5.0,0.0,0.0}, Vec3{-1,0,0}, wallMat));
    // ceiling
    scene.addObject(std::make_shared<Plane>(Vec3{0.0,5.0,0.0}, Vec3{0,-1,0}, wallMat));
    // a reflective sphere in scene
    scene.addObject(std::make_shared<Sphere>(Vec3{0.0,1.0,-4.0}, 1.0, sphereMat));

    // Sources and listener
    std::vector<SoundSource> sources;
    sources.emplace_back(Vec3{0.0,1.0,0.0}, 1.0); // source at origin
    Listener listener(Vec3{0.0,1.0,-2.0});

    RayTracerConfig cfg;
    cfg.raysPerSource = 4000;
    cfg.maxBounces = 6;
    cfg.energyThreshold = 1e-5;
    cfg.listenerRadius = 0.25;
    cfg.rngSeed = 1337;
    cfg.cpuWorkerThreads = 4;

    AcousticRayTracer tracer(scene, cfg);

    auto t0 = high_resolution_clock::now();
    ImpulseResponse ir = tracer.traceImpulseResponse(sources, listener, 2.0, 48000.0);
    auto t1 = high_resolution_clock::now();

    std::chrono::duration<double> elapsed = t1 - t0;
    std::cout << "Tracing completed in " << elapsed.count() << " s\n";
    std::cout << "IR length (samples): " << ir.size() << "\n";

    // Print a short summary of IR energy (first 200 samples)
    std::cout << "IR (first 200 bins):\n";
    for (size_t i=0;i<200 && i<ir.size();++i) {
        std::cout << ir.bins[i] << (i+1<200 ? ", " : "\n");
    }

    // Example: convolve a dummy dry signal (impulse) with IR -> result should be scaled IR
    std::vector<double> dry(1, 1.0); // impulse
    std::vector<double> irVec = ir.bins;
    std::vector<double> wet = convolveTimeDomain(dry, irVec);
    std::cout << "Wet signal length: " << wet.size() << " (non-zero bins: ";
    size_t nonzero = 0;
    for (auto v : wet) if (std::abs(v) > 1e-12) ++nonzero;
    std::cout << nonzero << ")\n";

    // Save IR to simple CSV for offline analysis (optional)
    std::cout << "Saving IR to 'ir_output.csv'...\n";
    {
        FILE* f = fopen("ir_output.csv","w");
        if (f) {
            fprintf(f, "time_sec,amplitude\n");
            for (size_t i=0;i<ir.bins.size();++i) {
                double t = static_cast<double>(i) / 48000.0;
                fprintf(f, "%.8f,%.12f\n", t, ir.bins[i]);
            }
            fclose(f);
            std::cout << "Saved.\n";
        } else {
            std::cout << "Failed to save IR.\n";
        }
    }

    std::cout << "Done.\n";
    return 0;
}