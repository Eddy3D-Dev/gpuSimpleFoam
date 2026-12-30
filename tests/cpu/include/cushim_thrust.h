// The Thrust calls libgpuSimple makes, on the CPU (tests only).
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#ifndef cushim_thrust_h
#define cushim_thrust_h
#include <cuda_runtime.h>
#include <numeric>

namespace thrust
{
template<class T> T* device_ptr(T* p) { return p; }
namespace cuda { struct policy { policy on(cudaStream_t) const { return *this; } }; static const policy par{}; }
template<class T> void inclusive_scan(cuda::policy, T* a, T* e, T* o) { std::partial_sum(a, e, o); }
template<class T> void exclusive_scan(cuda::policy, T* a, T* e, T* o)
{
    T s = 0;
    for (; a != e; ++a, ++o) { const T v = *a; *o = s; s += v; }
}
template<class T> void sequence(cuda::policy, T* a, T* e) { std::iota(a, e, T(0)); }
template<class K, class V> void sort_by_key(cuda::policy, K* a, K* e, V* v)
{
    std::vector<std::pair<K, V>> t(e - a);
    for (size_t i = 0; i < t.size(); i++) t[i] = {a[i], v[i]};
    std::stable_sort(t.begin(), t.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    for (size_t i = 0; i < t.size(); i++) { a[i] = t[i].first; v[i] = t[i].second; }
}
}
#endif
