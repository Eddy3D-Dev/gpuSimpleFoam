// The four thrust algorithms gsAmg uses, as std:: loops on the shared memory
// after waiting for the GPU. They run only while a hierarchy is built.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#ifndef gsThrust_h
#define gsThrust_h

#include "gsMetal.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace thrust
{

template<class T> struct device_ptr
{
    T* p;
    explicit device_ptr(T* q) : p(q) {}
};

namespace cuda
{
    struct policy {};
    struct par_t { policy on(cudaStream_t) const { return policy(); } };
    static const par_t par = par_t();
}

//- Host view of [a, b); null if empty
template<class T> T* gsHost(const device_ptr<T> a, const device_ptr<T> b)
{
    if (a.p == b.p) return nullptr;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) throw std::string("thrust: ") + cudaGetErrorString(e);
    T* h = gsmHostPtr(a.p);
    if (!h || gsmHostPtr(b.p - 1) != h + (b.p - a.p) - 1)
    {
        throw std::string("thrust: not a device range");
    }
    return h;
}

template<class T>
void exclusive_scan(cuda::policy, device_ptr<T> a, device_ptr<T> b, device_ptr<T> out)
{
    const T* h = gsHost(a, b);
    if (!h) return;
    const size_t n = b.p - a.p;
    T* o = gsHost(out, device_ptr<T>(out.p + n));
    T s = 0;
    for (size_t i = 0; i < n; i++) { const T v = h[i]; o[i] = s; s += v; }
}

template<class T>
void inclusive_scan(cuda::policy, device_ptr<T> a, device_ptr<T> b, device_ptr<T> out)
{
    const T* h = gsHost(a, b);
    if (!h) return;
    const size_t n = b.p - a.p;
    std::partial_sum(h, h + n, gsHost(out, device_ptr<T>(out.p + n)));
}

template<class T> void sequence(cuda::policy, device_ptr<T> a, device_ptr<T> b)
{
    T* h = gsHost(a, b);
    if (h) std::iota(h, h + (b.p - a.p), T(0));
}

template<class K, class V>
void sort_by_key(cuda::policy, device_ptr<K> a, device_ptr<K> b, device_ptr<V> v)
{
    K* k = gsHost(a, b);
    if (!k) return;
    const size_t n = b.p - a.p;
    V* w = gsHost(v, device_ptr<V>(v.p + n));
    std::vector<std::pair<K, V>> t(n);
    for (size_t i = 0; i < n; i++) t[i] = {k[i], w[i]};
    std::stable_sort(t.begin(), t.end(),
        [](const std::pair<K, V>& x, const std::pair<K, V>& y) { return x.first < y.first; });
    for (size_t i = 0; i < n; i++) { k[i] = t[i].first; w[i] = t[i].second; }
}

} // namespace thrust

#endif
