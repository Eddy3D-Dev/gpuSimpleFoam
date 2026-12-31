// The scheduler of include/cuda_runtime.h: threads of a block as coroutines.
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#include "cuda_runtime.h"
#include <exception>

thread_local cushimDim blockIdx, threadIdx, blockDim, gridDim;
thread_local double* cushim::warpSlots = nullptr;
thread_local unsigned char* cushim::warpTurn = nullptr;
std::vector<std::function<void()>>* cushim::capture = nullptr;

// switchTo(from, to): save the callee-saved registers and the stack pointer, take the other's
#if defined(__x86_64__)
asm(R"(
.text
.globl cushim_switch
cushim_switch:
    pushq %rbp; pushq %rbx; pushq %r12; pushq %r13; pushq %r14; pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15; popq %r14; popq %r13; popq %r12; popq %rbx; popq %rbp
    ret
)");
const int savedRegisters = 6;
#elif defined(__aarch64__)
asm(R"(
.text
.globl cushim_switch
cushim_switch:
    sub sp, sp, #176
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]
    stp x23, x24, [sp, #96]
    stp x25, x26, [sp, #112]
    stp x27, x28, [sp, #128]
    str x29, [sp, #144]
    str x30, [sp, #160]
    mov x9, sp
    str x9, [x0]
    mov sp, x1
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp x19, x20, [sp, #64]
    ldp x21, x22, [sp, #80]
    ldp x23, x24, [sp, #96]
    ldp x25, x26, [sp, #112]
    ldp x27, x28, [sp, #128]
    ldr x29, [sp, #144]
    ldr x30, [sp, #160]
    add sp, sp, #176
    ret
)");
const int savedRegisters = 20;   // slots under the return address, the padding to 16 bytes included
#else
#error "cushim.cpp has a stack switch for x86-64 and arm64 only"
#endif
extern "C" void cushim_switch(void** from, void* to);

namespace
{
const size_t stackBytes = 64*1024;
enum State { ready, atBlock, atWarp, done };

struct Scheduler
{
    int n = 0;
    std::vector<char> stacks;
    std::vector<void*> sp;
    std::vector<State> state;
    std::vector<double> slots;
    std::vector<unsigned char> turn;
    std::vector<int> go;
    void* home = nullptr;
    int current = 0;
    void (*body)(void*) = nullptr;
    void* arg = nullptr;

    void reserve(const int threads)
    {
        if (threads <= n) return;
        n = threads;
        stacks.resize(n*stackBytes);
        sp.resize(n);
        state.resize(n);
        slots.resize(2*((n + 31)/32*32));
        turn.resize(n);
        go.resize(n);
        cushim::warpSlots = slots.data();
        cushim::warpTurn = turn.data();
    }
};
thread_local Scheduler sch;

void entry()
{
    sch.body(sch.arg);
    sch.state[sch.current] = done;
    cushim_switch(&sch.sp[sch.current], sch.home);
    std::terminate();
}

void run(const int t)
{
    sch.current = t;
    threadIdx.x = t;
    sch.state[t] = ready;
    cushim_switch(&sch.home, sch.sp[t]);
}

void runBlock(const int threads)
{
    bool suspended = false;
    // a thread that finishes hands its stack to the next one, so a kernel without
    // barriers runs on one stack; the tops are staggered across cache sets
    int free = 0;
    std::fill(sch.turn.begin(), sch.turn.end(), 0);
    for (int t = 0; t < threads; t++)
    {
        // a stack that starts in entry(), aligned as after a call
        void** top = reinterpret_cast<void**>
        (
            reinterpret_cast<uintptr_t>(sch.stacks.data() + (free + 1)*stackBytes - (free % 61)*192) & ~uintptr_t(63)
        );
        *--top = nullptr;
        *--top = reinterpret_cast<void*>(entry);
        for (int r = 0; r < savedRegisters; r++) *--top = nullptr;
        sch.sp[t] = top;
        run(t);
        if (sch.state[t] != done)
        {
            suspended = true;
            free++;
        }
    }
    while (suspended)
    {
        suspended = false;
        bool moved = false;
        // a barrier opens when no thread of its group is anywhere but at it or done
        const auto open = [&](const int a, const int b, const State s)
        {
            int n = 0;
            for (int t = a; t < b; t++)
            {
                if (sch.state[t] == s) sch.go[n++] = t;
                else if (sch.state[t] != done) return;
            }
            moved = moved || n > 0;
            for (int i = 0; i < n; i++) run(sch.go[i]);
        };
        for (int w = 0; w < threads; w += 32) open(w, std::min(w + 32, threads), atWarp);
        open(0, threads, atBlock);
        for (int t = 0; t < threads; t++) suspended = suspended || sch.state[t] != done;
        if (suspended && !moved) throw std::string("cushim: the threads of a block wait at different barriers");
    }
}
}

void cushim::barrier(const bool warp)
{
    const int t = sch.current;
    sch.state[t] = warp ? atWarp : atBlock;
    cushim_switch(&sch.sp[t], sch.home);
}

void cushim::launchImpl(const int grid, const int block, void (*body)(void*), void* arg)
{
    std::string error;
    #pragma omp parallel if (grid > 3)
    {
        sch.reserve(block);
        sch.body = body;
        sch.arg = arg;
        gridDim.x = grid;
        blockDim.x = block;
        #pragma omp for schedule(static)
        for (int b = 0; b < grid; b++)
        {
            blockIdx.x = b;
            try { runBlock(block); }
            catch (const std::string& e)
            {
                #pragma omp critical
                error = e;
            }
        }
    }
    if (!error.empty()) throw error;
}
