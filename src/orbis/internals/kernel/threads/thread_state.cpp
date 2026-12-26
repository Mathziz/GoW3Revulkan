// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <memory>
#include "orbis/common/thread.h"
#include "orbis/common/util.h"
#include "orbis/internals/kernel/posix_error.h"
#include "orbis/internals/kernel/threads/pthread.h"
#include "orbis/internals/kernel/threads/sleepq.h"
#include "orbis/internals/kernel/threads/thread_state.h"
#include "orbis/core/memory.h"
#include "orbis/core/tls.h"

namespace Libraries::Kernel {

constinit thread_local Pthread* g_curthread{};

Core::Tcb* TcbCtor(Pthread* thread, int initial);
void TcbDtor(Core::Tcb* oldtls);

ThreadState::ThreadState() {
    // Reserve memory for maximum amount of threads allowed.
    auto* memory = Core::Memory::Instance();
    auto& impl = memory->GetAddressSpace();
    static constexpr u32 ThrHeapSize = Common::AlignUp(sizeof(Pthread) * MaxThreads, 16_KB);
    void* heap_addr{};
    const int ret = memory->MapMemory(&heap_addr, impl.SystemReservedVirtualBase(), ThrHeapSize,
                                      Core::MemoryProt::CpuReadWrite, Core::MemoryMapFlags::NoFlags,
                                      Core::VMAType::File, "ThrHeap");
    ASSERT_MSG(ret == 0, "Unable to allocate thread heap memory {}", ret);
    thread_heap.Initialize(heap_addr, ThrHeapSize);
    reaper = std::jthread{[this](std::stop_token stop) { ReapExited(stop); }};
}

void ThreadState::Collect(Pthread* curthread) {
    std::list<Pthread*> work_list;
    {
        std::scoped_lock lk{thread_list_lock};
        /* The reaper drops the initial reference: every native thread in the list has ended. */
        work_list.swap(gc_list);
        for (Pthread* td : work_list) {
            FreeStack(&td->attr);
        }
    }
    for (Pthread* td : work_list) {
        Free(curthread, td);
    }
}

void ThreadState::TryCollect(Pthread* thread) {
    if (!thread->ShouldCollect()) {
        thread->lock->unlock();
        return;
    }

    thread->refcount++;
    thread->lock->unlock();
    std::scoped_lock lk{thread_list_lock};
    /* Released before the list lock: from there on Collect may recycle the thread. */
    std::scoped_lock thread_lk{*thread->lock};
    thread->refcount--;
    if (thread->ShouldCollect()) {
        threads.erase(thread);
        gc_list.push_back(thread);
    }
}

void ThreadState::Exiting(Pthread* thread) {
    {
        std::scoped_lock lk{exited_lock};
        exited.push_back(thread);
    }
    exited_cv.notify_one();
}

void ThreadState::ReapExited(std::stop_token stop) {
    Common::SetCurrentThreadName("GOW3 guest thread reaper");
    std::unique_lock lk{exited_lock};
    while (exited_cv.wait(lk, stop, [this] { return !exited.empty(); })) {
        Pthread* thread = exited.front();
        exited.pop_front();
        lk.unlock();
        /* Not confirmed: the thread may still run on its stack, so its reference stays for good. */
        if (thread->native_thr->Join()) {
            {
                std::scoped_lock wait_lock{thread->join_wait_mutex};
                thread->tid.store(TidTerminated, std::memory_order_release);
            }
            thread->tid.notify_all();
            thread->join_wait_cv.notify_all();
            RefDelete(thread);
        }
        lk.lock();
    }
}

Pthread* ThreadState::Alloc(Pthread* curthread) {
    Pthread* thread = nullptr;
    if (curthread != nullptr) {
        if (GcNeeded()) {
            Collect(curthread);
        }
        if (!free_threads.empty()) {
            std::scoped_lock lk{free_thread_lock};
            if (!free_threads.empty()) {
                thread = free_threads.back();
                free_threads.pop_back();
            }
        }
    }
    if (thread == nullptr) {
        if (static_cast<size_t>(total_threads) > MaxThreads) {
            return nullptr;
        }
        total_threads.fetch_add(1);
        thread = thread_heap.Allocate();
        if (thread == nullptr) {
            total_threads.fetch_sub(1);
            return nullptr;
        }
    }
    Core::Tcb* tcb = nullptr;
    if (curthread != nullptr) {
        std::scoped_lock lk{tcb_lock};
        tcb = TcbCtor(thread, 0 /* not initial tls */);
    } else {
        tcb = TcbCtor(thread, 1 /* initial tls */);
    }
    if (tcb != nullptr) {
        // Initialize thread struct memory to 0. This is safe since it will be constructed
        // immediately after.
        std::memset(static_cast<void*>(thread), 0, sizeof(Pthread));
        std::construct_at(thread);
        thread->tcb = tcb;
        thread->sleepqueue = new SleepQueue{};
    } else {
        thread_heap.Free(thread);
        total_threads.fetch_sub(1);
        thread = nullptr;
    }
    return thread;
}

void ThreadState::Free(Pthread* curthread, Pthread* thread) {
    if (curthread != nullptr) {
        std::scoped_lock lk{tcb_lock};
        TcbDtor(thread->tcb);
    } else {
        TcbDtor(thread->tcb);
    }
    delete thread->sleepqueue;
    /* Alloc clears the memory and constructs the thread anew, also one from the cache. */
    std::destroy_at(thread);
    bool should_free;
    {
        std::scoped_lock lk{free_thread_lock};
        if (free_threads.size() >= MaxCachedThreads) {
            should_free = true;
        } else {
            should_free = false;
            free_threads.push_back(thread);
        }
    }
    if (should_free) {
        thread_heap.Free(thread);
        total_threads.fetch_sub(1);
    }
}

int ThreadState::FindThread(Pthread* thread, const bool include_dead) {
    if (thread == nullptr) {
        return POSIX_EINVAL;
    }
    std::scoped_lock lk{thread_list_lock};
    const auto it = threads.find(thread);
    if (it == threads.end()) {
        return POSIX_ESRCH;
    }
    thread->lock->lock();
    if (!include_dead && thread->state == PthreadState::Dead) {
        thread->lock->unlock();
        return POSIX_ESRCH;
    }
    return 0;
}

int ThreadState::RefAdd(Pthread* thread, bool include_dead) {
    if (thread == nullptr) {
        /* Invalid thread: */
        return POSIX_EINVAL;
    }

    if (int ret = FindThread(thread, include_dead); ret != 0) {
        return ret;
    }

    thread->refcount++;
    thread->lock->unlock();
    return 0;
}

void ThreadState::RefDelete(Pthread* thread) {
    thread->lock->lock();
    thread->refcount--;
    TryCollect(thread);
}

} // namespace Libraries::Kernel
