// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "orbis/common/util.h"
#include "orbis/common/types.h"
#include "orbis/logging/log.h"
#include "orbis/internals/kernel/threads/pthread.h"
#include "thread.h"
#ifdef _WIN64
#include <windows.h>
#include "orbis/common/ntapi.h"
#else
#include <csignal>
#include <pthread.h>
#include <unistd.h>
#ifdef ARCH_X86_64
#include <xmmintrin.h>
#endif
#endif

namespace Core {

static constexpr u32 ORBIS_MXCSR = 0x9fc0;
static constexpr u32 ORBIS_FPUCW = 0x037f;

NativeThread::NativeThread() : native_handle{0} {}

NativeThread::~NativeThread() {}

int NativeThread::Create(ThreadFunc func, void* arg) {
#ifndef _WIN64
    pthread_t* pthr = reinterpret_cast<pthread_t*>(&native_handle);
    return pthread_create(pthr, nullptr, func, arg);
#else
    // Suspended until the handle is stored: a short thread may get to Exit and Join before CreateThread returns.
    const HANDLE thread = CreateThread(nullptr, 0, func, arg, CREATE_SUSPENDED, nullptr);
    if (thread == nullptr) {
        return GetLastError();
    }
    native_handle = thread;
    if (ResumeThread(thread) == static_cast<DWORD>(-1)) {
        const DWORD error = GetLastError();
        native_handle = nullptr;
        TerminateThread(thread, 0); // it never ran
        CloseHandle(thread);
        return error;
    }
    return 0;
#endif
}

void NativeThread::Exit() {
    if (!native_handle) {
        return;
    }

    tid = 0;

#ifdef _WIN64
    ExitThread(0); // the handle stays for Join
#else
    // Join frees the signal stack.
    constexpr stack_t sig_stack = {
        .ss_flags = SS_DISABLE,
    };
    sigaltstack(&sig_stack, nullptr);
    pthread_exit(nullptr);
#endif
}

bool NativeThread::Join() {
#ifdef _WIN64
    if (const DWORD waited = WaitForSingleObject(native_handle, INFINITE); waited != WAIT_OBJECT_0) {
        LOG_CRITICAL(Kernel_Pthread, "Waiting for a guest thread's end failed: {:#x}, error {}", waited,
                     GetLastError());
        return false;
    }
    CloseHandle(native_handle);
    native_handle = nullptr;
#else
    if (const int error = pthread_join(reinterpret_cast<pthread_t>(native_handle), nullptr); error != 0) {
        LOG_CRITICAL(Kernel_Pthread, "Waiting for a guest thread's end failed: error {}", error);
        return false;
    }
    native_handle = 0;
    free(sig_stack_ptr);
    sig_stack_ptr = nullptr;
#endif
    return true;
}

void NativeThread::Initialize() {
#ifdef ARCH_X86_64
    // Set MXCSR and FPUCW registers to the values used by Orbis.
    _mm_setcsr(ORBIS_MXCSR);
    asm volatile("fldcw %0" : : "m"(ORBIS_FPUCW));
#endif
#if _WIN64
    ASSERT_MSG(SetThreadPriorityBoost(GetCurrentThread(), TRUE),
               "Failed to disable guest thread priority boosts: {}", GetLastError());
    tid = GetCurrentThreadId();
#else
    tid = (u64)pthread_self();

    // Set up an alternate signal handler stack to avoid overflowing small thread stacks.
    const size_t page_size = getpagesize();
    const size_t sig_stack_size = Common::AlignUp(std::max<size_t>(64_KB, MINSIGSTKSZ), page_size);
    ASSERT_MSG(posix_memalign(&sig_stack_ptr, page_size, sig_stack_size) == 0,
               "Failed to allocate signal stack: {}", errno);

    stack_t sig_stack;
    sig_stack.ss_sp = sig_stack_ptr;
    sig_stack.ss_size = sig_stack_size;
    sig_stack.ss_flags = 0;
    ASSERT_MSG(sigaltstack(&sig_stack, nullptr) == 0, "Failed to set signal stack: {}", errno);
#endif
}

} // namespace Core
