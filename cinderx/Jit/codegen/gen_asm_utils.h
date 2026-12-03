// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/debug_info.h"
#include "cinderx/Jit/lir/instruction.h"

#include <asmjit/asmjit.h>

namespace jit::codegen {

struct Environ;

// Emit a call and record the unit state at the program point following the
// call.
//
// Use this when emitting calls from custom actions. This will update the JIT's
// internal metadata so that the location in the generated code can be mapped
// back to the bytecode instruction that produced it.
void emitCall(
    Environ& env,
    asmjit::Label label,
    const jit::lir::Instruction* instr);
void emitCall(Environ& env, uint64_t func, const jit::lir::Instruction* instr);

#if defined(CINDER_AARCH64) && PY_VERSION_HEX < 0x030C0000
// Finish an object return after the original SP, FP and LR are restored.
// The body exit already has the decremented active frame count in x10.
void emitGraveyardReturn311(Environ& env, bool frame_count_in_x10);
#endif

} // namespace jit::codegen
