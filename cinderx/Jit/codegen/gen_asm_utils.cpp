// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/codegen/gen_asm_utils.h"

#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/codegen/environ.h"

using namespace asmjit;

#if defined(CINDER_AARCH64) && PY_VERSION_HEX < 0x030C0000
extern "C" uint8_t Ci_JitGraveyardPending311;
extern "C" PyObject* Ci_JitShell311_SweepGraveyardOnReturn(PyObject* result);
#endif

namespace jit::codegen {

namespace {
void recordDebugEntry(Environ& env, const jit::lir::Instruction* instr) {
  if (instr->origin() == nullptr) {
    return;
  }
  asmjit::Label addr = env.as->newLabel();
  env.as->bind(addr);
  env.pending_debug_locs.emplace_back(addr, instr->origin());
}
} // namespace

void emitCall(
    Environ& env,
    asmjit::Label label,
    const jit::lir::Instruction* instr) {
#if defined(CINDER_X86_64)
  env.as->call(label);
#elif defined(CINDER_AARCH64)
  env.as->bl(label);
#else
  CINDER_UNSUPPORTED
#endif
  recordDebugEntry(env, instr);
}

void emitCall(Environ& env, uint64_t func, const jit::lir::Instruction* instr) {
#if defined(CINDER_X86_64)
  env.as->call(func);
#elif defined(CINDER_AARCH64)
  env.as->bl(func);
#else
  CINDER_UNSUPPORTED
#endif
  recordDebugEntry(env, instr);
}

#if defined(CINDER_AARCH64) && PY_VERSION_HEX < 0x030C0000
void emitGraveyardReturn311(Environ& env, bool frame_count_in_x10) {
  auto* as = env.as;
  Label ret = as->newLabel();
  Label sweep = as->newLabel();
  if (frame_count_in_x10) {
    as->cbnz(a64::x10, ret);
  }
  auto pending = reinterpret_cast<uint64_t>(&Ci_JitGraveyardPending311);
  auto label = env.const_pool_labels.find(pending);
  if (label == env.const_pool_labels.end()) {
    label = env.const_pool_labels.emplace(pending, as->newLabel()).first;
  }
  as->ldr(a64::x16, a64::ptr(label->second));
  as->ldrb(a64::w16, a64::ptr(a64::x16));
  as->cbnz(a64::w16, sweep);
  as->bind(ret);
  as->ret(arch::lr);
  as->bind(sweep);
  // A tail branch leaves LR pointing at the original caller and keeps the
  // result in x0. The sweep can free the code that emitted this branch.
  as->mov(
      a64::x16,
      reinterpret_cast<uint64_t>(&Ci_JitShell311_SweepGraveyardOnReturn));
  as->br(a64::x16);
}
#endif

} // namespace jit::codegen
