// Red-team check: how fast does RISCV_DEBUG_REG_WALL_CLOCK_L tick? Spin for CYC ticks; the host times the op.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t cyc = get_arg_val<uint32_t>(0);
    volatile uint32_t* c = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = *c;
    while (*c - t0 < cyc) {}
}
