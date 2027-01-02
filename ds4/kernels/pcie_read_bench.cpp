// S62: how long a read of host memory takes, seen by the card's own clock (no host software in it). Sizes from the arguments, N reads each, one at a time. log[s * N + i]: cycles.
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
void kernel_main() {
    constexpr uint32_t CFG = get_compile_time_arg_val(0), NS = get_compile_time_arg_val(1), N = get_compile_time_arg_val(2);
    const uint32_t buf = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* log = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 32768);
    SocketReceiverInterface rx = create_receiver_socket_interface(CFG);
    const uint64_t host = (static_cast<uint64_t>(rx.h2d.data_addr_hi) << 32) | rx.h2d.data_addr_lo;
    noc_async_read_barrier();
    for (uint32_t s = 0; s < NS; ++s) {
        const uint32_t size = get_arg_val<uint32_t>(1 + s);
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t t = now();
            noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(NOC_INDEX, rx.h2d.pcie_xy_enc, host, buf, size);
            noc_async_read_barrier();
            log[s * N + i] = now() - t;
        }
    }
    noc_async_read_clear_pcie_state(NOC_INDEX, read_cmd_buf);
}
