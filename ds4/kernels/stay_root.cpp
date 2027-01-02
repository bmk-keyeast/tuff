// A program that stays on the card (S61), root: every round, take the input from the host (HOST), hand it to all workers (CARD: one multicast and a flag), collect one piece
// of the output from each, send it to the host. Every wait ends after LIMIT cycles, so the program always ends by itself. log: [0] rounds done, [1] what timed out, then
// cycles of the card's part per round.
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
constexpr uint32_t NW = get_compile_time_arg_val(0), ROUNDS = get_compile_time_arg_val(1), IN = get_compile_time_arg_val(2), OUT = get_compile_time_arg_val(3), LIMIT = get_compile_time_arg_val(4);
constexpr uint32_t CFG_H2D = get_compile_time_arg_val(5), CFG_D2H = get_compile_time_arg_val(6), NLOG = 2000;
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
void kernel_main() {
    const uint32_t buf = get_arg_val<uint32_t>(0), x0 = get_arg_val<uint32_t>(1), y0 = get_arg_val<uint32_t>(2), x1 = get_arg_val<uint32_t>(3), y1 = get_arg_val<uint32_t>(4);
    volatile tt_l1_ptr uint32_t* log = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 32768);
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t go_at = get_semaphore(1);
    log[0] = 0; log[1] = 0;
#ifdef HOST
    SocketReceiverInterface rx = create_receiver_socket_interface(CFG_H2D);
    set_receiver_socket_page_size(rx, IN);
    SocketSenderInterface tx = create_sender_socket_interface(CFG_D2H);
    set_sender_socket_page_size(tx, OUT);
    const uint64_t host = (static_cast<uint64_t>(tx.d2h.data_addr_hi) << 32) | tx.downstream_fifo_addr;
#endif
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        uint32_t src = buf, t = now();
#ifdef HOST
        while (!socket_wait_for_pages(rx, 1, 64)) if (now() - t > LIMIT) { log[1] = 1; break; }
        if (log[1]) break;
        src = rx.read_ptr;
#endif
        const uint32_t t0 = now();
#ifdef CARD
        noc_async_write_multicast(src, get_noc_multicast_addr(x0, y0, x1, y1, buf), IN, NW);
        noc_async_writes_flushed();
        *go = r + 1;
        noc_semaphore_set_multicast(go_at, get_noc_multicast_addr(x0, y0, x1, y1, go_at), NW);
        t = now();
        do { invalidate_l1_cache(); } while (*done < NW && now() - t < LIMIT);
        if (*done < NW) { log[1] = 2; break; }
        *done = 0;
        src = buf + 16384;
#endif
        const uint32_t dt = now() - t0;
        if (r < NLOG) log[2 + r] = dt;
#ifdef HOST
        noc_async_writes_flushed();                          // the multicast has left the FIFO: its page is free
        socket_pop_pages(rx, 1); socket_notify_sender(rx);
        socket_reserve_pages(tx, 1);                         // never waits: the host reads every page before it sends the next one
        noc_write_init_state<write_cmd_buf>(NOC_INDEX, NOC_UNICAST_WRITE_VC);
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(NOC_INDEX, src, tx.d2h.pcie_xy_enc, host + tx.write_ptr, OUT, 1);
        noc_async_writes_flushed();
        noc_async_write_clear_pcie_state(NOC_INDEX, write_cmd_buf);   // else the next on-chip write on this buffer goes to the host's address (red-team fix)
        socket_push_pages(tx, 1); socket_notify_receiver(tx);
#endif
        log[0] = r + 1;
    }
#ifdef HOST
    update_socket_config(rx); update_socket_config(tx);
#endif
    noc_async_write_barrier();
}
