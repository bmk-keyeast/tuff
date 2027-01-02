// Shared by the indexer kernels (S31). Exact top-K over all workers' scores without sorting: scores become order-preserving integers;
// in each round every worker adds its counts of the next DB bits (among the keys that still match the prefix) to the root's
// bins with NoC atomics, and the root picks the digit in which the K-th largest key lies.
#pragma once
#include "api/dataflow/dataflow_api.h"
constexpr uint32_t DB = 5, BINS = 1 << DB, ROUNDS = 7;           // digits of 5 bits from the top: shifts 27, 22, .., 2, then 0 (2 bits)
inline uint32_t shift_of(uint32_t r) { return r < 6 ? 27 - 5 * r : 0; }
inline uint32_t digit_mask(uint32_t r) { return r < 6 ? 31 : 3; }
struct Mail { uint32_t prefix, final_; uint32_t offset[120]; };  // root -> workers
