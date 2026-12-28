// Two exported ttnn functions whose headers the v0.84 packages leave out (topk.hpp is missing, sdpa.hpp includes a file
// that is). Signatures as in tt-metal v0.84.0.
#pragma once
#include <optional>
#include <tuple>
#include <vector>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/transformer/sdpa_config.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

namespace ttnn {
std::vector<Tensor> topk(const Tensor&, uint32_t k, int8_t dim, bool largest, bool sorted,
                         const std::optional<tt::tt_metal::MemoryConfig>& = std::nullopt,
                         const std::optional<tt::tt_metal::CoreRangeSet>& = std::nullopt, const std::optional<Tensor>& = std::nullopt,
                         std::optional<std::tuple<Tensor&, Tensor&>> = std::nullopt, bool stable = false);
namespace transformer {
Tensor scaled_dot_product_attention(
    const Tensor& q, const Tensor& k, const Tensor& v, const std::optional<Tensor>& attn_mask = std::nullopt, bool is_causal = true,
    std::optional<float> scale = std::nullopt, std::optional<uint32_t> sliding_window_size = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt, const std::optional<Tensor>& attention_sink = std::nullopt,
    const std::optional<Tensor>& cu_window_seqlens = std::nullopt, uint32_t windowed_q_token_offset = 0,
    const std::optional<Tensor>& windowed_q_token_offset_tensor = std::nullopt, bool output_concat_heads = false,
    const std::optional<Tensor>& attn_mask_block_map = std::nullopt);
}  // namespace transformer
}  // namespace ttnn
