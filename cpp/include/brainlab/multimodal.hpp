#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace brainlab {

enum class SegmentKind {
    text_tokens,
    image_embeddings,
    audio_embeddings,
};

struct ModelShape {
    std::size_t vocab_size;
    std::size_t d_model;
    std::size_t context_len;
};

struct InputSegment {
    SegmentKind kind;
    std::vector<std::uint32_t> token_ids;
    std::vector<float> embeddings;

    static InputSegment text(std::vector<std::uint32_t> ids);
    static InputSegment image(std::vector<float> projected_embeddings);
    static InputSegment audio(std::vector<float> projected_embeddings);
};

// Assemble text token embeddings and already-projected image/audio embeddings in
// causal sequence order. Media features must have width == d_model.
std::vector<float> assemble_embeddings(
    const ModelShape& shape,
    const std::vector<float>& token_embedding_table,
    const std::vector<InputSegment>& segments
);

}  // namespace brainlab
