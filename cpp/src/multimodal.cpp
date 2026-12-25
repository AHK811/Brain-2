#include "brainlab/multimodal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace brainlab {

InputSegment InputSegment::text(std::vector<std::uint32_t> ids) {
    return InputSegment{SegmentKind::text_tokens, std::move(ids), {}};
}

InputSegment InputSegment::image(std::vector<float> projected_embeddings) {
    return InputSegment{SegmentKind::image_embeddings, {}, std::move(projected_embeddings)};
}

InputSegment InputSegment::audio(std::vector<float> projected_embeddings) {
    return InputSegment{SegmentKind::audio_embeddings, {}, std::move(projected_embeddings)};
}

std::vector<float> assemble_embeddings(
    const ModelShape& shape,
    const std::vector<float>& token_embedding_table,
    const std::vector<InputSegment>& segments
) {
    if (shape.vocab_size == 0 || shape.d_model == 0 || shape.context_len == 0) {
        throw std::invalid_argument("model dimensions and context length must be positive");
    }
    if (shape.vocab_size > std::numeric_limits<std::size_t>::max() / shape.d_model) {
        throw std::invalid_argument("token embedding table shape overflows size_t");
    }
    const std::size_t expected_table_values = shape.vocab_size * shape.d_model;
    if (token_embedding_table.size() != expected_table_values) {
        throw std::invalid_argument("token embedding table has an invalid size");
    }
    if (segments.empty()) {
        throw std::invalid_argument("multimodal input needs at least one segment");
    }
    if (shape.context_len > std::numeric_limits<std::size_t>::max() / shape.d_model) {
        throw std::invalid_argument("context embedding size overflows size_t");
    }

    std::vector<float> output;
    output.reserve(shape.context_len * shape.d_model);
    std::size_t sequence_tokens = 0;

    for (const auto& segment : segments) {
        if (segment.kind == SegmentKind::text_tokens) {
            if (segment.token_ids.empty() || !segment.embeddings.empty()) {
                throw std::invalid_argument("text segment needs token IDs only");
            }
            for (const auto token_id : segment.token_ids) {
                if (token_id >= shape.vocab_size) {
                    throw std::out_of_range("text token ID is outside the model vocabulary");
                }
                if (sequence_tokens >= shape.context_len) {
                    throw std::length_error("multimodal sequence exceeds context length");
                }
                const std::size_t start = static_cast<std::size_t>(token_id) * shape.d_model;
                output.insert(
                    output.end(),
                    token_embedding_table.begin() + static_cast<std::ptrdiff_t>(start),
                    token_embedding_table.begin() + static_cast<std::ptrdiff_t>(start + shape.d_model)
                );
                ++sequence_tokens;
            }
        } else {
            if (!segment.token_ids.empty() || segment.embeddings.empty()) {
                throw std::invalid_argument("media segment needs projected embeddings only");
            }
            if (segment.embeddings.size() % shape.d_model != 0) {
                throw std::invalid_argument("media embedding length is not divisible by d_model");
            }
            if (!std::all_of(
                    segment.embeddings.begin(),
                    segment.embeddings.end(),
                    [](float value) { return std::isfinite(value); }
                )) {
                throw std::invalid_argument("media embeddings must contain only finite values");
            }
            const std::size_t media_tokens = segment.embeddings.size() / shape.d_model;
            if (media_tokens > shape.context_len - sequence_tokens) {
                throw std::length_error("multimodal sequence exceeds context length");
            }
            output.insert(output.end(), segment.embeddings.begin(), segment.embeddings.end());
            sequence_tokens += media_tokens;
        }
    }
    if (sequence_tokens == 0) {
        throw std::invalid_argument("multimodal input cannot be empty");
    }
    return output;
}

}  // namespace brainlab
