#include "brainlab/multimodal.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Function>
void require_throws(Function&& function, const std::string& message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_segment_order_and_token_lookup() {
    const brainlab::ModelShape shape{4, 4, 4};
    std::vector<float> table;
    for (int value = 0; value < 16; ++value) {
        table.push_back(static_cast<float>(value));
    }
    const auto actual = brainlab::assemble_embeddings(
        shape,
        table,
        {
            brainlab::InputSegment::text({1}),
            brainlab::InputSegment::image({100.0F, 101.0F, 102.0F, 103.0F}),
            brainlab::InputSegment::audio({200.0F, 201.0F, 202.0F, 203.0F}),
            brainlab::InputSegment::text({3}),
        }
    );
    const std::vector<float> expected{
        4.0F, 5.0F, 6.0F, 7.0F,
        100.0F, 101.0F, 102.0F, 103.0F,
        200.0F, 201.0F, 202.0F, 203.0F,
        12.0F, 13.0F, 14.0F, 15.0F,
    };
    require(actual == expected, "segments were not assembled in order");
}

void test_rejects_invalid_media_and_tokens() {
    const brainlab::ModelShape shape{4, 4, 4};
    const std::vector<float> table(16, 0.0F);
    require_throws<std::invalid_argument>(
        [&] {
            brainlab::assemble_embeddings(
                shape, table, {brainlab::InputSegment::image({1.0F, 2.0F, 3.0F})}
            );
        },
        "media feature width mismatch was accepted"
    );
    require_throws<std::invalid_argument>(
        [&] {
            brainlab::assemble_embeddings(
                shape,
                table,
                {brainlab::InputSegment::audio({
                    1.0F, std::numeric_limits<float>::quiet_NaN(), 3.0F, 4.0F
                })}
            );
        },
        "non-finite audio embedding was accepted"
    );
    require_throws<std::out_of_range>(
        [&] {
            brainlab::assemble_embeddings(
                shape, table, {brainlab::InputSegment::text({4})}
            );
        },
        "out-of-vocabulary token was accepted"
    );
}

void test_rejects_context_overflow_and_empty_inputs() {
    const brainlab::ModelShape shape{4, 4, 4};
    const std::vector<float> table(16, 0.0F);
    require_throws<std::length_error>(
        [&] {
            brainlab::assemble_embeddings(
                shape, table, {brainlab::InputSegment::text({0, 1, 2, 3, 0})}
            );
        },
        "context overflow was accepted"
    );
    require_throws<std::invalid_argument>(
        [&] { brainlab::assemble_embeddings(shape, table, {}); },
        "empty multimodal input was accepted"
    );
}

}  // namespace

int main() {
    try {
        test_segment_order_and_token_lookup();
        test_rejects_invalid_media_and_tokens();
        test_rejects_context_overflow_and_empty_inputs();
    } catch (const std::exception& error) {
        std::cerr << "C++ multimodal contract test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "C++ multimodal contract tests passed\n";
    return 0;
}
