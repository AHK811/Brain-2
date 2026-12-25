cmake_minimum_required(VERSION 3.16)
project(brainlab_multimodal_contract LANGUAGES CXX)

add_library(brainlab_multimodal src/multimodal.cpp)
target_include_directories(brainlab_multimodal PUBLIC include)
target_compile_features(brainlab_multimodal PUBLIC cxx_std_17)
target_compile_options(brainlab_multimodal PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(brainlab_multimodal_test tests/multimodal_test.cpp)
target_link_libraries(brainlab_multimodal_test PRIVATE brainlab_multimodal)
target_compile_features(brainlab_multimodal_test PRIVATE cxx_std_17)
target_compile_options(brainlab_multimodal_test PRIVATE -Wall -Wextra -Wpedantic -Werror)

enable_testing()
add_test(NAME multimodal_contract COMMAND brainlab_multimodal_test)
