cmake_minimum_required(VERSION 3.23)
project(NEAT_Library VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

include(FetchContent)
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# Core Library 
add_library(neat_core STATIC
  src/Crossover.cpp
  src/FeedForwardNeuralNetwork.cpp
  src/Genotype.cpp
  src/Mutation.cpp
  src/NetworkPersistence.cpp
  src/Population.cpp
)

target_link_libraries(neat_core PRIVATE nlohmann_json::nlohmann_json)

target_include_directories(neat_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/external
)

# Executable tests
add_executable(neat_tests
    tests/test_main.cpp
    tests/test_cycle.cpp
    tests/test_mutation.cpp
    tests/test_genome.cpp
    tests/test_crossover.cpp
    tests/test_feedforwardneuralnetwork.cpp
    tests/test_population.cpp
    tests/test_network_persistence.cpp
    tests/test_boolean_tasks.cpp
    tests/test_xor.cpp
)

target_link_libraries(neat_tests PRIVATE neat_core)
target_include_directories(neat_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external)
add_test(NAME RunNeatTests COMMAND neat_tests)

# Uncomment below for address sanitizer, causes slow execution
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -g")
