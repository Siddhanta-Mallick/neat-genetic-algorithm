Build test executable with `-g` flag (for attaching to debuggers) : `cmake -B build -DCMAKE_BUILD_TYPE=Debug`


Build test executable without any debug support : `cmake -B build -DCMAKE_BUILD_TYPE=Release`


Compile and run tests : `cmake --build build && ./build/neat_tests`

Each `Population` owns its random generator. Construct one with `Population(config, 42)` for a reproducible seed, or `Population(config)` to seed from the system. Crossover and mutation use that population's generator; populations do not share random state.

## Monitor evolution

Pass a positive reporting interval and a callback to inspect the all-time best
after every N evaluated generations and after the final generation:

```cpp
Individual best = population.run(evaluate_fitness, 100,
    [](int generation, const Individual& best_so_far) {
        auto network = FeedForwardNeuralNetwork::create_nn_from_gene(best_so_far.genome);
        show_pendulum_simulation(network);
    });
```

Generation numbers start at 1. The callback runs synchronously, so evolution
waits for it to return. Its individual reference is for the duration of the
call; copy anything needed afterwards. `population.run(evaluate_fitness)`
continues to work without a callback.

## Save and load a network

The build fetches the pinned `nlohmann/json` dependency during CMake configuration.
To save the best individual after running a population, convert its genome into
a feed-forward network:

```cpp
#include "FeedForwardNeuralNetwork.hpp"
#include "NetworkPersistence.hpp"

Individual best = population.run(evaluate_fitness);
auto network = FeedForwardNeuralNetwork::create_nn_from_gene(best.genome);
NetworkPersistence::save(network, "best-network.json");

auto restored = NetworkPersistence::load("best-network.json");
auto outputs = restored.activate({0.0, 1.0});
```

Files are versioned JSON inference artifacts. They do not contain a population
or the state needed to resume evolution. Saving or loading fails with
`std::runtime_error` for invalid data or file errors.
