Build test executable with `-g` flag (for attaching to debuggers) : `cmake -B build -DCMAKE_BUILD_TYPE=Debug`


Build test executable without any debug support : `cmake -B build -DCMAKE_BUILD_TYPE=Release`


Compile and run tests : `cmake --build build && ./build/neat_tests`

Each `Population` owns its random generator. Construct one with `Population(config, 42)` for a reproducible seed, or `Population(config)` to seed from the system. Crossover and mutation use that population's generator; populations do not share random state.
