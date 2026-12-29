#include "../external/catch.hpp"
#include "Config.hpp"
#include "FeedForwardNeuralNetwork.hpp"
#include "Population.hpp"

#include "Utils.hpp"
Rng rng_xor = Rng(1);

TEST_CASE("SIMPLE XOR TEST") {
  NeatConfig config;
  config.num_inputs = 2;
  Population pop(config, rng_xor);

  Individual best_individual = pop.run([](auto begin, auto end) {
    static const std::vector<std::pair<std::vector<double>, double>> xor_data =
        {{{0.0, 0.0}, 0.0},
         {{0.0, 1.0}, 1.0},
         {{1.0, 0.0}, 1.0},
         {{1.0, 1.0}, 0.0}};

    for (auto it = begin; it != end; ++it) {
      FeedForwardNeuralNetwork nn =
          FeedForwardNeuralNetwork::create_nn_from_gene(it->genome);
      double fitness = 4.0;

      for (const auto &[input, target] : xor_data) {
        std::vector<double> output = nn.activate(input);
        double error = target - output[0];
        fitness -= (error * error);
      }

      it->fitness = (std::max(0.0, fitness));
    }
  });

  FeedForwardNeuralNetwork best_nn =
      FeedForwardNeuralNetwork::create_nn_from_gene(best_individual.genome);

  std::vector<double> out_00 = best_nn.activate({0.0, 0.0});
  std::vector<double> out_01 = best_nn.activate({0.0, 1.0});
  std::vector<double> out_10 = best_nn.activate({1.0, 0.0});
  std::vector<double> out_11 = best_nn.activate({1.0, 1.0});

  REQUIRE(out_00[0] < 0.5);
  REQUIRE(out_01[0] > 0.5);
  REQUIRE(out_10[0] > 0.5);
  REQUIRE(out_11[0] < 0.5);
}
