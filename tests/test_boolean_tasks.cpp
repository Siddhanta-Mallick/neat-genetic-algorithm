#include "../external/catch.hpp"
#include "Config.hpp"
#include "FeedForwardNeuralNetwork.hpp"
#include "Population.hpp"
#include "Utils.hpp"

#include <utility>
#include <vector>

using Example = std::pair<std::vector<double>, std::vector<double>>;

static void check_boolean_task(int inputs, int outputs,
                               const std::vector<Example> &examples) {
  Rng population_rng(1);
  NeatConfig config;
  config.num_inputs = inputs;
  config.num_outputs = outputs;
  config.population_size = 60;
  config.numGenerations = 30;
  Population population(config, population_rng);

  Individual best = population.run([&](auto begin, auto end) {
    for (auto it = begin; it != end; ++it) {
      auto network = FeedForwardNeuralNetwork::create_nn_from_gene(it->genome);
      double error = 0.0;
      for (const auto &[input, target] : examples) {
        auto actual = network.activate(input);
        for (size_t i = 0; i < target.size(); ++i) {
          double difference = target[i] - actual[i];
          error += difference * difference;
        }
      }
      it->fitness = -error;
    }
  });

  auto network = FeedForwardNeuralNetwork::create_nn_from_gene(best.genome);
  for (const auto &[input, target] : examples) {
    auto actual = network.activate(input);
    REQUIRE(actual.size() == target.size());
    for (size_t i = 0; i < target.size(); ++i) {
      INFO("output index " << i << ", target " << target[i]);
      if (target[i] == 0.0)
        CHECK(actual[i] < 0.5);
      else
        CHECK(actual[i] > 0.5);
    }
  }
}

TEST_CASE("Boolean identity evolves", "[boolean]") {
  check_boolean_task(1, 1, {{{0}, {0}}, {{1}, {1}}});
}

TEST_CASE("Boolean NOT evolves", "[boolean]") {
  check_boolean_task(1, 1, {{{0}, {1}}, {{1}, {0}}});
}

TEST_CASE("Boolean AND evolves", "[boolean]") {
  check_boolean_task(2, 1, {{{0, 0}, {0}}, {{0, 1}, {0}},
                            {{1, 0}, {0}}, {{1, 1}, {1}}});
}

TEST_CASE("Boolean OR evolves", "[boolean]") {
  check_boolean_task(2, 1, {{{0, 0}, {0}}, {{0, 1}, {1}},
                            {{1, 0}, {1}}, {{1, 1}, {1}}});
}

TEST_CASE("Two-output identity evolves", "[boolean]") {
  check_boolean_task(2, 2, {{{0, 0}, {0, 0}}, {{0, 1}, {0, 1}},
                            {{1, 0}, {1, 0}}, {{1, 1}, {1, 1}}});
}
