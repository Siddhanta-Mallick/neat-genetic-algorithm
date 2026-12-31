#include "../external/catch.hpp"
#include "FeedForwardNeuralNetwork.hpp"
#include "NetworkPersistence.hpp"
#include "Population.hpp"

#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
struct TemporaryFile {
  std::filesystem::path path = std::filesystem::temp_directory_path() /
      ("neat-network-" + std::to_string(std::random_device{}()) + ".json");
  ~TemporaryFile() { std::error_code ec; std::filesystem::remove(path, ec); }
  void write(const std::string &contents) const {
    std::ofstream file(path);
    file << contents;
    REQUIRE(file.good());
  }
};
}

TEST_CASE("Network persistence preserves inference", "[persistence]") {
  TemporaryFile file;
  FeedForwardNeuralNetwork original(
      {-1, -2}, {0, 1},
      {{2, 0.2, {{-1, 2.0}, {-2, -0.5}}, ReLU{}},
       {0, -0.3, {{2, 1.5}, {-2, 0.25}}, Sigmoid{2.0}},
       {1, 0.7, {{-1, -1.0}}, Sigmoid{0.5}}});

  NetworkPersistence::save(original, file.path);
  auto restored = NetworkPersistence::load(file.path);
  for (const auto &input : std::vector<std::vector<double>>{{0, 0}, {1, 2}, {-3, 4}}) {
    const auto expected = original.activate(input);
    const auto actual = restored.activate(input);
    REQUIRE(actual.size() == expected.size());
    for (size_t i = 0; i < actual.size(); ++i)
      CHECK(actual[i] == expected[i]);
  }
}

TEST_CASE("Network persistence rejects invalid files", "[persistence]") {
  TemporaryFile file;
  CHECK_THROWS_AS(NetworkPersistence::load(file.path), std::runtime_error);
  for (const auto &contents : {
           "not json",
           R"({"format":"neat-feed-forward-network","version":2})",
           R"({"format":"other","version":1})",
           R"({"format":"neat-feed-forward-network","version":1,"inputs":[-1,-1],"outputs":[],"neurons":[]})",
           R"({"format":"neat-feed-forward-network","version":1,"inputs":[-1],"outputs":[0],"neurons":[{"id":0,"bias":0,"activation":{"type":"relu"},"inputs":[{"id":2,"weight":1}]}]})",
           R"({"format":"neat-feed-forward-network","version":1,"inputs":[-1],"outputs":[0],"neurons":[{"id":0,"bias":0,"activation":{"type":"unknown"},"inputs":[]}]})",
           R"({"format":"neat-feed-forward-network","version":1,"inputs":[-1],"outputs":[0],"neurons":[{"id":0,"bias":0,"activation":{"type":"sigmoid","p":0},"inputs":[]}]})",
           R"({"format":"neat-feed-forward-network","version":1,"inputs":[-1],"outputs":[999],"neurons":[]})"}) {
    file.write(contents);
    INFO(contents);
    CHECK_THROWS_AS(NetworkPersistence::load(file.path), std::runtime_error);
  }
}

TEST_CASE("Network persistence rejects invalid values before writing", "[persistence]") {
  TemporaryFile file;
  file.write("existing");
  FeedForwardNeuralNetwork invalid({-1}, {0},
      {{0, std::numeric_limits<double>::infinity(), {{-1, 1.0}}, ReLU{}}});
  CHECK_THROWS_AS(NetworkPersistence::save(invalid, file.path), std::runtime_error);
  std::ifstream saved(file.path);
  std::string contents;
  saved >> contents;
  CHECK(contents == "existing");
}

TEST_CASE("A saved population winner outlives the population", "[persistence]") {
  TemporaryFile file;
  std::vector<double> expected;
  {
    NeatConfig config;
    config.population_size = 4;
    config.numGenerations = 1;
    config.num_inputs = 2;
    Population population(config, 42);
    auto best = population.run([](auto begin, auto end) {
      for (auto it = begin; it != end; ++it)
        it->fitness = it->genome.get_links().front().weight;
    });
    auto network = FeedForwardNeuralNetwork::create_nn_from_gene(best.genome);
    expected = network.activate({0.25, -0.5});
    NetworkPersistence::save(network, file.path);
  }
  auto restored = NetworkPersistence::load(file.path);
  CHECK(restored.activate({0.25, -0.5}) == expected);
}
