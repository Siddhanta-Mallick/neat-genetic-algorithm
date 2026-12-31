#include "../external/catch.hpp"

#define private public
#include "Population.hpp"
#undef private


TEST_CASE("Population Initialization", "[Population]") {
  NeatConfig config;
  config.population_size = 15;

  Population pop(config, 1);

  SECTION("Correct number of individuals are created") {
    REQUIRE(pop.individuals_.size() == 15);
  }

  SECTION("Initial fitness is set to kFitnessNotComputed") {
    for (const auto &ind : pop.individuals_) {
      REQUIRE(ind.fitness == kFitnessNotComputed);
    }
  }

  SECTION("Best individual is initialized with dummy genome") {
    REQUIRE(pop.best_individual_.genome.get_genome_id() == -1);
  }
}

TEST_CASE("Population update_best()", "[Population]") {
  NeatConfig config;
  config.population_size = 3;
  Population pop(config, 1);

  // Manually assign fitnesses to test the max element logic
  pop.individuals_[0].fitness = 10.0;
  pop.individuals_[1].fitness = 50.0; // Expected Best
  pop.individuals_[2].fitness = 5.0;

  pop.update_best();

  SECTION("Best individual is updated correctly") {
    // NOTE: If you haven't fixed the std::max_element bug mentioned above,
    // this test will fail because your code will return 5.0 instead of 50.0.
    REQUIRE(pop.best_individual_.fitness == 50.0);
  }

  SECTION("A later improvement replaces the previous best") {
    pop.individuals_[0].fitness = 60.0;
    pop.update_best();
    REQUIRE(pop.best_individual_.fitness == 60.0);
  }

  SECTION("A worse generation does not replace the best") {
    pop.individuals_[1].fitness = -2.0;
    pop.individuals_[0].fitness = -3.0;
    pop.individuals_[2].fitness = -4.0;
    pop.has_best_individual_ = false;
    pop.update_best();
    for (auto &individual : pop.individuals_)
      individual.fitness = -5.0;
    pop.update_best();
    REQUIRE(pop.best_individual_.fitness == -2.0);
  }
}

TEST_CASE("Population reproduce()", "[Population]") {
  NeatConfig config;
  config.population_size = 10;
  config.survival_threshold = 0.5;
  Population pop(config, 1);

  // Give them some arbitrary fitness scores so sorting logic executes properly
  for (int i = 0; i < config.population_size; ++i) {
    pop.individuals_[i].fitness = static_cast<double>(i);
  }

  std::vector<Individual> next_generation = pop.reproduce();

  SECTION("New generation size matches population size") {
    // NOTE: If you haven't fixed the while(spawn_size-- >= 0) bug,
    // this test will fail because next_generation.size() will be 11.
    REQUIRE(next_generation.size() == config.population_size);
  }

  SECTION("Offspring fitness is reset to kFitnessNotComputed") {
    for (const auto &ind : next_generation) {
      REQUIRE(ind.fitness == kFitnessNotComputed);
    }
  }
}

TEST_CASE("Population run returns the best across generations", "[Population]") {
  NeatConfig config;
  config.population_size = 3;
  config.numGenerations = 2;
  Population pop(config, 1);
  int generation = 0;

  Individual best = pop.run([&](auto begin, auto end) {
    for (auto it = begin; it != end; ++it)
      it->fitness = generation == 0 ? -2.0 : -5.0;
    ++generation;
  });

  CHECK(generation == 2);
  CHECK(best.fitness == -2.0);
}

TEST_CASE("Population reports the all-time best at intervals and the end", "[Population]") {
  NeatConfig config;
  config.population_size = 3;
  config.numGenerations = 5;
  Population pop(config, 1);
  int evaluated = 0;
  std::vector<int> generations;
  std::vector<double> best_fitness;
  auto best = pop.run([&](auto begin, auto end) {
    ++evaluated;
    for (auto it = begin; it != end; ++it)
      it->fitness = evaluated == 1 ? 10.0 : static_cast<double>(evaluated);
  }, 2, [&](int generation, const Individual &individual) {
    CHECK(generation == evaluated);
    generations.push_back(generation);
    best_fitness.push_back(individual.fitness);
  });

  CHECK(generations == std::vector<int>{2, 4, 5});
  CHECK(best_fitness == std::vector<double>{10.0, 10.0, 10.0});
  CHECK(best.fitness == 10.0);
}

TEST_CASE("Population reports the final generation exactly once", "[Population]") {
  NeatConfig config;
  config.population_size = 3;
  config.numGenerations = 4;
  for (int interval : {2, 10}) {
    Population pop(config, 1);
    std::vector<int> generations;
    pop.run([](auto begin, auto end) {
      for (auto it = begin; it != end; ++it)
        it->fitness = 1.0;
    }, interval, [&](int generation, const Individual &) {
      generations.push_back(generation);
    });
    if (interval == 2)
      CHECK(generations == std::vector<int>{2, 4});
    else
      CHECK(generations == std::vector<int>{4});
  }
}

TEST_CASE("Population rejects invalid progress intervals before evaluating", "[Population]") {
  NeatConfig config;
  config.population_size = 3;
  config.numGenerations = 1;
  Population pop(config, 1);
  int evaluations = 0;
  auto evaluate = [&](auto, auto) { ++evaluations; };
  auto report = [](int, const Individual &) {};
  CHECK_THROWS_AS(pop.run(evaluate, 0, report), std::invalid_argument);
  CHECK_THROWS_AS(pop.run(evaluate, -1, report), std::invalid_argument);
  CHECK(evaluations == 0);
}

TEST_CASE("Population run rejects configurations with nothing to evaluate", "[Population]") {
  NeatConfig config;
  config.numGenerations = 0;
  Population no_generations(config, 1);
  auto evaluate = [](auto, auto) {};
  CHECK_THROWS_AS(no_generations.run(evaluate), std::invalid_argument);

  config.numGenerations = 1;
  config.population_size = 0;
  Population no_individuals(config, 1);
  CHECK_THROWS_AS(no_individuals.run(evaluate), std::invalid_argument);
}

TEST_CASE("Populations own independent random streams", "[Population]") {
  NeatConfig config;
  config.population_size = 8;
  config.numGenerations = 3;
  Population first(config, 42);
  Population second(config, 42);
  Population other(config, 7);
  auto evaluate = [](auto begin, auto end) {
    for (auto it = begin; it != end; ++it)
      it->fitness = it->genome.get_links().front().weight;
  };

  Individual best_first = first.run(evaluate);
  other.run(evaluate);
  Individual best_second = second.run(evaluate);

  CHECK(best_first.fitness == best_second.fitness);
  REQUIRE(first.individuals_.size() == second.individuals_.size());
  for (size_t i = 0; i < first.individuals_.size(); ++i) {
    const auto &a = first.individuals_[i].genome;
    const auto &b = second.individuals_[i].genome;
    REQUIRE(a.get_neurons().size() == b.get_neurons().size());
    REQUIRE(a.get_links().size() == b.get_links().size());
    for (size_t j = 0; j < a.get_neurons().size(); ++j) {
      CHECK(a.get_neurons()[j].neuron_id == b.get_neurons()[j].neuron_id);
      CHECK(a.get_neurons()[j].bias == b.get_neurons()[j].bias);
    }
    for (size_t j = 0; j < a.get_links().size(); ++j) {
      CHECK(a.get_links()[j].link_id == b.get_links()[j].link_id);
      CHECK(a.get_links()[j].weight == b.get_links()[j].weight);
      CHECK(a.get_links()[j].is_enabled == b.get_links()[j].is_enabled);
    }
  }
}
