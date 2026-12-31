#pragma once

#include "Config.hpp"
#include "Genotype.hpp"
#include "Utils.hpp"
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
class Population {
private:
  Rng rng_;
  std::vector<Individual> individuals_;
  Indexer genome_indexer_;
  Individual best_individual_;
  bool has_best_individual_ = false;
  NeatConfig config_;

  void update_best();
  std::vector<Individual> reproduce();

public:
  Population(NeatConfig config, std::optional<long> seed = std::nullopt);

  template <typename FitnessFn> Individual run(FitnessFn compute_fitness) {
    return run(std::move(compute_fitness), 1, [](int, const Individual &) {});
  }

  template <typename FitnessFn, typename ProgressFn>
  Individual run(FitnessFn compute_fitness, int interval, ProgressFn report_progress) {
    if (interval <= 0)
      throw std::invalid_argument("progress interval must be positive");
    if (config_.numGenerations <= 0 || individuals_.empty())
      throw std::invalid_argument("run requires generations and individuals");
    for (int i = 0; i < config_.numGenerations; ++i) {
      compute_fitness(individuals_.begin(), individuals_.end());
      update_best();
      int generation = i + 1;
      if (generation % interval == 0 || generation == config_.numGenerations)
        report_progress(generation, std::as_const(best_individual_));
      individuals_ = reproduce();
      std::cout << "Generation " << i << "Completed \n";
    }
    return best_individual_;
  }
};
