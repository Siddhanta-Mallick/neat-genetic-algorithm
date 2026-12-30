#pragma once

#include "Config.hpp"
#include "Genotype.hpp"
#include "Utils.hpp"
#include <iostream>
#include <optional>
#include <stdexcept>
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
    if (config_.numGenerations <= 0 || individuals_.empty())
      throw std::invalid_argument("run requires generations and individuals");
    for (int i = 0; i < config_.numGenerations; ++i) {
      compute_fitness(individuals_.begin(), individuals_.end());
      update_best();
      individuals_ = reproduce();
      std::cout << "Generation " << i << "Completed \n";
    }
    return best_individual_;
  }
};
