#include "Population.hpp"
#include "Config.hpp"
#include "Crossover.hpp"
#include "Genotype.hpp"
#include "Mutation.hpp"
#include "Utils.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
const MutationConfig mutation_config{};
}

Population::Population(NeatConfig config, std::optional<long> seed)
    : rng_(seed), best_individual_(
          Individual(Genome(rng_, -1, config.num_inputs, config.num_outputs))),
      config_(config)
{

  individuals_ = std::vector<Individual>();
  for (int i = 0; i < config.population_size; ++i)
    individuals_.push_back({Genome(rng_, genome_indexer_.next(),
                                   config.num_inputs, config.num_outputs),
                            kFitnessNotComputed});
}

void Population::update_best()
{
  const auto best = std::max_element(
      individuals_.begin(), individuals_.end(),
      [](const Individual &a, const Individual &b)
      { return a.fitness < b.fitness; });
  if (!has_best_individual_ || best->fitness > best_individual_.fitness) {
    best_individual_ = *best;
    has_best_individual_ = true;
  }
}

std::vector<Individual> Population::reproduce()
{
  std::sort(individuals_.begin(), individuals_.end(),
            [](Individual a, Individual b)
            { return a.fitness > b.fitness; });
  auto prev_generation = individuals_;
  // TODO - do we need to preserve the top genomes for next generation ?
  int reproduction_cutoff =
      std::ceil(config_.survival_threshold * prev_generation.size());
  std::vector<Individual> new_generation;
  int spawn_size = config_.population_size;

  while (spawn_size-- > 0)
  {
    const Individual &p1 =
        rng_.choose_random_element(prev_generation, reproduction_cutoff);
    const Individual &p2 =
        rng_.choose_random_element(prev_generation, reproduction_cutoff);

    Genome offspring = Crossover::crossover(p1, p2, rng_, genome_indexer_);

    if (rng_.next_normal() < mutation_config.mutation_probability)
      Mutation::mutate(offspring, rng_, mutation_config);

    new_generation.push_back(Individual{offspring, kFitnessNotComputed});
  }

  return new_generation;
}
