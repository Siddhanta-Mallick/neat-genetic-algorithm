#pragma once

#include "Config.hpp"
#include "Genotype.hpp"
#include "Utils.hpp"

struct LinkGene;

class Mutation {
private:
  static int choose_random_input_or_hidden(const Genome &genome, Rng &rng);
  static int choose_random_output_or_hidden(const Genome &genome, Rng &rng);

  // 4 Structural Mutations
  static bool mutate_add_link(Genome &genome, Rng &rng, const MutationConfig &config);
  static void mutate_remove_link(Genome &genome, Rng &rng);
  static void mutate_add_hidden_neuron(Genome &genome, Rng &rng);
  static void mutate_remove_hidden_neuron(Genome &genome, Rng &rng);

  // Non Structural Mutations
  static double mutate_add_delta(double original_value, Rng &rng, const MutationConfig &config);
  static double mutate_replace_val(Rng &rng, const MutationConfig &config);

  // Helpers
  static LinkGene mutate_new_link(const int input_id, const int output_id, Rng &rng, const MutationConfig &config);
  static double clamp(const double x, const MutationConfig &config);

public:
  static void mutate(Genome &genome, Rng &rng, const MutationConfig &config);
};
