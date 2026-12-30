#include "Mutation.hpp"
#include "Activation.hpp"
#include "Genotype.hpp"
#include "Utils.hpp"
#include <cstddef>
#include <optional>

int Mutation::choose_random_input_or_hidden(const Genome &genome, Rng &rng) {
  int output_id_start = 0;
  int output_id_end = genome.get_num_outputs() - 1;

  int random_neuron_id = 0;
  do {
    auto random_neuron = rng.choose_random_element(genome.get_neurons(),
                                                    genome.get_num_neurons());
    random_neuron_id = random_neuron.neuron_id;
  } while (output_id_start <= random_neuron_id &&
           random_neuron_id <= output_id_end);

  return random_neuron_id;
}

int Mutation::choose_random_output_or_hidden(const Genome &genome, Rng &rng) {
  int input_id_start = -1;
  int input_id_end = -genome.get_num_inputs();

  int random_neuron_id = 0;
  do {
    auto random_neuron = rng.choose_random_element(genome.get_neurons(),
                                                    genome.get_num_neurons());
    random_neuron_id = random_neuron.neuron_id;
  } while (input_id_end <= random_neuron_id &&
           random_neuron_id <= input_id_start);

  return random_neuron_id;
}

double Mutation::clamp(const double x, const MutationConfig &config) {
  return std::min(config.max, std::max(x, config.min));
}

LinkGene Mutation::mutate_new_link(const int input_id, const int output_id, Rng &rng, const MutationConfig &config) {
  double weight = clamp(rng.next_normal(), config);
  return LinkGene{{input_id, output_id}, weight, true};
}

bool Mutation::mutate_add_link(Genome &genome, Rng &rng, const MutationConfig &config) {
  int input_id = Mutation::choose_random_input_or_hidden(genome, rng);
  int output_id = Mutation::choose_random_output_or_hidden(genome, rng);

  if (CycleDetector::would_contain_cycle(genome.get_links(), input_id,
                                         output_id))
    return false;
  if (genome.find_link(LinkId(input_id, output_id)).has_value())
    return false;

  LinkGene newLink = Mutation::mutate_new_link(input_id, output_id, rng, config);
  genome.add_link(newLink);
  return true;
}

void Mutation::mutate_remove_link(Genome &genome, Rng &rng) {
  if (genome.get_links().empty())
    return;
  const LinkGene &link_to_remove =
      rng.choose_random_element(genome.get_links(), genome.get_links().size());
  genome.remove_link(link_to_remove.link_id);
}

void Mutation::mutate_add_hidden_neuron(Genome &genome, Rng &rng) {
  if (genome.get_links().empty())
    return;

  const LinkGene &link_to_split =
      rng.choose_random_element(genome.get_links(), genome.get_links().size());
  const LinkGene link_to_split_copy = link_to_split;

  NeuronGene new_neuron =
      NeuronGene{genome.get_next_neuron_id(), rng.next_normal(), ReLU{}};

  genome.add_neuron(new_neuron);
  genome.add_link(LinkGene{
      {link_to_split_copy.link_id.input_id, new_neuron.neuron_id}, 1.0, true});
  genome.add_link(
      LinkGene{{new_neuron.neuron_id, link_to_split_copy.link_id.output_id},
               link_to_split_copy.weight,
               true});
  // TODO - preserve the original link by only disabling, more in line with the
  // neat algorithm
  genome.remove_link(link_to_split_copy.link_id);
}

void Mutation::mutate_remove_hidden_neuron(Genome &genome, Rng &rng) {
  if (genome.get_neurons().size() ==
      static_cast<size_t>(genome.get_num_inputs()) +
          static_cast<size_t>(genome.get_num_outputs()))
    return;
  NeuronGene random_neuron_to_remove;
  do {
    random_neuron_to_remove = rng.choose_random_element(
        genome.get_neurons(), genome.get_neurons().size());
  } while (!genome.isHiddenNeuron(random_neuron_to_remove.neuron_id));

  genome.remove_hidden_neuron(random_neuron_to_remove.neuron_id);
}

double Mutation::mutate_add_delta(double original_value, Rng &rng, const MutationConfig &config) {
  double delta = Mutation::clamp(
      rng.next_normal(config.mutation_power), config);
  return Mutation::clamp(original_value + delta, config);
}

double Mutation::mutate_replace_val(Rng &rng, const MutationConfig &config) {
  return Mutation::clamp(rng.next_normal(), config);
}

void Mutation::mutate(Genome &genome, Rng &rng, const MutationConfig &config) {
  // using const neurongene reference to prevent headaches and of course
  // protecting the vector memory
  for (const NeuronGene &neuron : genome.get_neurons()) {
    if (rng.next() < config.mutation_rate) {
      double new_bias = Mutation::mutate_add_delta(neuron.bias, rng, config);
      genome.set_neuron_bias(neuron.neuron_id, new_bias);
    }

    if (rng.next() < config.replacement_rate) {
      double new_bias = Mutation::mutate_replace_val(rng, config);
      genome.set_neuron_bias(neuron.neuron_id, new_bias);
    }
  }

  for (const LinkGene &link : genome.get_links()) {
    if (rng.next() < config.mutation_rate) {
      double new_weight = Mutation::mutate_add_delta(link.weight, rng, config);
      genome.set_link_weight(link.link_id, new_weight);
    }

    if (rng.next() < config.replacement_rate) {
      double new_weight = Mutation::mutate_replace_val(rng, config);
      genome.set_link_weight(link.link_id, new_weight);
    }
  }

  // No need to panic, the following code does not invalidate the genome
  // reference because only vector references get invalidates
  if (rng.next() < config.add_neuron_rate)
    Mutation::mutate_add_hidden_neuron(genome, rng);

  if (rng.next() < config.add_link_rate)
    Mutation::mutate_add_link(genome, rng, config);

  if (rng.next() < config.remove_neuron_rate)
    Mutation::mutate_remove_hidden_neuron(genome, rng);

  if (rng.next() < config.remove_link_rate)
    Mutation::mutate_remove_link(genome, rng);
}
