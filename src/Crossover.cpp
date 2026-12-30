#include <assert.h>
#include <optional>
#include <stdexcept>

#include "Activation.hpp"
#include "Crossover.hpp"
#include "Genotype.hpp"
#include "Utils.hpp"

// TODO : check why neurongene b is not a const parameter below
NeuronGene Crossover::crossover_neuron(const NeuronGene &a, NeuronGene &b, Rng &rng)
{
  assert(a.neuron_id == b.neuron_id);
  int neuron_id = a.neuron_id;
  double bias = rng.choose(a.bias, b.bias);
  Activation activation = rng.choose(a.activation, b.activation);
  return {neuron_id, bias, activation};
}

LinkGene Crossover::crossover_link(const LinkGene &a, LinkGene &b, Rng &rng)
{
  assert(a.link_id == b.link_id);
  LinkId link_id = a.link_id;
  double weight = rng.choose(a.weight, b.weight);
  bool is_enabled = rng.choose(a.is_enabled, b.is_enabled);
  return {link_id, weight, is_enabled};
}

Genome Crossover::crossover(const Individual &p1, const Individual &p2,
                            Rng &rng, Indexer &indexer)
{
  if (p1.genome.get_num_inputs() != p2.genome.get_num_inputs() ||
      p1.genome.get_num_outputs() != p2.genome.get_num_outputs())
    throw std::invalid_argument("crossover requires matching network interfaces");
  if (p1.fitness > p2.fitness)
    return crossover_individual(p1, p2, rng, indexer);
  else
    return crossover_individual(p2, p1, rng, indexer);
}

Genome Crossover::crossover_individual(const Individual &dominant,
                                       const Individual &recessive, Rng &rng,
                                       Indexer &indexer)
{

  Genome offspring(rng, indexer.next(), dominant.genome.get_num_inputs(),
                   dominant.genome.get_num_outputs(), Genome::Empty{});
  // Inherit the neurons - cross over matching neurons otherwise select the
  // dominant one
  for (const auto &dominant_neuron : dominant.genome.get_neurons())
  {

    int neuron_id = dominant_neuron.neuron_id;
    std::optional<NeuronGene> recessive_neuron =
        recessive.genome.find_neuron(neuron_id);

    if (recessive_neuron.has_value())
      offspring.add_neuron(
          crossover_neuron(dominant_neuron, *recessive_neuron, rng));
    else
      offspring.add_neuron(dominant_neuron);
  }

  // Inherit the link genes - cross over matching links, otherwise copy the
  // disjoint link from dominant
  for (const auto &dominant_link : dominant.genome.get_links())
  {
    LinkId link_id = dominant_link.link_id;
    std::optional<LinkGene> recessive_link =
        recessive.genome.find_link(link_id);
    if (recessive_link.has_value())
      offspring.add_link(crossover_link(dominant_link, *recessive_link, rng));
    else
      offspring.add_link(dominant_link);
  }

  return offspring;
}
