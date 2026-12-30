#pragma once

#include "Genotype.hpp"
#include "Utils.hpp"

class Crossover {
private:
  static NeuronGene crossover_neuron(const NeuronGene &a, NeuronGene &b, Rng &rng);
  static LinkGene crossover_link(const LinkGene &a, LinkGene &b, Rng &rng);
  static Genome crossover_individual(const Individual &dominant,
                                     const Individual &recessive, Rng &rng, Indexer &indexer);

public:
  static Genome crossover(const Individual &p1, const Individual &p2,
                          Rng &rng, Indexer &indexer);
};
