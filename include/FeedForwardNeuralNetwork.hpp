#pragma once

#include "Activation.hpp"
#include "Genotype.hpp"
#include <vector>

struct NeuronInput {
  int input_id;
  double weight;
};

struct Neuron {
  int neuron_id;
  double bias;
  std::vector<NeuronInput> inputs;
  Activation activation;
};

class FeedForwardNeuralNetwork {
private:
  friend class NetworkPersistence;
  std::vector<int> input_ids;
  std::vector<int> output_ids;
  std::vector<Neuron> neurons;
  static std::vector<std::vector<int>>
  toposort_neurons_into_layers(const std::vector<int> inputs,
                               const std::vector<int> outputs,
                               const std::vector<LinkGene> &links);

public:
  FeedForwardNeuralNetwork(std::vector<int> inputs, std::vector<int> outputs,
                           std::vector<Neuron> neurons);
  std::vector<double> outputs;
  static FeedForwardNeuralNetwork create_nn_from_gene(const Genome &genome);
  std::vector<double> activate(const std::vector<double> inputs);
};
