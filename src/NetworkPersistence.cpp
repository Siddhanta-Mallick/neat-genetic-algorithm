#include "NetworkPersistence.hpp"
#include "FeedForwardNeuralNetwork.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace {
using json = nlohmann::json;

int read_id(const json &value) {
  if (!value.is_number_integer())
    throw std::runtime_error("network ID must be an integer");
  if (value.is_number_unsigned()) {
    auto id = value.get<std::uint64_t>();
    if (id > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("network ID is out of range");
    return static_cast<int>(id);
  }
  auto id = value.get<std::int64_t>();
  if (id < std::numeric_limits<int>::min() || id > std::numeric_limits<int>::max())
    throw std::runtime_error("network ID is out of range");
  return static_cast<int>(id);
}

double read_number(const json &value) {
  if (!value.is_number())
    throw std::runtime_error("network value must be a number");
  double result = value.get<double>();
  if (!std::isfinite(result))
    throw std::runtime_error("network value must be finite");
  return result;
}

std::vector<int> read_ids(const json &array) {
  if (!array.is_array())
    throw std::runtime_error("network IDs must be an array");
  std::vector<int> ids;
  for (const auto &value : array)
    ids.push_back(read_id(value));
  return ids;
}

FeedForwardNeuralNetwork decode(const json &document) {
  if (document.at("format") != "neat-feed-forward-network" ||
      !document.at("version").is_number_integer() || document.at("version") != 1)
    throw std::runtime_error("unsupported network format or version");

  auto inputs = read_ids(document.at("inputs"));
  auto outputs = read_ids(document.at("outputs"));
  std::unordered_set<int> available;
  for (int id : inputs)
    if (!available.insert(id).second)
      throw std::runtime_error("duplicate network input ID");

  const auto &encoded_neurons = document.at("neurons");
  if (!encoded_neurons.is_array())
    throw std::runtime_error("neurons must be an array");
  std::vector<Neuron> neurons;
  for (const auto &entry : encoded_neurons) {
    int id = read_id(entry.at("id"));
    if (available.contains(id))
      throw std::runtime_error("duplicate network neuron ID");
    double bias = read_number(entry.at("bias"));
    const auto &encoded_activation = entry.at("activation");
    auto type = encoded_activation.at("type").get<std::string>();
    Activation activation;
    if (type == "relu") {
      activation = ReLU{};
    } else if (type == "sigmoid") {
      double p = read_number(encoded_activation.at("p"));
      if (p == 0.0)
        throw std::runtime_error("sigmoid parameter must be nonzero");
      activation = Sigmoid{p};
    } else {
      throw std::runtime_error("unknown network activation");
    }
    const auto &encoded_inputs = entry.at("inputs");
    if (!encoded_inputs.is_array())
      throw std::runtime_error("neuron inputs must be an array");
    std::vector<NeuronInput> neuron_inputs;
    for (const auto &input : encoded_inputs) {
      int input_id = read_id(input.at("id"));
      if (!available.contains(input_id))
        throw std::runtime_error("neuron input is missing or out of order");
      neuron_inputs.push_back({input_id, read_number(input.at("weight"))});
    }
    neurons.push_back({id, bias, std::move(neuron_inputs), activation});
    available.insert(id);
  }
  std::unordered_set<int> seen_outputs;
  for (int id : outputs)
    if (!available.contains(id) || !seen_outputs.insert(id).second)
      throw std::runtime_error("missing or duplicate network output ID");
  return FeedForwardNeuralNetwork(std::move(inputs), std::move(outputs),
                                  std::move(neurons));
}
}

void NetworkPersistence::save(const FeedForwardNeuralNetwork &network,
                              const std::filesystem::path &path) {
  json document = {{"format", "neat-feed-forward-network"}, {"version", 1},
                   {"inputs", network.input_ids}, {"outputs", network.output_ids},
                   {"neurons", json::array()}};
  for (const auto &neuron : network.neurons) {
    json activation;
    if (const auto *sigmoid = std::get_if<Sigmoid>(&neuron.activation))
      activation = {{"type", "sigmoid"}, {"p", sigmoid->p}};
    else
      activation = {{"type", "relu"}};
    json inputs = json::array();
    for (const auto &input : neuron.inputs)
      inputs.push_back({{"id", input.input_id}, {"weight", input.weight}});
    document["neurons"].push_back({{"id", neuron.neuron_id}, {"bias", neuron.bias},
                                   {"activation", activation}, {"inputs", inputs}});
  }
  // Validate before opening the file so invalid networks cannot overwrite it.
  decode(document);
  std::ofstream file(path);
  if (!file)
    throw std::runtime_error("cannot open network file for writing: " + path.string());
  file << document.dump(2) << '\n';
  file.close();
  if (!file)
    throw std::runtime_error("failed to write network file: " + path.string());
}

FeedForwardNeuralNetwork NetworkPersistence::load(const std::filesystem::path &path) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error("cannot open network file: " + path.string());
  try {
    json document = json::parse(file);
    if (file.bad())
      throw std::runtime_error("failed to read network file: " + path.string());
    return decode(document);
  } catch (const json::exception &error) {
    throw std::runtime_error("invalid network file " + path.string() + ": " + error.what());
  }
}
