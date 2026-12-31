#pragma once

#include <filesystem>

class FeedForwardNeuralNetwork;

class NetworkPersistence {
public:
  static void save(const FeedForwardNeuralNetwork &network,
                   const std::filesystem::path &path);
  static FeedForwardNeuralNetwork load(const std::filesystem::path &path);
};
