#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

#include "model_data.h"

int main() {
  std::cout << "MicroDET TFLite Micro benchmark stub" << std::endl;
  std::cout << "Model bytes: " << g_microdet_model_data_len << std::endl;

  // Replace this stub with full TFLM interpreter setup in your environment:
  // - tflite::GetModel(g_microdet_model_data)
  // - MicroMutableOpResolver with used ops
  // - MicroInterpreter(model, resolver, tensor_arena, ...)
  // - input copy + Invoke + output decode
  constexpr int kRuns = 50;
  std::vector<double> times;
  for (int i = 0; i < kRuns; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    volatile int sink = 0;
    for (int j = 0; j < 10000; ++j) sink += j;
    (void)sink;
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> dt = t1 - t0;
    times.push_back(dt.count());
  }

  double sum = 0.0;
  for (double t : times) sum += t;
  std::cout << "Simulated invoke mean ms: " << (sum / times.size()) << std::endl;
  std::cout << "Top detections: [placeholder]" << std::endl;
  return 0;
}
