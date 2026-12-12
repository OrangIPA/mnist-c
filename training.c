#include "mat.h"
#include "neuron.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline uint32_t bswap32(uint32_t u) {
  return ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) |
         ((u & 0x00FF0000u) >> 8) | ((u & 0xFF000000u) >> 24);
}

int main() {
  FILE *images_fd = fopen("samples/train-images-idx3-ubyte", "rb");
  FILE *labels_fd = fopen("samples/train-labels-idx1-ubyte", "rb");

  uint32_t image_headers[4];
  fread(image_headers, 4, 4, images_fd);
  for (int i = 0; i < 4; i++) {
    image_headers[i] = bswap32(image_headers[i]);
  }
  int input_length = image_headers[2] * image_headers[3];

  Params params;
  params.first_weights = mat_init(16, input_length, 0.0);
  params.first_biases = mat_init(16, 1, 0.0);
  params.second_weights = mat_init(16, 16, 0.0);
  params.second_biases = mat_init(16, 1, 0.0);
  params.output_weights = mat_init(10, 16, 0.0);

  srand(1);
  MAT_RAND(params.first_weights, 16 * input_length);
  MAT_RAND(params.first_biases, 16);
  MAT_RAND(params.second_weights, 16 * 16);
  MAT_RAND(params.second_biases, 16);
  MAT_RAND(params.output_weights, 10 * 16);

  return 0;
}
