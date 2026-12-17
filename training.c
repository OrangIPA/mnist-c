#include "mat.h"
#include "neuron.h"
#include "saves.h"
#include <stdbool.h>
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

  uint32_t label_header[2];
  fread(label_header, 4, 2, labels_fd);
  uint32_t label_magic = bswap32(label_header[0]);
  uint32_t label_count = bswap32(label_header[1]);

  Mat *images = calloc(sizeof(Mat), IMAGES_TO_PULL);
  uint8_t *image_buf = calloc(input_length, 1);
  for (int i = 0; i < IMAGES_TO_PULL; i++) {
    images[i] = mat_init(input_length, 1, 0.0);
    fread(image_buf, input_length, 1, images_fd);
    for (int j = 0; j < input_length; j++) {
      images[i].item[j] = (float)image_buf[j] / 255.0;
    }
  }

  uint8_t *labels_buf = calloc(1, IMAGES_TO_PULL);
  fread(labels_buf, 1, IMAGES_TO_PULL, labels_fd);

  Mat *labels = calloc(sizeof(Mat), IMAGES_TO_PULL);
  for (int i = 0; i < IMAGES_TO_PULL; i++) {
    labels[i] = mat_init(10, 1, 0.0);
    labels[i].item[labels_buf[i]] = 1.0;
  }

  Params params;
  params.first_weights = mat_init(16, input_length, 0.0);
  params.first_biases = mat_init(16, 1, 0.0);
  params.second_weights = mat_init(16, 16, 0.0);
  params.second_biases = mat_init(16, 1, 0.0);
  params.output_weights = mat_init(10, 16, 0.0);

  srand(10);
  MAT_RAND(params.first_weights, 16 * input_length);
  MAT_RAND(params.first_biases, 16);
  MAT_RAND(params.second_weights, 16 * 16);
  MAT_RAND(params.second_biases, 16);
  MAT_RAND(params.output_weights, 10 * 16);

  for (int i = 0; true; i++) {
    backprop_step(&params, images, labels, 60000);
    float l = loss(params, images, labels, 60000);
    printf("loss: %f\n", l);
  }

  return 0;
}
