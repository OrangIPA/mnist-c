#include "mat.h"
#include "neuron.h"
#include "saves.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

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

#define IMAGES_TO_PULL 60000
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

  for (int step_iter = 0; true; step_iter++) {
    Mat step_acc = mat_init(params.output_weights.vec_length,
                            params.output_weights.vec_count, 0.0);
    float l = loss(params, images, labels, IMAGES_TO_PULL);
    printf("step %d loss: %f\n", step_iter, l);
    for (int image_number = 0; image_number < IMAGES_TO_PULL; image_number++) {
      Activations activations;
      forward_pass(&activations, images[image_number], params);

      Mat output_weight_step = mat_init(params.output_weights.vec_length,
                                        params.output_weights.vec_count, 0.0);
      for (int k = 0; k < output_weight_step.vec_count; k++) {
        for (int j = 0; j < output_weight_step.vec_length; j++) {
          int idx = k * output_weight_step.vec_length + j;

          output_weight_step.item[idx] =
              2 *
              (activations.output_layer.item[j] -
               labels[image_number].item[j]) *
              activations.output_layer.item[j] *
              (1 - activations.output_layer.item[j]) *
              activations.second_layer.item[k];
        }
      }

      for (int ii = 0; ii < step_acc.vec_count * step_acc.vec_length; ii++) {
        step_acc.item[ii] += output_weight_step.item[ii];
      }

      free(output_weight_step.item);
      free(activations.first_layer.item);
      free(activations.second_layer.item);
      free(activations.second_layer_pre.item);
      free(activations.output_layer.item);
    }

    for (int ii = 0; ii < step_acc.vec_count * step_acc.vec_length; ii++) {
      step_acc.item[ii] /= IMAGES_TO_PULL;
      params.output_weights.item[ii] -= (step_acc.item[ii] * 0.001);
    }

    free(step_acc.item);

    save(params, "params.w");
  }

  return 0;
}
