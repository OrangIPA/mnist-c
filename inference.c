#include <inttypes.h>
#include <raylib.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "mat.h"
#include "neuron.h"

static inline uint32_t bswap32(uint32_t u) {
  return ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) |
         ((u & 0x00FF0000u) >> 8) | ((u & 0xFF000000u) >> 24);
}

int main() {
  FILE *train_fd = fopen("samples/train-images-idx3-ubyte", "rb");
  FILE *labels_fd = fopen("samples/train-labels-idx1-ubyte", "rb");

  int32_t header[4];
  fread(&header, 4, 4, train_fd);
  for (int i = 0; i < 4; i++)
    header[i] = bswap32(header[i]);

  int row_count = header[2];
  int col_count = header[3];
  int CELL_SIZE = 20;
  int input_size = row_count * col_count;

  printf("magic: %d\n", header[0]);
  printf("images: %d\n", header[1]);
  printf("rows: %d\n", row_count);
  printf("cols: %d\n", col_count);
  printf("total px: %d\n", input_size);

  uint8_t *images = malloc(input_size * 100);
  fread(images, 1, input_size * 100, train_fd);

  Mat *input_layer = malloc(sizeof(Mat) * 100);
  for (int i = 0; i < input_size * 100; i++) {
    input_layer[i] = mat_init(input_size, 1, 0.0);
    for (int j = 0; j < input_size; j++) {
      input_layer[i].item[j] = images[j];
    }
  }

  Params params;

  srand(1);
  params.first_weights = mat_init(16, input_size, 0.0);
  params.first_biases = mat_init(16, 1, 0.0);
  MAT_RAND(params.first_weights, input_size);
  MAT_RAND(params.first_biases, 16);

  params.second_weights = mat_init(16, 16, 0.0);
  params.second_biases = mat_init(16, 1, 0.0);
  MAT_RAND(params.second_weights, 16 * 16);
  MAT_RAND(params.second_biases, 16);

  params.output_weights = mat_init(10, 16, 0.0);
  MAT_RAND(params.output_weights, 10 * 16);

  Activations inference_res;
  forward_pass(&inference_res, input_layer[0],
               (Params){params.first_weights, params.first_biases,
                        params.second_weights, params.second_biases,
                        params.output_weights});

  mat_print(inference_res.output_layer);

  uint32_t label_header[2];
  fread(label_header, 4, 2, labels_fd);
  uint32_t label_magic = bswap32(label_header[0]);
  uint32_t label_count = bswap32(label_header[1]);

  uint8_t labels[100];
  fread(labels, 1, 100, labels_fd);

  Mat *labels_vector = malloc(100 * sizeof(Mat));
  for (int i = 0; i < 100; i++) {
    labels_vector[i] = mat_init(10, 1, 0.0);
    labels_vector[i].item[labels[i]] = 1.0;
  }

  float l = loss(params, input_layer, labels_vector, 1);
  printf("%f\n", l);

  return 0;
  uint8_t *first_image = images;
  InitWindow(col_count * CELL_SIZE, row_count * CELL_SIZE, "mnist");
  while (!WindowShouldClose()) {
    BeginDrawing();
    ClearBackground(RAYWHITE);

    for (int i = 0; i < row_count; i++) {
      int up_offset = i * CELL_SIZE;
      for (int j = 0; j < col_count; j++) {
        int left_offset = j * CELL_SIZE;
        uint shade_i = (i * col_count) + j;
        DrawRectangle(left_offset, up_offset, CELL_SIZE, CELL_SIZE,
                      (Color){first_image[shade_i], first_image[shade_i],
                              first_image[shade_i], 255});
      }
    }

    EndDrawing();
  }
  CloseWindow();

  return 0;
}
