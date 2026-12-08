#include <raylib.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "mat.h"

static inline uint32_t bswap32(uint32_t u) {
  return ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) |
         ((u & 0x00FF0000u) >> 8) | ((u & 0xFF000000u) >> 24);
}

int forward_pass(Mat *out, Mat input, Mat first_weights, Mat first_biases,
                 Mat second_weights, Mat second_biases, Mat output_weights) {
  Mat first_layer_weights;
  if (mat_multiply(&first_layer_weights, first_weights, input) != STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }

  Mat first_layer_biases;
  if (mat_add(&first_layer_biases, first_layer_weights, first_biases) !=
      STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }
  mat_relu(&first_layer_biases);

  Mat second_layer_weights;
  if (mat_multiply(&second_layer_weights, second_weights, first_layer_biases) !=
      STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }

  Mat second_layer_biases;
  if (mat_add(&second_layer_biases, second_layer_weights, second_biases) !=
      STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }
  mat_relu(&second_layer_biases);

  Mat last_layer_weights;
  if (mat_multiply(&last_layer_weights, output_weights, second_layer_biases) !=
      STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }

  free(first_layer_weights.item);
  free(first_layer_biases.item);
  free(second_layer_weights.item);
  free(second_layer_biases.item);

  *out = last_layer_weights;
  return 0;
}

int main() {
  FILE *train = fopen("samples/train-images-idx3-ubyte", "r");

  int32_t header[4];
  fread(&header, 4, 4, train);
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

  uint8_t *first_image = malloc(input_size);
  fread(first_image, 1, input_size, train);

  Mat input_layer = mat_init(input_size, 1, 0.0);
  for (int i = 0; i < input_size; i++) {
    input_layer.item[i] = first_image[i];
  }

  srand(1);
  Mat first_weights = mat_init(16, input_size, 0.0);
  Mat first_biases = mat_init(16, 1, 0.0);
  MAT_RAND(first_weights, input_size);
  MAT_RAND(first_biases, 16);

  Mat second_weights = mat_init(16, 16, 0.0);
  Mat second_biases = mat_init(16, 1, 0.0);
  MAT_RAND(second_weights, 16 * 16);
  MAT_RAND(second_biases, 16);

  Mat output_weights = mat_init(10, 16, 0.0);
  MAT_RAND(output_weights, 10 * 16);

  Mat output_layer;
  forward_pass(&output_layer, input_layer, first_weights, first_biases,
               second_weights, second_biases, output_weights);
  mat_print(output_layer);

  return 0;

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
