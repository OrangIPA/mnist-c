#include <raylib.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { STATUS_OK = 0, STATUS_SIZE_ERR } MatMulErr;

typedef struct {
  size_t vec_count;
  size_t vec_length;
  float *item;
} Mat;

Mat mat_init(size_t vec_len, size_t vec_count, float value) {
  size_t len = vec_count * vec_len;
  float *items = malloc(len * sizeof(float));
  for (int i = 0; i < len; i++) {
    items[i] = value;
  }
  return (Mat){.vec_count = vec_count, .vec_length = vec_len, .item = items};
}

MatMulErr mat_multiply(Mat *out, Mat left, Mat right) {
  if (left.vec_count != right.vec_length) {
    out->vec_length = 0;
    out->vec_count = 0;
    out->item = NULL;
    return STATUS_SIZE_ERR;
  }

  out->vec_count = right.vec_count;
  out->vec_length = left.vec_length;
  size_t out_item_len = out->vec_count * out->vec_length;
  out->item = malloc(out_item_len * sizeof(float));

  for (int i = 0; i < out_item_len; i++) {
    int mat_row = i % out->vec_length;
    int mat_col = i / out->vec_length;

    float accumulator = 0;
    for (int j = 0; j < left.vec_count; j++) {
      accumulator += left.item[left.vec_length * j + mat_row] *
                     right.item[mat_col * right.vec_length + j];
    }
    out->item[i] = accumulator;
  }

  return STATUS_OK;
}

void mat_print(Mat mat) {
  for (int i = 0; i < mat.vec_length; i++) {
    printf("[ ");
    for (int j = 0; j < mat.vec_count; j++) {
      int idx = j * mat.vec_length + i;
      printf("%f ", mat.item[idx]);
    }
    printf("]\n");
  }
}

static inline uint32_t bswap32(uint32_t u) {
  return ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) |
         ((u & 0x00FF0000u) >> 8) | ((u & 0xFF000000u) >> 24);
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

  printf("magic: %d\n", header[0]);
  printf("images: %d\n", header[1]);
  printf("rows: %d\n", row_count);
  printf("cols: %d\n", col_count);
  printf("total px: %d\n", row_count * col_count);

  uint8_t *first_image = malloc(row_count * col_count);
  fread(first_image, 1, row_count * col_count, train);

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
