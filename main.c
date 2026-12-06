#include <raylib.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  size_t size;
  float *item;
} Vector;

Vector vector_init(size_t size, float value) {
  float *i = malloc(size * sizeof(float));
  memset(i, value, size * sizeof(float));
  Vector v = {.size = size, .item = i};
  return v;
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
                      (Color){first_image[shade_i], first_image[shade_i], first_image[shade_i], 255});
      }
    }

    EndDrawing();
  }
  CloseWindow();

  return 0;
}
