#include "mat.h"
#include <stdio.h>
#include <stdlib.h>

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
