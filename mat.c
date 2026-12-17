#include "mat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

Mat mat_init(size_t vec_len, size_t vec_count, float value) {
  size_t len = vec_count * vec_len;
  float *items = malloc(len * sizeof(float));
  for (int i = 0; i < len; i++) {
    items[i] = value;
  }
  return (Mat){.vec_count = vec_count, .vec_length = vec_len, .item = items};
}

void mat_deinit(Mat mat) {
    free(mat.item);
    mat.item = NULL;
    mat.vec_count = 0;
    mat.vec_length = 0;
}

Mat mat_dup(Mat m) {
    Mat dup = mat_init(m.vec_length, m.vec_count, 0.0);
    dup.item = calloc(m.vec_length * m.vec_count, sizeof(float));
    memcpy(dup.item, m.item, m.vec_length * m.vec_count);
    return dup;
}

MatErr mat_multiply(Mat *out, Mat left, Mat right) {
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

MatErr mat_add(Mat *out, Mat left, Mat right) {
  if (left.vec_count != right.vec_count ||
      left.vec_length != right.vec_length) {
    *out = MAT_ZERO;
    return STATUS_SIZE_ERR;
  }

  *out = mat_init(left.vec_length, left.vec_count, 0.0);

  for (int i = 0; i < out->vec_count * out->vec_length; i++) {
    out->item[i] = left.item[i] + right.item[i];
  }

  return STATUS_OK;
}

void mat_relu(Mat *mat) {
  for (int i = 0; i < mat->vec_count * mat->vec_length; i++) {
    mat->item[i] = 0 ? mat->item[i] < 0 : mat->item[i];
  }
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

int mat_softmax(Mat *mat) {
  if (mat->vec_count != 1)
    return -1;

  float sum = 0;
  for (int i = 0; i < mat->vec_length; i++) {
    sum += exp((double) mat->item[i] - mat_max(*mat));
  }

  for (int i = 0; i < mat->vec_length; i++) {
    mat->item[i] = exp(mat->item[i] - mat_max(*mat)) / sum;
  }
  return -1;
}

float mat_max(Mat mat) {
    float max = mat.item[0];
    for (int i = 1; i < mat.vec_count * mat.vec_length; i++) {
        max = max > mat.item[i] ? mat.item[i] : max;
    }
    return max;
}
