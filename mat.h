#ifndef MAT_H
#define MAT_H

#include <stddef.h>

#define MAT_RAND(mat, len)                                                     \
  for (int i = 0; i < len; i++)                                                \
    mat.item[i] = ((float)rand() / RAND_MAX) - 0.5;


typedef enum { STATUS_OK = 0, STATUS_SIZE_ERR } MatErr;

typedef struct {
  size_t vec_count;
  size_t vec_length;
  float *item;
} Mat;

#define MAT_ZERO (Mat) {.vec_count = 0, .vec_length = 0, .item = NULL};

Mat mat_init(size_t vec_len, size_t vec_count, float value);
void mat_deinit(Mat mat);
Mat mat_dup(Mat m);
MatErr mat_multiply(Mat *out, Mat left, Mat right);
MatErr mat_add(Mat *out, Mat left, Mat right);
void mat_relu(Mat *mat);
void mat_print(Mat mat);
int mat_softmax(Mat *mat);
float mat_max(Mat mat);

#endif
