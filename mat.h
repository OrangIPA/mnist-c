#ifndef MAT_H
#define MAT_H

#include <stddef.h>
typedef enum {STATUS_OK = 0, STATUS_SIZE_ERR} MatMulErr;

typedef struct {
    size_t vec_count;
    size_t vec_length;
    float *item;
} Mat;

Mat mat_init(size_t vec_len, size_t vec_count, float value);
MatMulErr mat_multiply(Mat *out, Mat left, Mat right);
void mat_print(Mat mat);

#endif
