#include "neuron.h"
#include "mat.h"
#include <stdlib.h>
#include <assert.h>

int forward_pass(Mat *out, Mat input, Params params) { // TODO: also return activations
  Mat first_layer_weights;
  if (mat_multiply(&first_layer_weights, params.first_weights, input) !=
      STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }

  Mat first_layer_biases;
  if (mat_add(&first_layer_biases, first_layer_weights, params.first_biases) !=
      STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }
  mat_relu(&first_layer_biases);

  Mat second_layer_weights;
  if (mat_multiply(&second_layer_weights, params.second_weights,
                   first_layer_biases) != STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }

  Mat second_layer_biases;
  if (mat_add(&second_layer_biases, second_layer_weights,
              params.second_biases) != STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }
  mat_relu(&second_layer_biases);

  Mat last_layer_weights;
  if (mat_multiply(&last_layer_weights, params.output_weights,
                   second_layer_biases) != STATUS_OK) {
    *out = MAT_ZERO;
    return -1;
  }

  mat_softmax(&last_layer_weights);

  free(first_layer_weights.item);
  free(first_layer_biases.item);
  free(second_layer_weights.item);
  free(second_layer_biases.item);

  *out = last_layer_weights;
  return 0;
}

float loss(Params params, Mat *inputs, Mat *labels, size_t count) {
  float acc = 0.0;
  for (int i = 0; i < count; i++) {
    Mat res;
    forward_pass(&res, inputs[i], params);
    if (res.vec_count != 1 || labels[i].vec_count != 1 ||
        res.vec_length != labels[i].vec_length)
      return -1.0;
    for (int j = 0; i < res.vec_length; i++) {
      float difference = res.item[j] - labels[i].item[j];
      acc += difference * difference;
    }
  }
  return acc / count;
}
