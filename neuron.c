#include "neuron.h"
#include "mat.h"
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

int forward_pass(Activations *out, Mat input, Params params) {
  Mat first_layer_weights;
  if (mat_multiply(&first_layer_weights, params.first_weights, input) !=
      STATUS_OK) {
    return -1;
  }

  Mat first_layer_biases;
  if (mat_add(&first_layer_biases, first_layer_weights, params.first_biases) !=
      STATUS_OK) {
    return -1;
  }
  mat_relu(&first_layer_biases);
  out->first_layer = first_layer_biases;

  Mat second_layer_weights;
  if (mat_multiply(&second_layer_weights, params.second_weights,
                   first_layer_biases) != STATUS_OK) {
    return -1;
  }

  Mat second_layer_biases;
  if (mat_add(&second_layer_biases, second_layer_weights,
              params.second_biases) != STATUS_OK) {
    return -1;
  }
  out->second_layer_pre = mat_dup(second_layer_biases);
  mat_relu(&second_layer_biases);
  out->second_layer = second_layer_biases;

  Mat last_layer_weights;
  if (mat_multiply(&last_layer_weights, params.output_weights,
                   second_layer_biases) != STATUS_OK) {
    return -1;
  }

  mat_softmax(&last_layer_weights);

  free(second_layer_weights.item);
  free(first_layer_weights.item);

  out->output_layer = last_layer_weights;
  return 0;
}

float loss(Params params, Mat *inputs, Mat *labels, size_t count) {
  float acc = 0.0;
  for (int i = 0; i < count; i++) {
    Activations inference_res;
    forward_pass(&inference_res, inputs[i], params);
    if (inference_res.output_layer.vec_count != 1 || labels[i].vec_count != 1 ||
        inference_res.output_layer.vec_length != labels[i].vec_length)
      return -1.0;
    for (int j = 0; j < inference_res.output_layer.vec_length; j++) {
      float difference = inference_res.output_layer.item[j] - labels[i].item[j];
      acc += difference * difference;
    }
  }
  return acc / count;
}

int backprop_step(Params *params, Mat *images, Mat *labels, size_t count) {
  Mat step_acc = mat_init(params->output_weights.vec_length,
                          params->output_weights.vec_count, 0.0);
  float l = loss(*params, images, labels, IMAGES_TO_PULL);
  for (int image_number = 0; image_number < IMAGES_TO_PULL; image_number++) {
    Activations activations;
    forward_pass(&activations, images[image_number], *params);

    Mat output_weight_step = mat_init(params->output_weights.vec_length,
                                      params->output_weights.vec_count, 0.0);
    for (int k = 0; k < output_weight_step.vec_count; k++) {
      for (int j = 0; j < output_weight_step.vec_length; j++) {
        int idx = k * output_weight_step.vec_length + j;

        // derivative magic voodoo
        output_weight_step.item[idx] =
            2 *
            (activations.output_layer.item[j] - labels[image_number].item[j]) *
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
    params->output_weights.item[ii] -= (step_acc.item[ii] * 0.001);
  }

  free(step_acc.item);
  return 0;
}
