#ifndef NEURON_H
#define NEURON_H

#include "mat.h"
#include <stddef.h>

#define IMAGES_TO_PULL 60000

typedef struct {
    Mat first_weights;
    Mat first_biases;
    Mat second_weights;
    Mat second_biases;
    Mat output_weights;
} Params;

typedef struct {
    Mat first_layer;
    Mat second_layer;
    Mat second_layer_pre;
    Mat output_layer;
} Activations;

int forward_pass(Activations *out, Mat input, Params params);

float loss(Params params, Mat* inputs, Mat* labels, size_t count);

int backprop_step(Params *params, Mat *images, Mat *labels, size_t count);

#endif
