#ifndef NEURON_H
#define NEURON_H

#include "mat.h"

typedef struct {
    Mat first_weights;
    Mat first_biases;
    Mat second_weights;
    Mat second_biases;
    Mat output_weights;
} Params;

int forward_pass(Mat *out, Mat input, Params params);

float loss(Params params, Mat* inputs, Mat* labels, size_t count);

#endif
