#include "saves.h"
#include "neuron.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int save(Params params, char *filename) {
  FILE *save = fopen(filename, "wb");
  uint64_t b;
  b = params.first_weights.vec_length;
  fwrite(&b, 8, 1, save);
  b = params.first_weights.vec_count;
  fwrite(&b, 8, 1, save);
  fwrite(params.first_weights.item, 4,
         params.first_weights.vec_length * params.first_weights.vec_count,
         save);

  b = params.first_biases.vec_length;
  fwrite(&b, 8, 1, save);
  b = params.first_biases.vec_count;
  fwrite(&b, 8, 1, save);
  fwrite(params.first_biases.item, 4,
         params.first_biases.vec_length * params.first_biases.vec_count, save);

  b = params.second_weights.vec_length;
  fwrite(&b, 8, 1, save);
  b = params.second_weights.vec_count;
  fwrite(&b, 8, 1, save);
  fwrite(params.second_weights.item, 4,
         params.second_weights.vec_length * params.second_weights.vec_count,
         save);

  b = params.second_biases.vec_length;
  fwrite(&b, 8, 1, save);
  b = params.second_biases.vec_count;
  fwrite(&b, 8, 1, save);
  fwrite(params.second_biases.item, 4,
         params.second_biases.vec_length * params.second_biases.vec_count,
         save);

  b = params.output_weights.vec_length;
  fwrite(&b, 8, 1, save);
  b = params.output_weights.vec_count;
  fwrite(&b, 8, 1, save);
  fwrite(params.output_weights.item, 4,
         params.output_weights.vec_length * params.output_weights.vec_count,
         save);

  fclose(save);

  return 0;
}

int load(Params *out, char *filename) {
  FILE *save = fopen(filename, "rb");
  uint64_t b;
  size_t len;
  fread(&b, 8, 1, save);
  out->first_weights.vec_length = b;
  fread(&b, 8, 1, save);
  out->first_weights.vec_count = b;
  len = out->first_weights.vec_length * out->first_weights.vec_count;
  out->first_weights.item = malloc(len * sizeof(float));
  fread(out->first_weights.item, 4, len, save);

  fread(&b, 8, 1, save);
  out->first_biases.vec_length = b;
  fread(&b, 8, 1, save);
  out->first_biases.vec_count = b;
  len = out->first_biases.vec_length * out->first_biases.vec_count;
  out->first_biases.item = malloc(len * sizeof(float));
  fread(out->first_biases.item, 4, len, save);

  fread(&b, 8, 1, save);
  out->second_weights.vec_length = b;
  fread(&b, 8, 1, save);
  out->second_weights.vec_count = b;
  len = out->second_weights.vec_length * out->second_weights.vec_count;
  out->second_weights.item = malloc(len * sizeof(float));
  fread(out->second_weights.item, 4, len, save);

  fread(&b, 8, 1, save);
  out->second_biases.vec_length = b;
  fread(&b, 8, 1, save);
  out->second_biases.vec_count = b;
  len = out->second_biases.vec_length * out->second_biases.vec_count;
  out->second_biases.item = malloc(len * sizeof(float));
  fread(out->second_biases.item, 4, len, save);

  fread(&b, 8, 1, save);
  out->output_weights.vec_length = b;
  fread(&b, 8, 1, save);
  out->output_weights.vec_count = b;
  len = out->output_weights.vec_length * out->output_weights.vec_count;
  out->output_weights.item = malloc(len * sizeof(float));
  fread(out->output_weights.item, 4, len, save);

  return 0;
}
