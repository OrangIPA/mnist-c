#ifndef SAVES_H
#define SAVES_H

#include "neuron.h"
#include <stdint.h>

int save(Params params, char* filename);
int load(Params *out, char* filename);

#endif
