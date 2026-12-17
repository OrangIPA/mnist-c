CC = gcc
BUILD = dist
SRCS = mat.c neuron.c saves.c

.PHONY: irun idev trun tdev clean

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/inference: inference.c $(SRCS) $(BUILD)
	$(CC) inference.c $(SRCS) -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/inference

$(BUILD)/inference-dev: inference.c $(SRCS) $(BUILD)
	$(CC) inference.c $(SRCS) -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/inference-dev -g -O0

irun: $(BUILD)/inference
	./$(BUILD)/inference

idev: $(BUILD)/inference-dev
	gdb ./$(BUILD)/inference-dev

$(BUILD)/training: training.c $(SRCS) $(BUILD)
	$(CC) training.c $(SRCS) -O3 -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/training

$(BUILD)/training-dev: training.c $(SRCS) $(BUILD)
	$(CC) training.c $(SRCS) -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/training-dev -g -O0

trun: $(BUILD)/training
	./$(BUILD)/training

tdev: $(BUILD)/training-dev
	gdb ./$(BUILD)/training-dev

clean: $(BUILD)
	rm -rf $(BUILD)
