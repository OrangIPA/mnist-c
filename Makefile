CC = gcc
BUILD = dist
SRCS = main.c mat.c neuron.c

.PHONY: run clean dev

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/main: $(SRCS) $(BUILD)
	$(CC) $(SRCS) -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/main

$(BUILD)/main-dev: $(SRCS) $(BUILD)
	$(CC) $(SRCS) -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/main-dev -g -O0

run: $(BUILD)/main
	./$(BUILD)/main

dev: $(BUILD)/main-dev
	gdb ./$(BUILD)/main-dev

clean: $(BUILD)
	rm -rf $(BUILD)
