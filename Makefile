CC = gcc
BUILD = dist

.PHONY: run clean

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/main: main.c mat.c $(BUILD)
	$(CC) mat.c main.c -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/main

run: $(BUILD)/main
	./$(BUILD)/main

clean: $(BUILD)
	rm -rf $(BUILD)
