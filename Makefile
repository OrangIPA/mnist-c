CC = gcc
BUILD = dist
SRCS = main.c mat.c

.PHONY: run clean

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/main: $(SRCS) $(BUILD)
	$(CC) $(SRCS) -I./include -L./vendor/raylib -lraylib -lm -lX11 -o $(BUILD)/main

run: $(BUILD)/main
	./$(BUILD)/main

clean: $(BUILD)
	rm -rf $(BUILD)
