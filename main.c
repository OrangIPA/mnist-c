#include <stdio.h>
#include <raylib.h>

int main() {
    printf("hello\n");
    InitWindow(800, 600, "mnist");

    while(!WindowShouldClose()) {
        BeginDrawing();
        ClearBackground(RAYWHITE);
        EndDrawing();
    }

    CloseWindow();

    return 0;
}
