// Launch FA4 forward once: ./fa4_driver [batch seqlen heads headdim iters]
#include <stdio.h>
#include <stdlib.h>
int fa4_run(int b, int s, int h, int d, int iters);
int main(int argc, char **argv) {
    int b = 4, s = 8192, h = 16, d = 128, it = 1;
    if (argc == 6) { b = atoi(argv[1]); s = atoi(argv[2]); h = atoi(argv[3]); d = atoi(argv[4]); it = atoi(argv[5]); }
    int r = fa4_run(b, s, h, d, it);
    printf(r ? "fa4_fwd failed\n" : "fa4_fwd ok: b=%d s=%d h=%d d=%d iters=%d\n", b, s, h, d, it);
    return r;
}
