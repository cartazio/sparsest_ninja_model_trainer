#include <cblas.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Feature-major: x[cols][T], y[rows][T], W[rows][cols]
// y += W * x  in feature-major = each row of W dot each row of x, accumulated into y
// This is: y^T += x^T * W^T, i.e. GEMM with (T, cols) * (cols, rows) -> (T, rows)
// But our layout is [features][T], so y[r*T+k]. Treat as:
//   C[T, rows] += A[T, cols] * B[cols, rows]
//   cblas_sgemm(RowMajor, NoTrans, NoTrans, T, rows, cols, 1.0, x_T, cols, W_T, rows, 1.0, y_T, rows)
// where x_T[k*cols + c] = x[c*T + k], etc. But our data is column-major in the T dimension.
// Simpler: treat feature-major as column-major matrices of shape (T, features).
//   y(T×rows) += x(T×cols) * W^T(cols×rows)
//   = cblas_sgemm(ColMajor, NoTrans, Trans, T, rows, cols, 1.0, x, T, W, rows, 1.0, y, T)
// Wait, W is [rows][cols] row-major. W^T is [cols][rows].
// cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans, T, rows, cols, 1, x, T, W, cols_wrong)
// Actually: feature-major x means x is stored as x[feature * T + token].
// That's a (features × T) row-major matrix, which is a (T × features) column-major matrix.
// So x is column-major (T, cols), y is column-major (T, rows).
// We want y += x * W^T  where W is (rows, cols) row-major.
// cblas: C = alpha * A * B + beta * C
// A = x: ColMajor, (T, cols), lda = T
// B = W^T: we pass W as (rows, cols) row-major and say Trans
//   W row-major (rows, cols) = W col-major (cols, rows), so B = W, CblasTrans
//   ldb = rows (col-major leading dim of the (cols, rows) matrix)
//   Wait: W[rows][cols] row-major. In column-major terms, that's a (cols, rows) matrix with ldb = cols... no.
//   Row-major W[rows][cols] means W[r*cols + c]. Column-major interpretation: (cols, rows) with stride cols.
//   We want W^T which is (cols, rows). So B = W as col-major (cols, rows), NoTrans? No, (rows, cols) transposed.
// Let me just use RowMajor and think row-major:
//   y^T(rows, T) += W(rows, cols) * x^T(cols, T)
//   = cblas_sgemm(RowMajor, NoTrans, NoTrans, rows, T, cols, 1, W, cols, x_as_rowmajor, T, 1, y_as_rowmajor, T)
// But x is feature-major = x[feature][T] = row-major (cols, T) ✓
// And y is feature-major = y[feature][T] = row-major (rows, T) ✓
// So: C(rows,T) = A(rows,cols) * B(cols,T) + C, all row-major. Clean.

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void bench(int rows, int cols, int T) {
    int ambient = rows * cols;
    float *W = calloc(ambient, sizeof(float));
    float *x = calloc(cols * T, sizeof(float));
    float *y = calloc(rows * T, sizeof(float));
    // fill with small random
    unsigned s = 42;
    for (int i = 0; i < ambient; i++) { s = s * 1103515245 + 12345; W[i] = (float)(s >> 16) / 65536.0f - 0.5f; }
    for (int i = 0; i < cols * T; i++) { s = s * 1103515245 + 12345; x[i] = (float)(s >> 16) / 65536.0f - 0.5f; }

    double flop = 2.0 * rows * cols * T;
    // warmup
    for (int i = 0; i < 3; i++) {
        memset(y, 0, rows * T * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    rows, T, cols, 1.0f, W, cols, x, T, 0.0f, y, T);
    }
    int iters = (int)(2e9 / flop);
    if (iters < 3) iters = 3;
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    rows, T, cols, 1.0f, W, cols, x, T, 0.0f, y, T);
    }
    double dt = now_sec() - t0;
    double gflops = flop * iters / dt / 1e9;
    printf("%4dx%-4d T=%-4d  openblas_sgemm=%7.2f GF/s  (%d iters, %.3fs)\n",
           rows, cols, T, gflops, iters, dt);
    free(W); free(x); free(y);
}

int main(void) {
    printf("# OpenBLAS sgemm dense baseline — full-rank matmul, same shapes\n");
    int shapes[][2] = {{512,512},{1024,1024},{2048,512}};
    int ts[] = {128, 272}; // padded_token_extent(257) = 272
    for (int s = 0; s < 3; s++)
        for (int ti = 0; ti < 2; ti++)
            bench(shapes[s][0], shapes[s][1], ts[ti]);
    return 0;
}
