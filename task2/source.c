#include <mpi.h>
#include <float.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { REPEATS = 5 };

static void fail(int code)
{
    MPI_Abort(MPI_COMM_WORLD, code);
    exit(code);
}

static void *allocate(int count, size_t size)
{
    void *p = calloc((size_t)count, size);
    if (!p)
        fail(1);
    return p;
}

static void fill(double *a, double *b, int n, int stride)
{
    srand(1);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[i * stride + j] = rand() % 21 - 10;
            b[i * stride + j] = rand() % 21 - 10;
        }
}

static void multiply(const double *a, const double *b, double *restrict c, int n)
{
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            double x = a[i * n + k];
            for (int j = 0; j < n; ++j)
                c[i * n + j] += x * b[k * n + j];
        }
}

static double sequential_time(int n, double *c)
{
    double *a = allocate(n * n, sizeof(double));
    double *b = allocate(n * n, sizeof(double));
    fill(a, b, n, n);

    double best = DBL_MAX;
    for (int run = 0; run <= REPEATS; ++run) {
        memset(c, 0, (size_t)(n * n) * sizeof(double));
        double start = MPI_Wtime();
        multiply(a, b, c, n);
        double elapsed = MPI_Wtime() - start;
        if (run > 0 && elapsed < best)
            best = elapsed;
    }

    free(a);
    free(b);
    return best;
}

static void shift(double *block, int count, int axis, int steps, MPI_Comm grid)
{
    if (steps == 0)
        return;

    int src, dst;
    MPI_Cart_shift(grid, axis, -steps, &src, &dst);
    MPI_Sendrecv_replace(block, count, MPI_DOUBLE, dst, axis, src, axis,
                         grid, MPI_STATUS_IGNORE);
}

static void cannon(double *a, double *b, double *c, int m, int q, MPI_Comm grid)
{
    int rank, pos[2];
    MPI_Comm_rank(grid, &rank);
    MPI_Cart_coords(grid, rank, 2, pos);
    shift(a, m * m, 1, pos[0], grid);
    shift(b, m * m, 0, pos[1], grid);

    for (int step = 0; step < q; ++step) {
        multiply(a, b, c, m);
        if (step + 1 < q) {
            shift(a, m * m, 1, 1, grid);
            shift(b, m * m, 0, 1, grid);
        }
    }
}

static double parallel_time(int n, int q, MPI_Comm grid, const double *reference)
{
    int rank;
    MPI_Comm_rank(grid, &rank);
    int m = (n + q - 1) / q;
    int side = m * q;
    if (side > INT_MAX / side)
        fail(1);

    int count = m * m;
    double *A = NULL, *B = NULL, *C = NULL;
    int *counts = NULL, *offsets = NULL;

    if (rank == 0) {
        A = allocate(side * side, sizeof(double));
        B = allocate(side * side, sizeof(double));
        C = allocate(side * side, sizeof(double));
        fill(A, B, n, side);

        counts = allocate(q * q, sizeof(int));
        offsets = allocate(q * q, sizeof(int));
        for (int r = 0; r < q * q; ++r) {
            counts[r] = 1;
            offsets[r] = (r / q) * m * side + (r % q) * m;
        }
    }

    MPI_Datatype vector, block;
    MPI_Type_vector(m, m, side, MPI_DOUBLE, &vector);
    MPI_Type_create_resized(vector, 0, sizeof(double), &block);
    MPI_Type_commit(&block);
    MPI_Type_free(&vector);

    double *a = allocate(count, sizeof(double));
    double *b = allocate(count, sizeof(double));
    double *c = allocate(count, sizeof(double));
    double best = DBL_MAX;

    for (int run = 0; run <= REPEATS; ++run) {
        memset(c, 0, (size_t)count * sizeof(double));
        MPI_Barrier(grid);
        double start = MPI_Wtime();
        MPI_Scatterv(A, counts, offsets, block, a, count, MPI_DOUBLE, 0, grid);
        MPI_Scatterv(B, counts, offsets, block, b, count, MPI_DOUBLE, 0, grid);
        cannon(a, b, c, m, q, grid);
        MPI_Gatherv(c, count, MPI_DOUBLE, C, counts, offsets, block, 0, grid);
        double local = MPI_Wtime() - start;
        double elapsed;
        MPI_Reduce(&local, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
        if (rank == 0 && run > 0 && elapsed < best)
            best = elapsed;
    }

    if (rank == 0) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (C[i * side + j] != reference[i * n + j]) {
                    fprintf(stderr, "Ошибка в C[%d][%d]\n", i, j);
                    fail(2);
                }
    }

    MPI_Type_free(&block);
    free(a);
    free(b);
    free(c);
    free(A);
    free(B);
    free(C);
    free(counts);
    free(offsets);
    return best;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int sizes[] = {384, 768, 1536};
    int tests = sizeof(sizes) / sizeof(sizes[0]);
    if (argc > 1) {
        char *end;
        long n = strtol(argv[1], &end, 10);
        if (argc != 2 || *end || n <= 0 || n > INT_MAX / n) {
            if (rank == 0)
                fprintf(stderr, "Использование: %s [N]\n", argv[0]);
            MPI_Finalize();
            return 1;
        }
        sizes[0] = (int)n;
        tests = 1;
    }

    if (rank == 0)
        printf("N\tP\tВремя (с)\tУскорение\n");

    for (int i = 0; i < tests; ++i) {
        int n = sizes[i];
        double *reference = NULL;
        double t1 = 0.0;
        if (rank == 0) {
            reference = allocate(n * n, sizeof(double));
            t1 = sequential_time(n, reference);
            printf("%d\t1\t%.9f\t1.000\n", n, t1);
            fflush(stdout);
        }
        for (int q = 2; q <= size / q; ++q) {
            int dims[2] = {q, q}, periods[2] = {1, 1};
            MPI_Comm grid;
            MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
            if (grid == MPI_COMM_NULL)
                continue;

            double t = parallel_time(n, q, grid, reference);
            if (rank == 0) {
                printf("%d\t%d\t%.9f\t%.3f\n", n, q * q, t, t1 / t);
                fflush(stdout);
            }
            MPI_Comm_free(&grid);
        }
        free(reference);
    }

    MPI_Finalize();
    return 0;
}
