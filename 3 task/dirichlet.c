#include <errno.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PI = 3.14159265358979323846;

typedef enum { SOURCE_SIN, SOURCE_POLY, SOURCE_ZERO, SOURCE_FILE } Source;
static const char *const SOURCE_NAMES[] = {"sin", "poly", "zero", "file"};

typedef struct {
    int n;                 
    int block;
    int max_iters;
    double eps;
    double boundary;
    bool serial;
    Source source;
    const char *rhs_path;
    const char *output_path;
} Options;

typedef struct {
    int n;
    int first_row;          
    int rows;              
    size_t stride;          
    double h;
    double *u;
    double *rhs;            
} Grid;

typedef struct {
    int iterations;
    bool converged;
    double max_update;
} Result;

typedef struct {
    double max_residual;
    double max_exact_error;
} Diagnostics;

static int min_int(int a, int b)
{
    return a < b ? a : b;
}

static int first_block(int blocks, int rank, int processes)
{
    return rank * (blocks / processes) + min_int(rank, blocks % processes);
}

static void print_usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Usage: %s [options]\n"
            "  --n N           Interior nodes per axis (default 63)\n"
            "  --block B       Block side in nodes (default 16)\n"
            "  --eps EPS       Stop at max absolute update <= EPS (default 1e-9)\n"
            "  --max-iters K   Sweep limit (default 1000000)\n"
            "  --boundary C    Temperature on all four edges (default 20)\n"
            "  --case NAME     sin, poly, or zero (default sin)\n"
            "  --rhs PATH      Read N*N whitespace-separated f values in row order\n"
            "                  Specify either --case or --rhs\n"
            "  --output PATH   Write x,y,u to a CSV file, including the edges\n"
            "  --serial        Use the reference row-by-row solver (one MPI process)\n"
            "  --help          Show this help\n"
            "Exit codes: 0 converged, 1 error, 2 sweep limit reached.\n",
            program);
}

static bool parse_int(const char *text, int limit, int *value)
{
    char *end;
    errno = 0;
    const long number = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || number < 1 || number > limit) {
        return false;
    }
    *value = (int)number;
    return true;
}

static bool parse_real(const char *text, double *value)
{
    char *end;
    errno = 0;
    const double number = strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !isfinite(number)) {
        return false;
    }
    *value = number;
    return true;
}

static bool parse_options(int argc, char **argv, Options *options)
{
    bool explicit_case = false;
    for (int index = 1; index < argc; ++index) {
        const char *flag = argv[index];
        if (strcmp(flag, "--serial") == 0) {
            options->serial = true;
            continue;
        }
        if (index == argc - 1) {
            fprintf(stderr, "Missing value or unknown option: %s\n", flag);
            return false;
        }
        const char *value = argv[++index];
        bool valid = true;
        if (strcmp(flag, "--n") == 0) {
            valid = parse_int(value, INT_MAX / 2, &options->n);
        } else if (strcmp(flag, "--block") == 0) {
            valid = parse_int(value, INT_MAX, &options->block);
        } else if (strcmp(flag, "--max-iters") == 0) {
            valid = parse_int(value, INT_MAX, &options->max_iters);
        } else if (strcmp(flag, "--eps") == 0) {
            valid = parse_real(value, &options->eps) && options->eps > 0.0;
        } else if (strcmp(flag, "--boundary") == 0) {
            valid = parse_real(value, &options->boundary);
        } else if (strcmp(flag, "--case") == 0) {
            valid = false;
            for (int source = 0; source < SOURCE_FILE; ++source) {
                if (strcmp(value, SOURCE_NAMES[source]) == 0) {
                    options->source = (Source)source;
                    explicit_case = true;
                    valid = true;
                    break;
                }
            }
        } else if (strcmp(flag, "--rhs") == 0) {
            options->rhs_path = value;
            valid = *value != '\0';
        } else if (strcmp(flag, "--output") == 0) {
            options->output_path = value;
            valid = *value != '\0';
        } else {
            fprintf(stderr, "Unknown option: %s\n", flag);
            return false;
        }
        if (!valid) {
            fprintf(stderr, "Invalid value for %s: %s\n", flag, value);
            return false;
        }
    }
    if (options->rhs_path != NULL) {
        if (explicit_case) {
            fprintf(stderr, "Specify either --case or --rhs.\n");
            return false;
        }
        options->source = SOURCE_FILE;
    }
    return true;
}

static double exact_offset(Source source, double x, double y)
{
    if (source == SOURCE_SIN) {
        return sin(PI * x) * sin(PI * y);
    }
    if (source == SOURCE_POLY) {
        return 16.0 * x * (1.0 - x) * y * (1.0 - y);
    }
    return 0.0;
}

static double source_value(Source source, double x, double y)
{
    if (source == SOURCE_SIN) {
        return -2.0 * PI * PI * exact_offset(source, x, y);
    }
    if (source == SOURCE_POLY) {
        return -32.0 * (x * (1.0 - x) + y * (1.0 - y));
    }
    return 0.0;
}

static bool read_source(Grid *grid, const char *path)
{
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        perror(path);
        return false;
    }
    const double h2 = grid->h * grid->h;
    char token[128];
    bool ok = true;
    for (int row = 1; row <= grid->n && ok; ++row) {
        for (int col = 1; col <= grid->n; ++col) {
            double value;
            if (fscanf(file, "%127s", token) != 1 || strlen(token) == sizeof token - 1 ||
                !parse_real(token, &value)) {
                fprintf(stderr, "Expected finite f at row %d, column %d in %s.\n",
                        row, col, path);
                ok = false;
                break;
            }
            grid->rhs[(size_t)row * grid->stride + (size_t)col] = h2 * value;
        }
    }
    if (ok && (fscanf(file, "%127s", token) != EOF || ferror(file))) {
        fprintf(stderr, "Extra data or read error in %s.\n", path);
        ok = false;
    }
    if (fclose(file) != 0) {
        perror(path);
        ok = false;
    }
    return ok;
}

static double *alloc_values(size_t rows, size_t stride)
{
    if (rows > SIZE_MAX / sizeof(double) / stride) {
        return NULL;
    }
    return calloc(rows * stride, sizeof(double));
}

static bool init_grid(Grid *grid, const Options *options)
{
    const size_t stride = grid->stride;
    const size_t rows = (size_t)grid->rows + 2;
    grid->u = alloc_values(rows, stride);
    grid->rhs = alloc_values(rows, stride);
    if (grid->u == NULL || grid->rhs == NULL) {
        return false;
    }
    const double h2 = grid->h * grid->h;
    for (size_t row = 0; row < rows; ++row) {
        const size_t global_row = (size_t)(grid->first_row - 1) + row;
        for (size_t col = 0; col < stride; ++col) {
            const size_t pos = row * stride + col;
            grid->u[pos] = options->boundary;
            if (row > 0 && row + 1 < rows && col > 0 && col + 1 < stride &&
                options->source != SOURCE_FILE) {
                grid->rhs[pos] = h2 * source_value(options->source,
                                                  (double)col * grid->h,
                                                  (double)global_row * grid->h);
            }
        }
    }
    return true;
}

static double update_block(Grid *grid, int row_first, int row_limit,
                           int col_first, int col_limit)
{
    const size_t stride = grid->stride;
    double *u = grid->u;
    const double *rhs = grid->rhs;
    double largest = 0.0;

    for (int row = row_first; row < row_limit; ++row) {
        size_t pos = (size_t)row * stride + (size_t)col_first;
        for (int col = col_first; col < col_limit; ++col, ++pos) {
            const double old = u[pos];
            const double next = 0.25 * (u[pos - stride] + u[pos + stride] +
                                        u[pos - 1] + u[pos + 1] - rhs[pos]);
            const double change = fabs(next - old);
            if (!isfinite(change)) {
                return INFINITY;
            }
            u[pos] = next;
            if (change > largest) {
                largest = change;
            }
        }
    }
    return largest;
}

static Result solve_serial(Grid *grid, const Options *options)
{
    Result result = {0};
    const int limit = grid->n + 1;
    for (int k = 0; k < options->max_iters; ++k) {
        result.max_update = update_block(grid, 1, limit, 1, limit);
        result.iterations = k + 1;
        result.converged = result.max_update <= options->eps;
        if (result.converged || !isfinite(result.max_update)) {
            break;
        }
    }
    return result;
}

static Result solve_wave(Grid *grid, const Options *options, int rank, int processes)
{
    enum { TAG_WAVE, TAG_PREVIOUS };
    const int n = grid->n;
    const int block = options->block;
    const int blocks = 1 + (n - 1) / block;
    const int first_br = (grid->first_row - 1) / block;
    const int last_br = (grid->first_row + grid->rows - 2) / block;
    const int last_wave = last_br + blocks - 1;
    const int above = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    const int below = rank + 1 < processes ? rank + 1 : MPI_PROC_NULL;
    const size_t stride = grid->stride;
    Result result = {0};

    for (int k = 0; k < options->max_iters; ++k) {
        double max_update = 0.0;
        for (int wave = first_br; wave <= last_wave; ++wave) {
            const int first = wave < first_br + blocks ? first_br : wave - (blocks - 1);
            const int last = min_int(wave, last_br);
            for (int br = first; br <= last; ++br) {
                const int bc = wave - br;
                const int row_first = 1 + (br - first_br) * block;
                const int col_first = 1 + bc * block;
                const int row_limit = row_first + min_int(block, grid->rows + 1 - row_first);
                const int cols = min_int(block, n + 1 - col_first);

          
                if (br == first_br && above != MPI_PROC_NULL) {
                    MPI_Recv(grid->u + col_first, cols, MPI_DOUBLE, above, TAG_WAVE,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
                const double change = update_block(grid, row_first, row_limit,
                                                   col_first, col_first + cols);
                if (change > max_update) {
                    max_update = change;
                }
                if (br == last_br && below != MPI_PROC_NULL) {
                    MPI_Send(grid->u + (size_t)grid->rows * stride + col_first,
                             cols, MPI_DOUBLE, below, TAG_WAVE, MPI_COMM_WORLD);
                }
            }
        }
        
        if (processes > 1) {
            MPI_Sendrecv(grid->u + stride + 1, n, MPI_DOUBLE, above, TAG_PREVIOUS,
                         grid->u + ((size_t)grid->rows + 1) * stride + 1, n,
                         MPI_DOUBLE, below, TAG_PREVIOUS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        MPI_Allreduce(&max_update, &result.max_update, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        result.iterations = k + 1;
        result.converged = result.max_update <= options->eps;
        if (result.converged || !isfinite(result.max_update)) {
            break;
        }
    }
    return result;
}

static Diagnostics analyze_grid(const Grid *grid, const Options *options)
{
    Diagnostics diagnostics = {0};
    const size_t stride = grid->stride;
    const double h2 = grid->h * grid->h;
    const double *u = grid->u;
    for (int row = 1; row <= grid->rows; ++row) {
        const int global_row = grid->first_row + row - 1;
        for (int col = 1; col <= grid->n; ++col) {
            const size_t pos = (size_t)row * stride + (size_t)col;
            const double center = u[pos];
            const double sum = (u[pos - stride] - center) + (u[pos + stride] - center) +
                               (u[pos - 1] - center) + (u[pos + 1] - center);
            const double residual = fabs((sum - grid->rhs[pos]) / h2);
            diagnostics.max_residual = fmax(diagnostics.max_residual,
                                            isfinite(residual) ? residual : INFINITY);
            if (options->source != SOURCE_FILE) {
                const double exact = options->boundary +
                                     exact_offset(options->source, col * grid->h, global_row * grid->h);
                diagnostics.max_exact_error = fmax(diagnostics.max_exact_error,
                                                   fabs(center - exact));
            }
        }
    }
    return diagnostics;
}

static bool write_csv(const Grid *grid, const char *path)
{
    FILE *file = fopen(path, "w");
    if (file == NULL) {
        perror(path);
        return false;
    }
    fprintf(file, "x,y,u\n");
    for (size_t row = 0; row < grid->stride && !ferror(file); ++row) {
        for (size_t col = 0; col < grid->stride; ++col) {
            const double x = col + 1 == grid->stride ? 1.0 : (double)col * grid->h;
            const double y = row + 1 == grid->stride ? 1.0 : (double)row * grid->h;
            fprintf(file, "%.17g,%.17g,%.17g\n", x, y,
                    grid->u[row * grid->stride + col]);
        }
    }
    bool ok = !ferror(file);
    if (fclose(file) != 0) {
        ok = false;
    }
    if (!ok) {
        fprintf(stderr, "Could not finish writing %s.\n", path);
    }
    return ok;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    Options options = {.n = 63, .block = 16, .max_iters = 1000000, .eps = 1e-9,
                       .boundary = 20.0, .source = SOURCE_SIN};
    enum { RUN, HELP, INVALID };
    int action = RUN;
    if (rank == 0) {
        if (argc == 2 && strcmp(argv[1], "--help") == 0) {
            print_usage(stdout, argv[0]);
            action = HELP;
        } else if (!parse_options(argc, argv, &options)) {
            action = INVALID;
        }
    }
    MPI_Bcast(&action, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (action != RUN) {
        MPI_Finalize();
        return action == HELP ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    int source = options.source;
    bool save_output = options.output_path != NULL;
    MPI_Bcast(&options.n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&options.block, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&options.max_iters, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&options.eps, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&options.boundary, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&options.serial, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
    MPI_Bcast(&source, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&save_output, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
    options.source = (Source)source;

    const int blocks = 1 + (options.n - 1) / options.block;
    if ((options.serial && processes != 1) || processes > blocks) {
        if (rank == 0) {
            if (options.serial) {
                fprintf(stderr, "--serial requires one MPI process.\n");
            } else {
                fprintf(stderr, "Too many MPI processes (%d) for %d block rows. "
                                "Use fewer processes or a smaller --block.\n",
                        processes, blocks);
            }
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const int n = options.n;
    const int rows_before = first_block(blocks, rank, processes) * options.block;
    const int rows_end = min_int(n, first_block(blocks, rank + 1, processes) * options.block);
    Grid grid = {.n = n, .first_row = 1 + rows_before, .rows = rows_end - rows_before,
                 .stride = (size_t)n + 2, .h = 1.0 / (n + 1)};
    int status = EXIT_FAILURE;
    double *buffer = NULL;
    int *counts = NULL;
    int *displs = NULL;
    MPI_Datatype row_type = MPI_DATATYPE_NULL;
    const int local_ok = init_grid(&grid, &options);
    int ok;
    MPI_Allreduce(&local_ok, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ok) {
        if (rank == 0) {
            fprintf(stderr, "Could not allocate the local grid arrays on all processes.\n");
        }
        goto cleanup;
    }

    Grid file_grid = grid;
    const bool parallel_io = processes > 1 && (options.source == SOURCE_FILE || save_output);
    if (parallel_io) {
        if (rank == 0) {
            buffer = alloc_values(grid.stride, grid.stride);
            counts = malloc(2 * (size_t)processes * sizeof *counts);
            ok = buffer != NULL && counts != NULL;
            if (ok) {
                displs = counts + processes;
                for (int p = 0; p < processes; ++p) {
                    const int start = first_block(blocks, p, processes) * options.block;
                    const int end = min_int(n, first_block(blocks, p + 1, processes) *
                                              options.block);
                    counts[p] = end - start;
                    displs[p] = 1 + start;
                }
                file_grid.rhs = buffer;
                file_grid.u = buffer;
            } else {
                fprintf(stderr, "Could not allocate the grid for file input/output.\n");
            }
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) {
            goto cleanup;
        }
        MPI_Type_contiguous((int)grid.stride, MPI_DOUBLE, &row_type);
        MPI_Type_commit(&row_type);
    }

    if (options.source == SOURCE_FILE) {
        if (rank == 0) {
            ok = read_source(&file_grid, options.rhs_path);
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) {
            goto cleanup;
        }
        if (parallel_io) {
            MPI_Scatterv(file_grid.rhs, counts, displs, row_type,
                         grid.rhs + grid.stride, grid.rows, row_type, 0, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const Result result = options.serial ? solve_serial(&grid, &options)
                                         : solve_wave(&grid, &options, rank, processes);
    const double elapsed = MPI_Wtime() - start;
    if (!isfinite(result.max_update)) {
        if (rank == 0) {
            fprintf(stderr, "Non-finite update at sweep %d.\n", result.iterations);
        }
        goto cleanup;
    }

    const Diagnostics diagnostics = analyze_grid(&grid, &options);
    const double local[] = {elapsed, diagnostics.max_residual, diagnostics.max_exact_error};
    double global[3];
    MPI_Reduce(local, global, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("mode=%s case=%s n=%d block=%d processes=%d iterations=%d converged=%s seconds=%.9f\n",
               options.serial ? "serial" : "wave", SOURCE_NAMES[options.source], options.n,
               options.block, processes, result.iterations, result.converged ? "yes" : "no",
               global[0]);
        printf("h=%.17g max_update=%.17g max_residual=%.17g\n",
               grid.h, result.max_update, global[1]);
        if (options.source != SOURCE_FILE) {
            printf("max_exact_error=%.17g\n", global[2]);
        }
    }
    if (save_output) {
        if (parallel_io) {
            MPI_Gatherv(grid.u + grid.stride, grid.rows, row_type,
                        file_grid.u, counts, displs, row_type, 0, MPI_COMM_WORLD);
        }
        if (rank == 0) {
            if (parallel_io) {
                for (size_t col = 0; col < grid.stride; ++col) {
                    buffer[col] = options.boundary;
                    buffer[(grid.stride - 1) * grid.stride + col] = options.boundary;
                }
            }
            ok = write_csv(&file_grid, options.output_path);
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) {
            goto cleanup;
        }
    }
    status = result.converged ? EXIT_SUCCESS : 2;

cleanup:
    if (row_type != MPI_DATATYPE_NULL) {
        MPI_Type_free(&row_type);
    }
    free(counts);
    free(buffer);
    free(grid.rhs);
    free(grid.u);
    MPI_Finalize();
    return status;
}
