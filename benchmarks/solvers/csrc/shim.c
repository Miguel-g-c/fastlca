// Thin C shim over UMFPACK and KLU so the Rust side never has to mirror
// SuiteSparse struct layouts (klu_common, Control/Info arrays).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "umfpack.h"
#include "klu.h"

// ---------------------------------------------------------------- UMFPACK
// The int32 ("di") routines run out of their 32-bit workspace on large, nearly dense
// factors (e.g. 1% density at n=20,000). On UMFPACK_ERROR_out_of_memory the context
// switches to the int64 ("dl") routines, which is what SciPy and Brightway use.
typedef struct {
    void *sym;
    void *num;
    int use_l, n;
    int64_t *Lp, *Li;
    double control[UMFPACK_CONTROL];
    double info[UMFPACK_INFO];
} umf_ctx;

umf_ctx *umf_new(void) {
    umf_ctx *c = calloc(1, sizeof(umf_ctx));
    umfpack_di_defaults(c->control);
    return c;
}

// The defaults, but for the strategy and the steps of refinement of a solve.
void umf_set(umf_ctx *c, int symmetric, int refinement_steps) {
    c->control[UMFPACK_STRATEGY] =
        symmetric ? UMFPACK_STRATEGY_SYMMETRIC : UMFPACK_STRATEGY_UNSYMMETRIC;
    c->control[UMFPACK_IRSTEP] = refinement_steps;
}

static void umf_free_factors(umf_ctx *c) {
    if (c->use_l) {
        if (c->num) umfpack_dl_free_numeric(&c->num);
        if (c->sym) umfpack_dl_free_symbolic(&c->sym);
    } else {
        if (c->num) umfpack_di_free_numeric(&c->num);
        if (c->sym) umfpack_di_free_symbolic(&c->sym);
    }
    c->num = c->sym = NULL;
}

int umf_symbolic(umf_ctx *c, int n, const int *Ap, const int *Ai, const double *Ax) {
    umf_free_factors(c);
    c->n = n;
    if (c->use_l) {
        return umfpack_dl_symbolic(n, n, c->Lp, c->Li, Ax, &c->sym, c->control, c->info);
    }
    return umfpack_di_symbolic(n, n, Ap, Ai, Ax, &c->sym, c->control, c->info);
}

int umf_numeric(umf_ctx *c, const int *Ap, const int *Ai, const double *Ax) {
    if (c->use_l) {
        if (c->num) umfpack_dl_free_numeric(&c->num);
        return umfpack_dl_numeric(c->Lp, c->Li, Ax, c->sym, &c->num, c->control, c->info);
    }
    if (c->num) umfpack_di_free_numeric(&c->num);
    int st = umfpack_di_numeric(Ap, Ai, Ax, c->sym, &c->num, c->control, c->info);
    if (st != UMFPACK_ERROR_out_of_memory) return st;
    // switch to the 64-bit family
    umf_free_factors(c);
    int n = c->n;
    int64_t nz = Ap[n];
    c->Lp = malloc(sizeof(int64_t) * (n + 1));
    c->Li = malloc(sizeof(int64_t) * nz);
    for (int i = 0; i <= n; i++) c->Lp[i] = Ap[i];
    for (int64_t i = 0; i < nz; i++) c->Li[i] = Ai[i];
    c->use_l = 1;
    st = umfpack_dl_symbolic(n, n, c->Lp, c->Li, Ax, &c->sym, c->control, c->info);
    if (st != UMFPACK_OK) return st;
    return umfpack_dl_numeric(c->Lp, c->Li, Ax, c->sym, &c->num, c->control, c->info);
}

// Thread-safe solve: caller owns x, b, and workspaces Wi (n ints) and W (5n doubles).
int umf_wsolve(const umf_ctx *c, int transpose, const int *Ap, const int *Ai,
               const double *Ax, double *x, const double *b, int *Wi, double *W) {
    double info[UMFPACK_INFO];
    int sys = transpose ? UMFPACK_At : UMFPACK_A;
    if (c->use_l) {
        int64_t *Wl = malloc(sizeof(int64_t) * c->n);
        int st = umfpack_dl_wsolve(sys, c->Lp, c->Li, Ax, x, b, c->num, c->control, info, Wl, W);
        free(Wl);
        return st;
    }
    return umfpack_di_wsolve(sys, Ap, Ai, Ax, x, b, c->num, c->control, info, Wi, W);
}

// int64_t, not long: long is 32 bits on Windows
int64_t umf_lu_nnz(const umf_ctx *c) {
    if (c->use_l) {
        int64_t lnz, unz, nr, nc, nzud;
        if (umfpack_dl_get_lunz(&lnz, &unz, &nr, &nc, &nzud, c->num) != UMFPACK_OK) return -1;
        return lnz + unz;
    }
    int lnz, unz, nr, nc, nzud;
    if (umfpack_di_get_lunz(&lnz, &unz, &nr, &nc, &nzud, c->num) != UMFPACK_OK) return -1;
    return (int64_t)lnz + (int64_t)unz;
}

void umf_free(umf_ctx *c) {
    if (!c) return;
    umf_free_factors(c);
    free(c->Lp);
    free(c->Li);
    free(c);
}

// ---------------------------------------------------------------- KLU
typedef struct {
    klu_common common;
    klu_symbolic *sym;
    klu_numeric *num;
} klu_ctx;

klu_ctx *kl_new(void) {
    klu_ctx *c = calloc(1, sizeof(klu_ctx));
    klu_defaults(&c->common);
    return c;
}

// -1: the rows are not scaled, and the input is not checked (klu.h)
void kl_unscaled(klu_ctx *c) {
    c->common.scale = -1;
}

int kl_analyze(klu_ctx *c, int n, int *Ap, int *Ai) {
    if (c->sym) klu_free_symbolic(&c->sym, &c->common);
    c->sym = klu_analyze(n, Ap, Ai, &c->common);
    return c->sym ? 0 : c->common.status;
}

int kl_factor(klu_ctx *c, int *Ap, int *Ai, double *Ax) {
    if (c->num) klu_free_numeric(&c->num, &c->common);
    c->num = klu_factor(Ap, Ai, Ax, c->sym, &c->common);
    return c->num ? 0 : c->common.status;
}

int kl_refactor(klu_ctx *c, int *Ap, int *Ai, double *Ax) {
    return klu_refactor(Ap, Ai, Ax, c->sym, c->num, &c->common) ? 0 : c->common.status;
}

// Not thread-safe (KLU uses Numeric->Xwork); one ctx per thread for parallel use.
int kl_solve(klu_ctx *c, int transpose, int ldim, int nrhs, double *B) {
    int ok = transpose ? klu_tsolve(c->sym, c->num, ldim, nrhs, B, &c->common)
                       : klu_solve(c->sym, c->num, ldim, nrhs, B, &c->common);
    return ok ? 0 : c->common.status;
}

// Share the symbolic analysis of `src` and factor numerically into `dst`.
int kl_factor_shared(klu_ctx *dst, const klu_ctx *src, int *Ap, int *Ai, double *Ax) {
    if (dst->num) klu_free_numeric(&dst->num, &dst->common);
    dst->num = klu_factor(Ap, Ai, Ax, src->sym, &dst->common);
    dst->sym = src->sym; // borrowed; never freed through dst
    return dst->num ? 0 : dst->common.status;
}

int64_t kl_lu_nnz(const klu_ctx *c) {
    if (!c->num) return -1;
    return (int64_t)c->num->lnz + (int64_t)c->num->unz + (int64_t)c->num->nzoff;
}

void kl_free_borrowed(klu_ctx *c) {
    if (!c) return;
    if (c->num) klu_free_numeric(&c->num, &c->common);
    free(c);
}

void kl_free(klu_ctx *c) {
    if (!c) return;
    if (c->num) klu_free_numeric(&c->num, &c->common);
    if (c->sym) klu_free_symbolic(&c->sym, &c->common);
    free(c);
}

// ---------------------------------------------------------------- version
// part 0, 1 or 2 of the version of SuiteSparse
int suitesparse_version(int part) {
    const int version[] = {SUITESPARSE_MAIN_VERSION, SUITESPARSE_SUB_VERSION,
                           SUITESPARSE_SUBSUB_VERSION};
    return version[part];
}
