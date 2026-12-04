/*
 * GATK 4.5.0.0 LoglessPairHMM core (linear probability space).
 * Built as a shared library and called via ctypes (releases the GIL).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    MATCH_TO_MATCH = 0,
    INDEL_TO_MATCH = 1,
    MATCH_TO_INSERTION = 2,
    INSERTION_TO_INSERTION = 3,
    MATCH_TO_DELETION = 4,
    DELETION_TO_DELETION = 5,
    TRANS_LEN = 6
};

static const unsigned char BASE_N = (unsigned char)'N';

/* log10 P(read|hap). transition is row-major (read_len+1)*6; row 0 unused. */
double logless_pairhmm(
    const unsigned char *hap,
    int hap_len,
    const unsigned char *read,
    int read_len,
    const double *prior_match,
    const double *prior_mismatch,
    const double *transition,
    int hap_start_index
) {
    const double initial_condition = ldexp(1.0, 1020); /* 2^1020 */
    const double initial_condition_log10 = 1020.0 * log10(2.0);
    int padded_hap;
    int i, j, j_start;
    double initial_value;
    double *buf;
    double *match_prev, *ins_prev, *del_prev;
    double *match_cur, *ins_cur, *del_cur;
    double *tmp;
    double final_sum;
    double x_prior_m, x_prior_mm;
    double m2m, i2m, m2i, i2i, m2d, d2d;
    unsigned char x, y;
    double prior;
    const double *trow;

    if (hap_len <= 0 || read_len <= 0) {
        return -INFINITY;
    }
    if (hap_start_index < 0 || hap_start_index > hap_len) {
        return -INFINITY;
    }

    padded_hap = hap_len + 1;
    initial_value = initial_condition / (double)hap_len;

    buf = (double *)calloc((size_t)padded_hap * 6u, sizeof(double));
    if (!buf) {
        return -INFINITY;
    }
    match_prev = buf;
    ins_prev = buf + padded_hap;
    del_prev = buf + 2 * padded_hap;
    match_cur = buf + 3 * padded_hap;
    ins_cur = buf + 4 * padded_hap;
    del_cur = buf + 5 * padded_hap;

    for (j = 0; j < padded_hap; ++j) {
        del_prev[j] = initial_value;
    }

    j_start = hap_start_index + 1;

    for (i = 1; i <= read_len; ++i) {
        x = read[i - 1];
        x_prior_m = prior_match[i - 1];
        x_prior_mm = prior_mismatch[i - 1];
        trow = transition + (size_t)i * TRANS_LEN;
        m2m = trow[MATCH_TO_MATCH];
        i2m = trow[INDEL_TO_MATCH];
        m2i = trow[MATCH_TO_INSERTION];
        i2i = trow[INSERTION_TO_INSERTION];
        m2d = trow[MATCH_TO_DELETION];
        d2d = trow[DELETION_TO_DELETION];

        memset(match_cur, 0, (size_t)padded_hap * sizeof(double));
        memset(ins_cur, 0, (size_t)padded_hap * sizeof(double));
        memset(del_cur, 0, (size_t)padded_hap * sizeof(double));

        for (j = j_start; j < padded_hap; ++j) {
            y = hap[j - 1];
            prior = (x == y || x == BASE_N || y == BASE_N) ? x_prior_m : x_prior_mm;
            match_cur[j] = prior * (
                match_prev[j - 1] * m2m
                + ins_prev[j - 1] * i2m
                + del_prev[j - 1] * i2m
            );
            ins_cur[j] = match_prev[j] * m2i + ins_prev[j] * i2i;
            del_cur[j] = match_cur[j - 1] * m2d + del_cur[j - 1] * d2d;
        }

        tmp = match_prev; match_prev = match_cur; match_cur = tmp;
        tmp = ins_prev;   ins_prev = ins_cur;     ins_cur = tmp;
        tmp = del_prev;   del_prev = del_cur;     del_cur = tmp;
    }

    final_sum = 0.0;
    for (j = 1; j < padded_hap; ++j) {
        final_sum += match_prev[j] + ins_prev[j];
    }
    free(buf);

    if (!(final_sum > 0.0)) {
        return -INFINITY;
    }
    return log10(final_sum) - initial_condition_log10;
}
