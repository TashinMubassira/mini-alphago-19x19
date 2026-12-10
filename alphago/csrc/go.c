/*
 * Fast 19x19 Go engine + AlphaGo-style feature extraction.
 *
 * Exposed through ctypes (see alphago/go.py). Everything is plain C99 so it
 * builds with the system compiler (clang/gcc) with no extra dependencies.
 *
 * Rules: simple ko (positional superko is not enforced), suicide is illegal,
 * Tromp-Taylor area scoring.
 */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#define N 19
#define NN (N * N)
#define PASS NN
#define HIST 8
#define EMPTY 0
#define BLACK 1
#define WHITE 2
#define NFEAT 27
#define LADDER_MAX_DEPTH 100
#define LIBW 6 /* 6 x 64 bits >= 361 */

typedef struct {
    int8_t s[NN];
    int8_t to_play;
    int8_t passes;
    int16_t ko;
    int16_t nmoves;
    int16_t hist[HIST]; /* hist[0] = most recent move, -1 = none */
    int16_t caps[3];
} Board;

static int nbr[NN][4];
static int nnbr[NN];
static int diag[NN][4];
static int ndiag[NN];
static int tables_ready = 0;

static void init_tables(void) {
    if (tables_ready) return;
    for (int p = 0; p < NN; p++) {
        int r = p / N, c = p % N, k = 0, d = 0;
        if (r > 0) nbr[p][k++] = p - N;
        if (r < N - 1) nbr[p][k++] = p + N;
        if (c > 0) nbr[p][k++] = p - 1;
        if (c < N - 1) nbr[p][k++] = p + 1;
        nnbr[p] = k;
        for (int dr = -1; dr <= 1; dr += 2)
            for (int dc = -1; dc <= 1; dc += 2) {
                int rr = r + dr, cc = c + dc;
                if (rr >= 0 && rr < N && cc >= 0 && cc < N) diag[p][d++] = rr * N + cc;
            }
        ndiag[p] = d;
    }
    tables_ready = 1;
}

int go_board_bytes(void) { return (int)sizeof(Board); }
int go_num_features(void) { return NFEAT; }

void go_init(Board *b) {
    init_tables();
    memset(b, 0, sizeof(Board));
    b->to_play = BLACK;
    b->ko = -1;
    for (int i = 0; i < HIST; i++) b->hist[i] = -1;
}

/* ------------------------------------------------------------------ */
/* Group utilities                                                     */
/* ------------------------------------------------------------------ */

/* Flood fill group containing p. Writes stones into out (if non-null),
 * returns size. Liberty count written to *libs (distinct). If stop_at_two
 * is set, returns early once 2 liberties are known (libs then = 2). */
static int group_info(const Board *b, int p, int *out, int *libs, int stop_at_two) {
    static int stamp_s[NN], stamp_l[NN];
    static int stamp = 0;
    int stack[NN];
    int sp = 0, n = 0, nl = 0;
    int color = b->s[p];
    stamp++;
    if (stamp == 0x7fffffff) {
        memset(stamp_s, 0, sizeof(stamp_s));
        memset(stamp_l, 0, sizeof(stamp_l));
        stamp = 1;
    }
    stack[sp++] = p;
    stamp_s[p] = stamp;
    while (sp) {
        int q = stack[--sp];
        if (out) out[n] = q;
        n++;
        for (int i = 0; i < nnbr[q]; i++) {
            int r = nbr[q][i];
            int v = b->s[r];
            if (v == color) {
                if (stamp_s[r] != stamp) {
                    stamp_s[r] = stamp;
                    stack[sp++] = r;
                }
            } else if (v == EMPTY) {
                if (stamp_l[r] != stamp) {
                    stamp_l[r] = stamp;
                    nl++;
                    if (stop_at_two && nl >= 2 && !out) {
                        *libs = nl;
                        return n;
                    }
                }
            }
        }
    }
    *libs = nl;
    return n;
}

static int remove_group(Board *b, int p) {
    int stones[NN], libs;
    int n = group_info(b, p, stones, &libs, 0);
    for (int i = 0; i < n; i++) b->s[stones[i]] = EMPTY;
    return n;
}

/* Play a move for side to play. Returns 0 on success, -1 if illegal
 * (board unchanged). */
int go_play(Board *b, int m) {
    init_tables();
    int c = b->to_play, o = 3 - c;
    if (m == PASS) {
        b->passes++;
        b->ko = -1;
    } else {
        if (m < 0 || m >= NN || b->s[m] != EMPTY || m == b->ko) return -1;
        b->s[m] = (int8_t)c;
        int captured = 0, lastcap = -1;
        for (int i = 0; i < nnbr[m]; i++) {
            int q = nbr[m][i];
            if (b->s[q] == o) {
                int libs;
                group_info(b, q, NULL, &libs, 1);
                if (libs == 0) {
                    int k = remove_group(b, q);
                    captured += k;
                    if (k == 1) lastcap = q;
                }
            }
        }
        int libs, stones[NN];
        int sz = group_info(b, m, stones, &libs, 0);
        if (libs == 0) { /* suicide */
            b->s[m] = EMPTY;
            return -1;
        }
        b->caps[c] += (int16_t)captured;
        b->ko = (captured == 1 && sz == 1 && libs == 1) ? (int16_t)lastcap : -1;
        b->passes = 0;
    }
    for (int i = HIST - 1; i > 0; i--) b->hist[i] = b->hist[i - 1];
    b->hist[0] = (int16_t)m;
    b->to_play = (int8_t)o;
    b->nmoves++;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Labelled analysis of a position (groups, liberties as bitsets)       */
/* ------------------------------------------------------------------ */

typedef struct {
    int16_t gid[NN];          /* group id per point, -1 if empty */
    int ngroups;
    int16_t libs[NN];         /* liberty count per group */
    int16_t size[NN];
    int8_t color[NN];
    int16_t anchor[NN];       /* one stone of the group */
    uint64_t lb[NN][LIBW];    /* liberty bitset per group */
} Analysis;

static inline void bs_set(uint64_t *bs, int p) { bs[p >> 6] |= (1ULL << (p & 63)); }
static inline int bs_count(const uint64_t *bs) {
    int n = 0;
    for (int i = 0; i < LIBW; i++) n += __builtin_popcountll(bs[i]);
    return n;
}

static void analyse(const Board *b, Analysis *a) {
    int stack[NN];
    for (int p = 0; p < NN; p++) a->gid[p] = -1;
    a->ngroups = 0;
    for (int p = 0; p < NN; p++) {
        if (b->s[p] == EMPTY || a->gid[p] >= 0) continue;
        int g = a->ngroups++;
        int color = b->s[p], sp = 0, n = 0;
        memset(a->lb[g], 0, sizeof(a->lb[g]));
        a->color[g] = (int8_t)color;
        a->anchor[g] = (int16_t)p;
        stack[sp++] = p;
        a->gid[p] = (int16_t)g;
        while (sp) {
            int q = stack[--sp];
            n++;
            for (int i = 0; i < nnbr[q]; i++) {
                int r = nbr[q][i];
                if (b->s[r] == color && a->gid[r] < 0) {
                    a->gid[r] = (int16_t)g;
                    stack[sp++] = r;
                } else if (b->s[r] == EMPTY) {
                    bs_set(a->lb[g], r);
                }
            }
        }
        a->size[g] = (int16_t)n;
        a->libs[g] = (int16_t)bs_count(a->lb[g]);
    }
}

/* Legality using a precomputed analysis. */
static int legal_a(const Board *b, const Analysis *a, int m) {
    if (m == PASS) return 1;
    if (b->s[m] != EMPTY || m == b->ko) return 0;
    int c = b->to_play;
    for (int i = 0; i < nnbr[m]; i++) {
        int q = nbr[m][i];
        int v = b->s[q];
        if (v == EMPTY) return 1;
        int g = a->gid[q];
        if (v == c && a->libs[g] >= 2) return 1;
        if (v != c && a->libs[g] == 1) return 1;
    }
    return 0;
}

/* True if empty point m is a (probable) eye of color c: all orthogonal
 * neighbours are c, and the diagonals do not make it a false eye. */
static int is_eye(const Board *b, int m, int c) {
    if (b->s[m] != EMPTY) return 0;
    for (int i = 0; i < nnbr[m]; i++)
        if (b->s[nbr[m][i]] != c) return 0;
    int bad = 0;
    for (int i = 0; i < ndiag[m]; i++)
        if (b->s[diag[m][i]] == 3 - c) bad++;
    if (ndiag[m] < 4) return bad == 0;
    return bad <= 1;
}

/* ------------------------------------------------------------------ */
/* Ladder reader                                                        */
/* ------------------------------------------------------------------ */

static int ladder_captured_rec(Board *b, int stone, int depth);

/* Defender's group (containing `stone`) has exactly 1 liberty and the
 * defender is to move. Returns 1 if the attacker captures by ladder. */
static int ladder_captured_rec(Board *b, int stone, int depth) {
    if (depth > LADDER_MAX_DEPTH) return 0;
    int stones[NN], libs;
    int n = group_info(b, stone, stones, &libs, 0);
    if (libs != 1) return libs == 0;
    int defender = b->s[stone];
    int attacker = 3 - defender;
    /* defender may capture an adjacent attacker group in atari -> escape */
    for (int i = 0; i < n; i++) {
        int q = stones[i];
        for (int j = 0; j < nnbr[q]; j++) {
            int r = nbr[q][j];
            if (b->s[r] == attacker) {
                int al;
                group_info(b, r, NULL, &al, 1);
                if (al == 1) return 0;
            }
        }
    }
    /* find the single liberty */
    int lib = -1;
    for (int i = 0; i < n && lib < 0; i++) {
        int q = stones[i];
        for (int j = 0; j < nnbr[q]; j++)
            if (b->s[nbr[q][j]] == EMPTY) { lib = nbr[q][j]; break; }
    }
    if (lib < 0) return 1;
    Board nb = *b;
    nb.to_play = (int8_t)defender;
    if (go_play(&nb, lib) != 0) return 1;  /* cannot extend */
    int libs2;
    group_info(&nb, stone, NULL, &libs2, 0);
    if (libs2 >= 3) return 0;
    if (libs2 <= 1) return 1;
    /* exactly two liberties: attacker tries each as atari */
    int st2[NN], l2;
    int n2 = group_info(&nb, stone, st2, &l2, 0);
    int cand[2], nc = 0;
    static int mark[NN], mstamp = 0;
    mstamp++;
    for (int i = 0; i < n2 && nc < 2; i++) {
        int q = st2[i];
        for (int j = 0; j < nnbr[q] && nc < 2; j++) {
            int r = nbr[q][j];
            if (nb.s[r] == EMPTY && mark[r] != mstamp) { mark[r] = mstamp; cand[nc++] = r; }
        }
    }
    for (int k = 0; k < nc; k++) {
        Board ab = nb;
        ab.to_play = (int8_t)attacker;
        if (go_play(&ab, cand[k]) != 0) continue;
        int al;
        group_info(&ab, cand[k], NULL, &al, 0);
        if (al == 1) continue; /* attacker's stone itself in atari: skip */
        int dl;
        group_info(&ab, stone, NULL, &dl, 0);
        if (dl == 1 && ladder_captured_rec(&ab, stone, depth + 1)) return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Features                                                             */
/* ------------------------------------------------------------------ */
/*
 * Planes (all from the point of view of the side to play):
 *  0 own stones          1 opponent stones     2 empty
 *  3-6  own stones whose group has 1,2,3,>=4 liberties
 *  7-10 opp stones whose group has 1,2,3,>=4 liberties
 *  11-18 location of the last 8 moves (one plane each)
 *  19 ko point
 *  20 legal and "sensible" (does not fill own eye) moves
 *  21 moves that capture opponent stones
 *  22 self-atari moves (resulting group has 1 liberty, no capture)
 *  23 stones in atari that are captured by a ladder
 *  24 moves that start a working ladder on an opponent 2-liberty group
 *  25 constant ones (lets convolutions find the edge)
 *  26 constant: 1 if black is to play (komi asymmetry)
 */
static void features_one(const Board *b, float *f) {
    static Analysis a;
    init_tables();
    memset(f, 0, sizeof(float) * NFEAT * NN);
    analyse(b, &a);
    int c = b->to_play, o = 3 - c;
#define F(k, p) f[(k) * NN + (p)]
    for (int p = 0; p < NN; p++) {
        int v = b->s[p];
        F(25, p) = 1.0f;
        if (c == BLACK) F(26, p) = 1.0f;
        if (v == EMPTY) { F(2, p) = 1.0f; continue; }
        int g = a.gid[p];
        int l = a.libs[g];
        int li = l >= 4 ? 3 : l - 1;
        if (v == c) { F(0, p) = 1.0f; F(3 + li, p) = 1.0f; }
        else { F(1, p) = 1.0f; F(7 + li, p) = 1.0f; }
    }
    for (int i = 0; i < HIST; i++) {
        int m = b->hist[i];
        if (m >= 0 && m < NN) F(11 + i, m) = 1.0f;
    }
    if (b->ko >= 0) F(19, b->ko) = 1.0f;

    for (int m = 0; m < NN; m++) {
        if (!legal_a(b, &a, m)) continue;
        if (!is_eye(b, m, c)) F(20, m) = 1.0f;
        int captures = 0;
        uint64_t u[LIBW];
        memset(u, 0, sizeof(u));
        for (int i = 0; i < nnbr[m]; i++) {
            int q = nbr[m][i];
            int v = b->s[q];
            if (v == EMPTY) bs_set(u, q);
            else if (v == o && a.libs[a.gid[q]] == 1) captures = 1;
            else if (v == c) {
                const uint64_t *lb = a.lb[a.gid[q]];
                for (int w = 0; w < LIBW; w++) u[w] |= lb[w];
            }
        }
        if (captures) { F(21, m) = 1.0f; continue; }
        u[m >> 6] &= ~(1ULL << (m & 63));
        if (bs_count(u) == 1) F(22, m) = 1.0f;
    }

    /* ladders */
    for (int g = 0; g < a.ngroups; g++) {
        if (a.libs[g] == 1) {
            Board tb = *b;
            int st = a.anchor[g];
            if (ladder_captured_rec(&tb, st, 0)) {
                for (int p = 0; p < NN; p++)
                    if (a.gid[p] == g) F(23, p) = 1.0f;
            }
        } else if (a.libs[g] == 2 && a.color[g] == o) {
            for (int w = 0; w < LIBW; w++) {
                uint64_t bits = a.lb[g][w];
                while (bits) {
                    int bit = __builtin_ctzll(bits);
                    bits &= bits - 1;
                    int m = w * 64 + bit;
                    if (!legal_a(b, &a, m)) continue;
                    Board tb = *b;
                    if (go_play(&tb, m) != 0) continue;
                    int al;
                    group_info(&tb, m, NULL, &al, 0);
                    if (al < 2) continue; /* our ladder stone would be in atari */
                    if (ladder_captured_rec(&tb, a.anchor[g], 0)) F(24, m) = 1.0f;
                }
            }
        }
    }
#undef F
}

void go_features(const Board *b, int n, float *out) {
    for (int i = 0; i < n; i++) features_one(&b[i], out + (size_t)i * NFEAT * NN);
}

/* Legal-move mask (length NN+1, pass always legal). If sensible != 0, moves
 * that fill the player's own eye are excluded. */
void go_legal_mask(const Board *b, int n, int sensible, uint8_t *out) {
    static Analysis a;
    init_tables();
    for (int i = 0; i < n; i++) {
        const Board *bb = &b[i];
        uint8_t *o = out + (size_t)i * (NN + 1);
        analyse(bb, &a);
        for (int m = 0; m < NN; m++) {
            int ok = legal_a(bb, &a, m);
            if (ok && sensible && is_eye(bb, m, bb->to_play)) ok = 0;
            o[m] = (uint8_t)ok;
        }
        o[NN] = 1;
    }
}

/* Play moves[i] on boards[i] for i in [0,n). results[i] = 0 or -1. */
void go_play_batch(Board *b, int n, const int *moves, int *results) {
    for (int i = 0; i < n; i++) results[i] = go_play(&b[i], moves[i]);
}

/* Tromp-Taylor area score from Black's point of view (without komi). */
float go_score(const Board *b) {
    init_tables();
    int seen[NN];
    int stack[NN];
    memset(seen, 0, sizeof(seen));
    int black = 0, white = 0;
    for (int p = 0; p < NN; p++) {
        if (b->s[p] == BLACK) black++;
        else if (b->s[p] == WHITE) white++;
        else if (!seen[p]) {
            int sp = 0, n = 0, touch_b = 0, touch_w = 0;
            stack[sp++] = p;
            seen[p] = 1;
            while (sp) {
                int q = stack[--sp];
                n++;
                for (int i = 0; i < nnbr[q]; i++) {
                    int r = nbr[q][i];
                    if (b->s[r] == EMPTY) {
                        if (!seen[r]) { seen[r] = 1; stack[sp++] = r; }
                    } else if (b->s[r] == BLACK) touch_b = 1;
                    else touch_w = 1;
                }
            }
            if (touch_b && !touch_w) black += n;
            else if (touch_w && !touch_b) white += n;
        }
    }
    return (float)(black - white);
}

/* Ownership map from Tromp-Taylor counting: +1 black, -1 white, 0 dame. */
void go_ownership(const Board *b, int8_t *own) {
    init_tables();
    int seen[NN];
    int stack[NN], region[NN];
    memset(seen, 0, sizeof(seen));
    for (int p = 0; p < NN; p++) {
        if (b->s[p] == BLACK) own[p] = 1;
        else if (b->s[p] == WHITE) own[p] = -1;
        else if (!seen[p]) {
            int sp = 0, n = 0, tb = 0, tw = 0;
            stack[sp++] = p;
            seen[p] = 1;
            while (sp) {
                int q = stack[--sp];
                region[n++] = q;
                for (int i = 0; i < nnbr[q]; i++) {
                    int r = nbr[q][i];
                    if (b->s[r] == EMPTY) {
                        if (!seen[r]) { seen[r] = 1; stack[sp++] = r; }
                    } else if (b->s[r] == BLACK) tb = 1;
                    else tw = 1;
                }
            }
            int8_t v = (tb && !tw) ? 1 : (tw && !tb) ? -1 : 0;
            for (int i = 0; i < n; i++) own[region[i]] = v;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Compact position records for the supervised dataset                  */
/* ------------------------------------------------------------------ */
/*
 * Record layout (128 bytes):
 *   0..90    stones, 2 bits per point (0 empty, 1 black, 2 white)
 *   91       to_play
 *   92..93   ko (int16)
 *   94..109  hist[8] (int16)
 *   110..111 target move (int16)
 *   112      outcome from side-to-play's view: +1 win, -1 loss, 0 unknown
 *   113      flags: bit0 = value target usable (standard komi)
 *   114..115 move number (int16)
 */
#define REC 128

static void board_to_record(const Board *b, int move, int outcome, int flags, uint8_t *r) {
    memset(r, 0, REC);
    for (int p = 0; p < NN; p++) r[p >> 2] |= (uint8_t)(b->s[p] << ((p & 3) * 2));
    r[91] = (uint8_t)b->to_play;
    memcpy(r + 92, &b->ko, 2);
    memcpy(r + 94, b->hist, 16);
    int16_t mv = (int16_t)move;
    memcpy(r + 110, &mv, 2);
    r[112] = (uint8_t)(int8_t)outcome;
    r[113] = (uint8_t)flags;
    memcpy(r + 114, &b->nmoves, 2);
}

void go_record_to_board(const uint8_t *r, Board *b) {
    go_init(b);
    for (int p = 0; p < NN; p++) b->s[p] = (int8_t)((r[p >> 2] >> ((p & 3) * 2)) & 3);
    b->to_play = (int8_t)r[91];
    memcpy(&b->ko, r + 92, 2);
    memcpy(b->hist, r + 94, 16);
    memcpy(&b->nmoves, r + 114, 2);
}

/* Features + targets for a batch of records. */
void go_records_features(const uint8_t *recs, int n, float *feat, int *moves, float *outcome, float *vmask) {
    Board b;
    for (int i = 0; i < n; i++) {
        const uint8_t *r = recs + (size_t)i * REC;
        go_record_to_board(r, &b);
        features_one(&b, feat + (size_t)i * NFEAT * NN);
        int16_t mv;
        memcpy(&mv, r + 110, 2);
        moves[i] = mv;
        outcome[i] = (float)(int8_t)r[112];
        vmask[i] = (r[113] & 1) ? 1.0f : 0.0f;
    }
}

/* Replay a game, writing one record per move. winner: 1 black, 2 white,
 * 0 unknown. Returns number of records written, or -(k+1) if move k was
 * illegal. */
int go_encode_game(const int *moves, int nmoves, int winner, int flags, uint8_t *out) {
    Board b;
    go_init(&b);
    for (int k = 0; k < nmoves; k++) {
        int outcome = winner == 0 ? 0 : (winner == b.to_play ? 1 : -1);
        board_to_record(&b, moves[k], outcome, flags, out + (size_t)k * REC);
        if (go_play(&b, moves[k]) != 0) return -(k + 1);
    }
    return nmoves;
}
