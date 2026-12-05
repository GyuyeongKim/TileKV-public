/* Load generator for multi-turn sessions against an OpenAI-compatible server.
 *
 * A session is a list of user turns. Turn k is sent to /v1/chat/completions with the whole history as messages (the
 * earlier user turns and the model's own earlier answers, as a chat client holds them), so the server sees a prompt
 * whose prefix it has computed before. The next turn of a session is sent --think seconds after the last token of the
 * previous answer. Sessions start at the times of an arrivals file. Requests use temperature 0 and seed 42. max_tokens
 * of a turn comes from the sessions file, and "ignore_eos" is set so that the output has that length whatever the text
 * (--no-ignore-eos lets the model stop). --extra adds request fields verbatim, for example
 * '"chat_template_kwargs":{"enable_thinking":false}'.
 *
 * Files:
 *   --sessions F   text; a line "S <turns>" opens a session, then one line per turn: "<max_tokens>\t<user text>" with
 *                  the user text JSON-escaped, without the surrounding quotes
 *   --arrivals F   lines "<start s> <session index>" in time order
 *   --log F        one line per turn: session, turn, send, first token, end (s from the start), prompt tokens, cached
 *                  prompt tokens (the server's prompt_tokens_details.cached_tokens, -1 if it sends none), completion
 *                  tokens, HTTP status
 * A session stops early when a turn fails or when the next prompt would pass --max-prompt tokens (the server's count of
 * the last prompt plus its answer plus the bytes of the next user text / 3 as a bound; 0: no check).
 *
 * Agent sessions. A line "R <calls>" opens a session of recorded agent calls, then one line per call:
 * "<max_tokens>\t<gap s>\t<fragment>\t<recorded>". fragment is a JSON array of the messages appended before the call
 * (system and task first, then the tool output), and recorded is the assistant message that the agent produced, with
 * its tool call. Call k sends every earlier fragment and recorded message in order plus its own fragment. The model's
 * answer is read for timing and counts and then discarded, so that every system sees the same prompts (--own-answer
 * carries the model's answer instead). The next call is sent gap x --gap-scale seconds after the last token of the
 * previous answer (at most --gap-cap seconds when given). The tool schema goes in --extra.
 *
 * --think-exp draws the think time from an exponential distribution with mean --think, one fixed draw per (session,
 * turn), the same for every system and run.
 *
 * --drain-cap C ends the run C seconds after the last arrival instead of waiting for every request, so that the
 * backlog of an overloaded server does not stretch a run to hours. At the cap, every open request is closed and logged
 * with a negative status: -1 no first token yet, -3 first token received but not finished, -2 a later turn of the
 * session that was not sent. Capped turns are not failures (the exit status stays 0). scripts/score.py counts every
 * capped turn as a miss, and also gives an upper bound that counts as met those that could still have met the SLO.
 *
 * --miss-port P sends the first turn of a session to port P when the first --miss-key bytes (default 2048) of its user
 * text have not been sent before, and every other turn to --port.
 *
 * usage: loadgen --sessions F --arrivals F --log F [--think S [--think-exp]] [--host 127.0.0.1] [--port 18100]
 *        [--served-model NAME] [--max-turns N] [--max-prompt N] [--no-ignore-eos] [--no-continuous-usage]
 *        [--extra JSON_FIELDS] [--drain-cap S] [--miss-port P [--miss-key B]] [--own-answer] [--gap-scale X]
 *        [--gap-cap S] */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <math.h>
#include <errno.h>

typedef struct { int max_tokens; char *text; double gap; char *rec; } turn_t;   /* R: text = fragment array */
typedef struct { int nturns, agent; turn_t *turns; } session_t;
typedef struct { size_t n, cap; char *p; } buf_t;

static session_t *sess;
static size_t nsess;
static const char *host = "127.0.0.1", *served = "qwen3-8b", *extra = "";
static int port = 18100, max_turns = 1 << 30, ignore_eos = 1, miss_port, cont_usage = 1;
static size_t miss_key = 2048, nseen;
static uint64_t seen[1 << 16];   /* keys of the first turns sent so far (FNV-1a of their first miss_key bytes) */
static long max_prompt;
static double think_s, gap_scale = 1, gap_cap = -1;
static int think_exp;   /* --think-exp: think time exponential with mean --think, fixed per (session, turn) */

static double unif(size_t a, int b) {   /* splitmix64 of (session, turn): the same draw for every system and run */
    uint64_t z = (uint64_t)a * 0x9E3779B97F4A7C15ULL + (uint64_t)(b + 1) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31;
    return ((double)(z >> 11) + 0.5) / 9007199254740992.0;
}
static int own_answer;
static FILE *qlog;
static pthread_mutex_t log_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t t0;
static int live, nfail, ncap[4];   /* ncap[1] no first token, [2] not sent, [3] censored */
static double drain_cap = -1;
static uint64_t cap_at;   /* CLOCK_MONOTONIC ns of the cap, 0 until the last arrival is dispatched */

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static int capped(void) {
    uint64_t c = __atomic_load_n(&cap_at, __ATOMIC_ACQUIRE);
    return c && now_ns() >= c;
}
static void log_unsent(size_t idx, int from, int to) {   /* turns from..to-1 of a session, never sent (status -2) */
    double tc = (double)(__atomic_load_n(&cap_at, __ATOMIC_ACQUIRE) - t0) / 1e9;
    pthread_mutex_lock(&log_mu);
    for (int k = from; k < to; k++) { fprintf(qlog, "%zu %d %.6f -1 -1 -1 -1 0 -2\n", idx, k, tc); ncap[2]++; }
    pthread_mutex_unlock(&log_mu);
}
static void put(buf_t *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        while (b->n + n + 1 > b->cap) b->cap = b->cap ? b->cap * 2 : 4096;
        b->p = realloc(b->p, b->cap);
        if (!b->p) { perror("realloc"); exit(1); }
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void puts_(buf_t *b, const char *s) { put(b, s, strlen(s)); }
static int dial(int p) {
    int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)p);
    inet_pton(AF_INET, host, &a.sin_addr);
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }
    return fd;
}
static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}
/* the number after "key": in s (searching from the last occurrence), or dflt */
static long num_after(const char *s, const char *key, long dflt) {
    const char *k = NULL, *q = s;
    while ((q = strstr(q, key))) { k = q; q += strlen(key); }
    if (!k) return dflt;
    k = strchr(k + strlen(key), ':');
    if (!k) return dflt;
    while (*++k == ' ') {}
    return (*k >= '0' && *k <= '9') ? strtol(k, NULL, 10) : dflt;
}
/* one SSE event's data: append the delta's content (kept JSON-escaped) to the answer, read the usage counts */
static void on_event(const char *d, buf_t *ans, long *ptok, long *ctok, long *cached) {
    const char *c = strstr(d, "\"delta\"");
    if (c && (c = strstr(c, "\"content\":\""))) {
        const char *s = c + 11, *e = s;
        while (*e && *e != '"') e += (*e == '\\' && e[1]) ? 2 : 1;
        put(ans, s, (size_t)(e - s));
    }
    const char *u = strstr(d, "\"usage\"");
    if (u && !strstr(u, "\"usage\":null") && !strstr(u, "\"usage\": null")) {
        long v = num_after(u, "\"completion_tokens\"", -1);
        if (v > *ctok) *ctok = v;
        v = num_after(u, "\"prompt_tokens\"", -1);
        if (v > *ptok) *ptok = v;
        v = num_after(u, "\"cached_tokens\"", -1);
        if (v > *cached) *cached = v;
    }
}

typedef struct { size_t idx; double start; } arr_t;

static void *run_session(void *arg) {
    arr_t *a = arg;
    session_t *s = &sess[a->idx];
    buf_t msgs = {0, 0, NULL};   /* the messages array's content so far, without its brackets */
    long last_ptok = 0, last_ctok = 0;
    for (int k = 0; k < s->nturns && k < max_turns; k++) {
        turn_t *t = &s->turns[k];
        int kend = s->nturns < max_turns ? s->nturns : max_turns;
        if (capped()) { log_unsent(a->idx, k, kend); break; }
        if (max_prompt && last_ptok + last_ctok + (long)strlen(t->text) / 3 > max_prompt) break;
        if (s->agent) {   /* the fragment array's content, without its brackets */
            const char *b = strchr(t->text, '['), *e = strrchr(t->text, ']');
            if (b && e && e > b + 1) {
                if (msgs.n) puts_(&msgs, ",");
                put(&msgs, b + 1, (size_t)(e - b - 1));
            }
        } else {
            if (msgs.n) puts_(&msgs, ",");
            puts_(&msgs, "{\"role\":\"user\",\"content\":\"");
            puts_(&msgs, t->text);
            puts_(&msgs, "\"}");
        }
        buf_t body = {0, 0, NULL};
        char tmp[256];
        puts_(&body, "{\"model\":\"");
        puts_(&body, served);
        puts_(&body, "\",\"messages\":[");
        put(&body, msgs.p, msgs.n);
        snprintf(tmp, sizeof tmp, "],\"max_tokens\":%d,\"temperature\":0,\"seed\":42,\"stream\":true,"
                 "\"stream_options\":{\"include_usage\":true%s}%s",
                 t->max_tokens, cont_usage ? ",\"continuous_usage_stats\":true" : "",   /* a vLLM field */
                 ignore_eos ? ",\"ignore_eos\":true" : "");
        puts_(&body, tmp);
        if (*extra) { puts_(&body, ","); puts_(&body, extra); }
        puts_(&body, "}");
        char hdr[512];
        int hn = snprintf(hdr, sizeof hdr, "POST /v1/chat/completions HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
                          "X-Request-Id: chat%zu-%d\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", host, a->idx, k, body.n);
        int to = port;
        if (miss_port && k == 0) {   /* --miss-port: a first turn whose key is new goes to the other port */
            size_t m = strlen(t->text) < miss_key ? strlen(t->text) : miss_key, i;
            uint64_t h = 1469598103934665603ull;
            for (i = 0; i < m; i++) h = (h ^ (unsigned char)t->text[i]) * 1099511628211ull;
            pthread_mutex_lock(&log_mu);
            for (i = 0; i < nseen && seen[i] != h; i++) {}
            if (i == nseen && nseen < sizeof seen / sizeof seen[0]) { seen[nseen++] = h; to = miss_port; }
            pthread_mutex_unlock(&log_mu);
        }
        double ts = (double)(now_ns() - t0) / 1e9, tf = -1;
        long ptok = -1, ctok = 0, cached = -1;
        int status = 0, fd = dial(to), cap_st = 0;
        if (fd >= 0 && drain_cap >= 0) {   /* wake every 200 ms to check the cap */
            struct timeval tv = {0, 200000};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        }
        buf_t ans = {0, 0, NULL}, raw = {0, 0, NULL};
        put(&ans, "", 0);
        if (fd >= 0 && !send_all(fd, hdr, (size_t)hn) && !send_all(fd, body.p, body.n)) {
            char rb[65536];
            ssize_t r;
            size_t done = 0;   /* bytes of raw already split into events */
            int hdr_done = 0;
            for (;;) {
                r = recv(fd, rb, sizeof rb, 0);
                if (r <= 0) {
                    if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) && drain_cap >= 0) {
                        if (capped()) { cap_st = tf < 0 ? -1 : -3; break; }
                        continue;
                    }
                    break;
                }
                put(&raw, rb, (size_t)r);
                if (!hdr_done) {
                    char *e = strstr(raw.p, "\r\n\r\n");
                    if (!e) continue;
                    sscanf(raw.p, "HTTP/%*s %d", &status);
                    done = (size_t)(e - raw.p) + 4;
                    hdr_done = 1;
                }
                /* events end with a blank line; chunked-transfer size lines fall between events and are skipped by
                   the search for "data: " */
                for (;;) {
                    char *d = strstr(raw.p + done, "data: ");
                    if (!d) break;
                    char *e = strstr(d, "\n\n");
                    if (!e) e = strstr(d, "\r\n\r\n");
                    if (!e) break;
                    char save = *e;
                    *e = 0;
                    long before = ctok;
                    on_event(d + 6, &ans, &ptok, &ctok, &cached);
                    if (tf < 0 && (ctok > before || ans.n)) tf = (double)(now_ns() - t0) / 1e9;
                    *e = save;
                    done = (size_t)(e - raw.p) + 2;
                }
                if (drain_cap >= 0 && capped()) { cap_st = tf < 0 ? -1 : -3; break; }
            }
        }
        if (fd >= 0) close(fd);
        double te = (double)(now_ns() - t0) / 1e9;
        if (cap_st) status = cap_st;
        int ok = status == 200 && ctok >= 1;
        pthread_mutex_lock(&log_mu);
        fprintf(qlog, "%zu %d %.6f %.6f %.6f %ld %ld %ld %d\n", a->idx, k, ts, tf, te, ptok, cached, ctok, status);
        if (cap_st) ncap[-cap_st]++;
        else if (!ok) nfail++;
        pthread_mutex_unlock(&log_mu);
        free(body.p);
        free(raw.p);
        if (cap_st) { free(ans.p); log_unsent(a->idx, k + 1, kend); break; }
        if (!ok) { free(ans.p); break; }
        if (s->agent && !own_answer) {
            puts_(&msgs, ",");
            puts_(&msgs, t->rec);
        } else {
            puts_(&msgs, ",{\"role\":\"assistant\",\"content\":\"");
            put(&msgs, ans.p, ans.n);
            puts_(&msgs, "\"}");
        }
        free(ans.p);
        last_ptok = ptok;
        last_ctok = ctok;
        double w = think_exp ? -think_s * log(unif(a->idx, k)) : think_s;
        if (s->agent && k + 1 < s->nturns) {
            w = s->turns[k + 1].gap * gap_scale;
            if (gap_cap >= 0 && w > gap_cap) w = gap_cap;
        }
        if (k + 1 < s->nturns && k + 1 < max_turns && w > 0) {
            if (drain_cap < 0) {
                struct timespec d = {(time_t)w, (long)((w - (double)(time_t)w) * 1e9)};
                nanosleep(&d, NULL);
            } else {   /* sleep in steps of at most 1 s so that a session in its think time stops at the cap */
                while (w > 0 && !capped()) {
                    double x = w < 1 ? w : 1;
                    struct timespec d = {(time_t)x, (long)((x - (double)(time_t)x) * 1e9)};
                    nanosleep(&d, NULL);
                    w -= x;
                }
            }
        }
    }
    free(msgs.p);
    free(a);
    __atomic_sub_fetch(&live, 1, __ATOMIC_RELEASE);
    return NULL;
}

static const char *arg_s(int argc, char **argv, const char *k, const char *d) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static int has(int argc, char **argv, const char *k) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], k)) return 1;
    return 0;
}

int main(int argc, char **argv) {
    const char *sf = arg_s(argc, argv, "--sessions", NULL), *af = arg_s(argc, argv, "--arrivals", NULL), *lf = arg_s(argc, argv, "--log", NULL);
    host = arg_s(argc, argv, "--host", host);
    port = atoi(arg_s(argc, argv, "--port", "18100"));
    served = arg_s(argc, argv, "--served-model", served);
    think_s = atof(arg_s(argc, argv, "--think", "0"));
    max_turns = atoi(arg_s(argc, argv, "--max-turns", "1073741824"));
    max_prompt = atol(arg_s(argc, argv, "--max-prompt", "0"));
    extra = arg_s(argc, argv, "--extra", "");
    miss_port = atoi(arg_s(argc, argv, "--miss-port", "0"));
    miss_key = (size_t)atol(arg_s(argc, argv, "--miss-key", "2048"));
    ignore_eos = !has(argc, argv, "--no-ignore-eos");
    cont_usage = !has(argc, argv, "--no-continuous-usage");   /* usage in the final chunk only */
    own_answer = has(argc, argv, "--own-answer");
    gap_scale = atof(arg_s(argc, argv, "--gap-scale", "1"));
    gap_cap = atof(arg_s(argc, argv, "--gap-cap", "-1"));
    think_exp = has(argc, argv, "--think-exp");
    drain_cap = atof(arg_s(argc, argv, "--drain-cap", "-1"));
    if (!sf || !af || !lf) { fprintf(stderr, "usage: see the header of scripts/loadgen.c\n"); return 1; }
    FILE *f = fopen(sf, "r");
    if (!f) { perror(sf); return 1; }
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    session_t *cur = NULL;
    int left = 0;
    while ((n = getline(&line, &cap, f)) > 0) {
        if (line[n - 1] == '\n') line[--n] = 0;
        if (left == 0) {
            int nt, ag = line[0] == 'R';
            if (sscanf(line + 1, " %d", &nt) != 1 || nt < 1 || (line[0] != 'S' && line[0] != 'R')) { fprintf(stderr, "%s: expected \"S <turns>\" or \"R <calls>\", got: %.40s\n", sf, line); return 1; }
            sess = realloc(sess, (nsess + 1) * sizeof *sess);
            cur = &sess[nsess++];
            cur->nturns = nt;
            cur->agent = ag;
            cur->turns = calloc((size_t)nt, sizeof(turn_t));
            left = nt;
        } else {
            char *tab = strchr(line, '\t');
            if (!tab) { fprintf(stderr, "%s: a turn line without a tab\n", sf); return 1; }
            turn_t *t = &cur->turns[cur->nturns - left];
            t->max_tokens = atoi(line);
            if (cur->agent) {   /* max_tokens \t gap \t fragment \t recorded */
                char *t2 = strchr(tab + 1, '\t'), *t3 = t2 ? strchr(t2 + 1, '\t') : NULL;
                if (!t3) { fprintf(stderr, "%s: an R line without four tab-separated fields\n", sf); return 1; }
                t->gap = atof(tab + 1);
                *t3 = 0;
                t->text = strdup(t2 + 1);
                t->rec = strdup(t3 + 1);
            } else
                t->text = strdup(tab + 1);
            if (t->max_tokens < 1) { fprintf(stderr, "%s: max_tokens %d\n", sf, t->max_tokens); return 1; }
            left--;
        }
    }
    fclose(f);
    if (left) { fprintf(stderr, "%s: the last session is short of %d turns\n", sf, left); return 1; }
    f = fopen(af, "r");
    if (!f) { perror(af); return 1; }
    if (!(qlog = fopen(lf, "w"))) { perror(lf); return 1; }
    setvbuf(qlog, NULL, _IOLBF, 0);
    t0 = now_ns();
    fprintf(qlog, "# t0_ns %llu (CLOCK_MONOTONIC); session turn send first end prompt_tokens cached_tokens completion_tokens status\n", (unsigned long long)t0);
    if (drain_cap >= 0) fprintf(qlog, "# drain_cap %.3f s after the last arrival; status -1 no first token by the cap, -2 not sent, -3 censored\n", drain_cap);
    size_t started = 0;
    double at;
    size_t idx;
    while ((n = getline(&line, &cap, f)) > 0) {
        if (line[0] == '#' || sscanf(line, "%lf %zu", &at, &idx) != 2) continue;
        if (idx >= nsess) { fprintf(stderr, "%s: session %zu past %zu\n", af, idx, nsess); return 1; }
        uint64_t due = t0 + (uint64_t)(at * 1e9), now = now_ns();
        if (due > now) { struct timespec d = {(time_t)((due - now) / 1000000000ull), (long)((due - now) % 1000000000ull)}; nanosleep(&d, NULL); }
        arr_t *a = malloc(sizeof *a);
        a->idx = idx;
        a->start = at;
        __atomic_add_fetch(&live, 1, __ATOMIC_RELEASE);
        pthread_t th;
        pthread_attr_t pa;
        pthread_attr_init(&pa);
        pthread_attr_setdetachstate(&pa, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&pa, 1 << 20);
        if (pthread_create(&th, &pa, run_session, a)) { perror("pthread_create"); return 1; }
        pthread_attr_destroy(&pa);
        started++;
    }
    fclose(f);
    if (drain_cap >= 0) {
        uint64_t c = now_ns() + (uint64_t)(drain_cap * 1e9);   /* the last arrival was dispatched just now */
        __atomic_store_n(&cap_at, c, __ATOMIC_RELEASE);
        pthread_mutex_lock(&log_mu);
        fprintf(qlog, "# cap_at %.6f s\n", (double)(c - t0) / 1e9);
        pthread_mutex_unlock(&log_mu);
    }
    while (__atomic_load_n(&live, __ATOMIC_ACQUIRE) > 0) usleep(100000);
    fclose(qlog);
    fprintf(stderr, "sessions started: %zu, turns failed: %d, capped: no first token %d, censored %d, not sent %d\n", started, nfail,
            ncap[1], ncap[3], ncap[2]);
    return nfail ? 2 : 0;
}
