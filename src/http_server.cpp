// ============================================================================
// mimo-pro-http — Native C++20 Bare-Metal Dual-Mac HTTP/1.1 + SSE Server
// for MiMo-V2.6-Pro-MOPD (TP=2 over 4-Rail TB5 RDMA + 5L Rank-0 DFlash)
// Zero Python / Zero GIL / Zero ctypes on the decode & SSE hot path;
// O(1) Native ByteLevel BPE Detokenizer; Parallel Cold Start; c1..c8 Continuous
// Batching; QOS_CLASS_USER_INTERACTIVE GPU Worker; Emit-Before-Save TTFT.
// Supports OpenAI /v1/chat/completions (incl. thinking + <tool_call>),
// OpenAI /v1/completions, Anthropic /v1/messages, /v1/models, /health, /stats.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace mimo;

static constexpr int32_t THINK_START_ID = 151667;
static constexpr int32_t THINK_END_ID   = 151668;

static inline bool is_eos_id(int32_t t) {
    return t == 151643 || t == 151645 || t == 151672;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool looks_like_json_literal(const std::string& v) {
    if (v.empty()) return false;
    if (v == "true" || v == "false" || v == "null") return true;
    if ((v.front() == '{' && v.back() == '}') ||
        (v.front() == '[' && v.back() == ']') ||
        (v.front() == '"' && v.back() == '"' && v.size() >= 2)) {
        return true;
    }
    // Check finite JSON number
    char* endp = nullptr;
    (void)std::strtod(v.c_str(), &endp);
    if (endp == v.c_str() + v.size() && (std::isdigit((unsigned char)v[0]) || v[0] == '-')) {
        return true;
    }
    return false;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Parse MiMo-V2.6 <tool_call><function=name><parameter=k>v</parameter></function></tool_call> blocks
static void parse_mimo_tool_calls(const std::string& text,
                                  std::string& cleaned_out,
                                  std::vector<ParsedToolCall>& calls_out) {
    calls_out.clear();
    if (text.find("<tool_call>") == std::string::npos) {
        cleaned_out = text;
        return;
    }
    cleaned_out.clear();
    size_t pos = 0;
    while (pos < text.size()) {
        size_t tc_start = text.find("<tool_call>", pos);
        if (tc_start == std::string::npos) {
            cleaned_out.append(text, pos, std::string::npos);
            break;
        }
        size_t tc_end = text.find("</tool_call>", tc_start + 11);
        if (tc_end == std::string::npos) {
            cleaned_out.append(text, pos, std::string::npos);
            break;
        }
        cleaned_out.append(text, pos, tc_start - pos);
        std::string blk = text.substr(tc_start + 11, tc_end - (tc_start + 11));
        size_t fn_pos = blk.find("<function=");
        size_t fn_end = blk.find("</function>");
        if (fn_pos != std::string::npos && fn_end != std::string::npos && fn_end > fn_pos) {
            size_t fn_gt = blk.find('>', fn_pos + 10);
            if (fn_gt != std::string::npos && fn_gt < fn_end) {
                std::string fn_name = trim_ws(blk.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
                std::string body = blk.substr(fn_gt + 1, fn_end - (fn_gt + 1));
                std::string args = "{";
                bool first_arg = true;
                size_t p = 0;
                while (p < body.size()) {
                    size_t ps = body.find("<parameter=", p);
                    if (ps == std::string::npos) break;
                    size_t pgt = body.find('>', ps + 11);
                    if (pgt == std::string::npos) break;
                    size_t pe = body.find("</parameter>", pgt + 1);
                    if (pe == std::string::npos) break;
                    std::string k = trim_ws(body.substr(ps + 11, pgt - (ps + 11)));
                    std::string v = trim_ws(body.substr(pgt + 1, pe - (pgt + 1)));
                    if (!k.empty()) {
                        if (!first_arg) args.push_back(',');
                        first_arg = false;
                        args.push_back('"');
                        args.append(json_escape(k));
                        args.append("\":");
                        if (looks_like_json_literal(v)) {
                            args.append(v);
                        } else {
                            args.push_back('"');
                            args.append(json_escape(v));
                            args.push_back('"');
                        }
                    }
                    p = pe + 12;
                }
                args.push_back('}');
                if (!fn_name.empty()) {
                    calls_out.push_back({gen_hex_id("call_", 16), std::move(fn_name), std::move(args)});
                }
            }
        }
        pos = tc_end + 12;
    }
    if (!calls_out.empty()) {
        cleaned_out = trim_ws(cleaned_out);
    } else {
        cleaned_out = text;
    }
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = false;
    bool stream = false;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::string req_model;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[512];
        bool ready = false;
        while (fgets(buf, sizeof(buf), from_fp_)) {
            if (strncmp(buf, "READY", 5) == 0) { ready = true; break; }
        }
        if (!ready) {
            fprintf(stderr, "[http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 48);
        bool injected = false;
        std::string ep_field = std::string("\"_endpoint\":\"") + endpoint + "\",";
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append(ep_field);
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("in_thinking")) != std::string::npos) res.in_thinking = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            BpeDetokenizer::parse_json_string(resp, p, res.req_model);
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Request / Event Queue between HTTP Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[32] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool in_thinking = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    int slot_id = 0;
    std::shared_ptr<GenRequest> req;
    int32_t anchor_tok = 0;
    uint64_t rng = 42;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

class NativeEngineWorker {
public:
    MimoEngine* eng = nullptr;
    uint32_t max_slots = 16;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<int> in_flight_tok{0};
    std::atomic<bool> stop_flag{false};

    struct TokGuard {
        NativeEngineWorker* w = nullptr;
        explicit TokGuard(NativeEngineWorker* wk) : w(wk) {
            if (w) w->in_flight_tok.fetch_add(1, std::memory_order_acq_rel);
        }
        ~TokGuard() {
            if (w && w->in_flight_tok.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                w->pend_cv.notify_one();
            }
        }
    };

    std::map<int, ActiveSlot> active;
    std::vector<int> free_slots;
    std::thread worker_thread;

    // Atomic snapshots for lock-free /health & /stats
    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0};

    void start(MimoEngine* e, uint32_t slots) {
        eng = e;
        max_slots = std::min<uint32_t>(slots, MimoEngine::MAX_SLOTS);
        free_slots.clear();
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back((int)i);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        const auto& st = eng->dflash_stats();
        st_cycles.store(st.cycles, std::memory_order_relaxed);
        st_proposed.store(st.proposed, std::memory_order_relaxed);
        st_accepted.store(st.accepted, std::memory_order_relaxed);
        st_emitted.store(st.emitted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const int32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_eos_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            std::vector<std::shared_ptr<GenRequest>> batch;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty() && pending.empty()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !pending.empty() || stop_flag.load();
                    });
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;
                // Move 37 Zero-Penalty TokGuard: c1 waits 0.00ms (in_flight_tok==0);
                // simultaneous c4/c8/c16 bursts wait ONLY until concurrent tokenizers finish (max 25ms)!
                if (in_flight_tok.load(std::memory_order_acquire) > 0 && pending.size() < free_slots.size()) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
                    pend_cv.wait_until(lk, deadline, [&]() {
                        return (in_flight_tok.load(std::memory_order_acquire) == 0) ||
                               pending.size() >= free_slots.size() || stop_flag.load();
                    });
                }
                if (stop_flag.load()) return;
                while (!pending.empty() && batch.size() < free_slots.size()) {
                    auto r = pending.front();
                    pending.pop_front();
                    if (!r->cancelled.load(std::memory_order_relaxed)) batch.push_back(std::move(r));
                }
            }
            if (batch.empty()) break;

            // Partition into batchable cold prompts (len<=512, no prefix cache hit) vs solo cached/long prompts
            std::vector<std::shared_ptr<GenRequest>> cold_q, solo_q;
            for (auto& req : batch) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                if (plen == 0 || plen + 1u >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    req->push_event(done);
                    continue;
                }
                if (plen <= 512u && !eng->has_prefix_match(req->prompt_ids)) cold_q.push_back(req);
                else solo_q.push_back(req);
            }

            // 1. Move 37 Multi-Slot Batched Cold Prefill (ONE 70L TP=2 weight pass for up to sum<=1024 tokens!)
            size_t ci = 0;
            while (ci < cold_q.size()) {
                size_t cj = ci;
                uint32_t sum_toks = 0u;
                const uint32_t lim_toks = eng->dflash_enabled() ? MimoEngine::DFLASH_RING : MimoEngine::PREFILL_CHUNK;
                while (cj < cold_q.size() && (cj - ci) < free_slots.size()) {
                    uint32_t pl = (uint32_t)cold_q[cj]->prompt_ids.size();
                    if (cj > ci && sum_toks + pl > lim_toks) break;
                    sum_toks += pl;
                    ++cj;
                }
                size_t cnt = cj - ci;
                if (cnt >= 2) {
                    int32_t sids[MimoEngine::MAX_SLOTS];
                    float temps[MimoEngine::MAX_SLOTS];
                    int32_t top_ks[MimoEngine::MAX_SLOTS];
                    float top_ps[MimoEngine::MAX_SLOTS];
                    uint64_t rngs[MimoEngine::MAX_SLOTS];
                    int32_t first_toks[MimoEngine::MAX_SLOTS];
                    std::vector<const std::vector<int32_t>*> ptrs;
                    ptrs.reserve(cnt);
                    for (size_t k = 0; k < cnt; ++k) {
                        int sid = free_slots.front();
                        free_slots.erase(free_slots.begin());
                        sids[k] = sid;
                        auto& r = cold_q[ci + k];
                        ptrs.push_back(&r->prompt_ids);
                        temps[k] = r->temperature;
                        top_ks[k] = r->top_k;
                        top_ps[k] = r->top_p;
                        rngs[k] = r->seed;
                    }
                    double pf_ms = 0.0;
                    if (eng->prefill_batch_cold(sids, ptrs, eng->dflash_enabled(),
                                                temps, top_ks, top_ps, rngs, first_toks, &pf_ms)) {
                        for (size_t k = 0; k < cnt; ++k) {
                            auto& r = cold_q[ci + k];
                            ActiveSlot sl;
                            sl.slot_id = sids[k];
                            sl.req = r;
                            sl.anchor_tok = first_toks[k];
                            sl.rng = rngs[k];
                            sl.prompt_tokens = (uint32_t)r->prompt_ids.size();
                            sl.cached_tokens = 0u;
                            sl.gen_tokens = 0u;
                            bool done_now = handle_tokens(sl, &first_toks[k], 1);
                            if (sl.prompt_tokens >= 256u) eng->commit_pending_prefix_snapshot(sids[k]);
                            if (done_now) {
                                eng->reset_slot(sids[k]);
                                free_slots.push_back(sids[k]);
                            } else {
                                active[sids[k]] = std::move(sl);
                            }
                        }
                        sync_stats();
                    } else {
                        for (size_t k = 0; k < cnt; ++k) {
                            free_slots.push_back(sids[k]);
                            solo_q.push_back(cold_q[ci + k]);
                        }
                    }
                } else {
                    solo_q.push_back(cold_q[ci]);
                }
                ci = cj;
            }

            // 2. Solo cached / long prefill
            for (auto& req : solo_q) {
                if (free_slots.empty()) break;
                int sid = free_slots.front();
                free_slots.erase(free_slots.begin());
                uint32_t cached = 0;
                double pf_ms = 0.0;
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                uint64_t rng = req->seed;
                int32_t first_tok = eng->prefill_slot_cached(
                    sid, req->prompt_ids, eng->dflash_enabled(),
                    req->temperature, req->top_k, req->top_p, rng, &cached, &pf_ms);

                ActiveSlot sl;
                sl.slot_id = sid;
                sl.req = req;
                sl.anchor_tok = first_tok;
                sl.rng = rng;
                sl.prompt_tokens = plen;
                sl.cached_tokens = cached;
                sl.gen_tokens = 0;

                // Emit first token to SSE stream BEFORE committing deferred prefix snapshot (0ms TTFT penalty!)
                bool done_now = handle_tokens(sl, &first_tok, 1);
                if (plen >= 256u) eng->commit_pending_prefix_snapshot(sid);
                sync_stats();
                if (done_now) {
                    eng->reset_slot(sid);
                    free_slots.push_back(sid);
                } else {
                    active[sid] = std::move(sl);
                }
            }
        }
    }

    void run() {
        mm_set_qos_interactive();
        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            // Reap cancelled streams immediately
            std::vector<int> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (int sid : drop) {
                eng->reset_slot(sid);
                active.erase(sid);
                free_slots.push_back(sid);
            }
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                int sid = it->first;
                ActiveSlot& sl = it->second;
                int rem = sl.req->max_tokens - (int)sl.gen_tokens;
                if (eng->seq_len(sid) + 1u >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = sl.gen_tokens;
                    done.finish_length = true;
                    sl.req->push_event(done);
                    eng->reset_slot(sid);
                    active.erase(sid);
                    free_slots.push_back(sid);
                    continue;
                }
                int32_t out_buf[32];
                int n_em = 0;
                if (eng->dflash_enabled() && rem >= 2 && (eng->seq_len(sid) + 34u < eng->max_ctx())) {
                    std::vector<int32_t> em;
                    em.reserve(32);
                    sl.anchor_tok = eng->dflash_step_slot(
                        sid, sl.anchor_tok, sl.req->temperature, sl.req->top_k, sl.req->top_p, sl.rng, em);
                    n_em = std::min<int>((int)em.size(), 32);
                    for (int i = 0; i < n_em; ++i) out_buf[i] = em[i];
                } else {
                    int32_t nxt = 0;
                    bool want_stoch = (sl.req->temperature > 0.0f);
                    eng->forward_batch_decode(&sid, &sl.anchor_tok, 1u, &nxt, want_stoch, sl.req->temperature);
                    if (want_stoch) {
                        auto dist = eng->build_target_dist(0u, sl.req->temperature, sl.req->top_k, sl.req->top_p);
                        nxt = MimoEngine::sample_dist(dist, sl.rng);
                    }
                    sl.anchor_tok = nxt;
                    out_buf[0] = nxt;
                    n_em = 1;
                }
                sync_stats();
                if (n_em <= 0 || handle_tokens(sl, out_buf, n_em)) {
                    eng->reset_slot(sid);
                    active.erase(sid);
                    free_slots.push_back(sid);
                }
            } else {
                int32_t sids[MimoEngine::MAX_SLOTS];
                int32_t anchors[MimoEngine::MAX_SLOTS];
                float temps[MimoEngine::MAX_SLOTS];
                int32_t top_ks[MimoEngine::MAX_SLOTS];
                float top_ps[MimoEngine::MAX_SLOTS];
                uint64_t rngs[MimoEngine::MAX_SLOTS];
                uint32_t n_act = 0;
                bool can_df = eng->dflash_enabled();
                bool any_stoch = false;
                float max_t = 0.0f;
                for (auto& kv : active) {
                    if (n_act < max_slots) {
                        int s = kv.first;
                        ActiveSlot& sl = kv.second;
                        if (eng->seq_len(s) + 10u >= eng->max_ctx()) can_df = false;
                        sids[n_act] = s;
                        anchors[n_act] = sl.anchor_tok;
                        temps[n_act] = sl.req->temperature;
                        top_ks[n_act] = sl.req->top_k;
                        top_ps[n_act] = sl.req->top_p;
                        rngs[n_act] = sl.rng;
                        if (temps[n_act] > 0.0f) { any_stoch = true; if (temps[n_act] > max_t) max_t = temps[n_act]; }
                        ++n_act;
                    }
                }
                int32_t out_all[MimoEngine::MAX_SLOTS * 8] = {};
                int32_t cnts[MimoEngine::MAX_SLOTS] = {};
                int32_t new_a[MimoEngine::MAX_SLOTS] = {};
                if (can_df) {
                    eng->dflash_batch_step_k(sids, anchors, temps, top_ks, top_ps, rngs, n_act, out_all, cnts, new_a);
                } else {
                    int32_t nxt[MimoEngine::MAX_SLOTS] = {};
                    eng->forward_batch_decode(sids, anchors, n_act, nxt, any_stoch, max_t);
                    for (uint32_t i = 0; i < n_act; ++i) {
                        int32_t t = nxt[i];
                        if (temps[i] > 0.0f) {
                            auto dist = eng->build_target_dist(i, temps[i], top_ks[i], top_ps[i]);
                            t = MimoEngine::sample_dist(dist, rngs[i]);
                        }
                        out_all[i * 8] = t;
                        cnts[i] = 1;
                        new_a[i] = t;
                    }
                }
                sync_stats();
                for (uint32_t i = 0; i < n_act; ++i) {
                    int sid = sids[i];
                    auto& sl = active[sid];
                    sl.anchor_tok = new_a[i];
                    sl.rng = rngs[i];
                    if (handle_tokens(sl, &out_all[i * 8], cnts[i])) {
                        eng->reset_slot(sid);
                        active.erase(sid);
                        free_slots.push_back(sid);
                    }
                }
            }
        }
    }
};

// ============================================================================
// Minimal High-Performance HTTP/1.1 + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    MimoEngine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::string model_name = "mimo-v2.6-pro";
    std::string model_dir;
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[8192];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    uint64_t cyc = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prp = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t em  = sc->worker->st_emitted.load(std::memory_order_relaxed);
    double acc_pct = prp ? (100.0 * (double)acc / (double)prp) : 0.0;
    double mean_em = cyc ? ((double)em / (double)cyc) : 0.0;
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"engine\":\"mimo-pro-metal-cpp\",\"model\":\"%s\","
        "\"dflash\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
        "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
        json_escape(sc->model_name).c_str(),
        (unsigned long long)cyc, (unsigned long long)prp,
        (unsigned long long)acc, (unsigned long long)em,
        mean_em, acc_pct);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    std::string out = "{\"object\":\"list\",\"data\":[{\"id\":\"";
    out.append(json_escape(sc->model_name))
       .append("\",\"object\":\"model\",\"created\":")
       .append(std::to_string(now))
       .append(",\"owned_by\":\"mimo-pro-metal\"},{\"id\":\"")
       .append(json_escape(sc->model_dir))
       .append("\",\"object\":\"model\",\"created\":")
       .append(std::to_string(now))
       .append(",\"owned_by\":\"mimo-pro-metal\"}]}");
    return out;
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    std::shared_ptr<GenRequest> greq;
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "openai");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        sc->worker->submit(greq);
    }

    std::string req_id = gen_hex_id("chatcmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    bool in_think = greq->in_thinking;
    StreamDetok detok;
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = in_think;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == THINK_END_ID && in_think) {
                        std::string tail = detok.flush();
                        if (!tail.empty()) cur_delta.append(tail);
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        cur_is_reason = false;
                        continue;
                    }
                    if (tid == THINK_START_ID) {
                        if (!in_think) {
                            std::string tail = detok.flush();
                            if (!tail.empty()) cur_delta.append(tail);
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            cur_is_reason = true;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) {
                    finish_reason = "stop";
                    break;
                }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"" +
                        std::string(in_think ? "reasoning_content" : "content") + "\":\"" + json_escape(tail) +
                        "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, f)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming OpenAI Chat (with MiMo <tool_call> parsing)
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == THINK_END_ID && in_think) {
                    reasoning_acc.append(detok.flush());
                    detok.clear();
                    in_think = false;
                    continue;
                }
                if (tid == THINK_START_ID) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }

    std::string cleaned_content;
    std::vector<ParsedToolCall> tool_calls;
    parse_mimo_tool_calls(content_acc, cleaned_content, tool_calls);
    if (!tool_calls.empty()) finish_reason = "tool_calls";

    std::string body;
    body.reserve(cleaned_content.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (cleaned_content.empty() && !tool_calls.empty()) {
        body.append("null");
    } else {
        body.append("\"").append(json_escape(cleaned_content)).append("\"");
    }
    if (!tool_calls.empty()) {
        body.append(",\"tool_calls\":[");
        for (size_t i = 0; i < tool_calls.size(); ++i) {
            if (i > 0) body.push_back(',');
            body.append("{\"id\":\"").append(tool_calls[i].id)
                .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
                .append(json_escape(tool_calls[i].name))
                .append("\",\"arguments\":\"")
                .append(json_escape(tool_calls[i].arguments_json))
                .append("\"}}");
        }
        body.push_back(']');
    }
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    std::shared_ptr<GenRequest> greq;
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = false;
        greq->stop_strings = std::move(pp.stop_strings);
        sc->worker->submit(greq);
    }

    std::string req_id = gen_hex_id("cmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    StreamDetok detok;
    std::string tail_buf;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            tail_buf.append(d);
                            if (tail_buf.size() > 256) tail_buf.erase(0, tail_buf.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (tail_buf.size() >= st.size() &&
                                    tail_buf.compare(tail_buf.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string chunk = "data: {\"id\":\"" + req_id +
                        "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"text\":\"" + json_escape(delta) +
                        "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, chunk)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string chunk = "data: {\"id\":\"" + req_id +
                        "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"text\":\"" + json_escape(tail) +
                        "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, chunk)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming /v1/completions
    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 384);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"text\":\"").append(json_escape(text_acc))
        .append("\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    std::shared_ptr<GenRequest> greq;
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        sc->worker->submit(greq);
    }

    std::string msg_id = gen_hex_id("msg_", 20);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    bool in_think = greq->in_thinking;
    StreamDetok detok;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string(pt) + ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0 = thinking, 1 = text
        std::string content_tail;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == THINK_END_ID && in_think) {
                        cur_delta.append(detok.flush());
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        delta_btype = 1;
                        continue;
                    }
                    if (tid == THINK_START_ID) {
                        if (!in_think) {
                            cur_delta.append(detok.flush());
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            delta_btype = 0;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming Anthropic
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == THINK_END_ID && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == THINK_START_ID) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    auto get_env2 = [](const char* a, const char* b, const char* def) -> std::string {
        if (const char* v = std::getenv(a); v && v[0]) return v;
        if (const char* v = std::getenv(b); v && v[0]) return v;
        return def;
    };

    std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    std::string def_model = home + "/models/xiaomi/MiMo-V2.6-Pro-MOPD";
    if (access(def_model.c_str(), R_OK) != 0) def_model = home + "/models/MiMo-V2.6-Pro-MOPD";

    std::string model_dir  = get_env2("MODEL_DIR", "MIMO_PRO_MODEL_DIR", def_model.c_str());
    std::string model_name = get_env2("MODEL_NAME", "MIMO_PRO_MODEL_NAME", "mimo-v2.6-pro");
    std::string host       = get_env2("HOST", "MIMO_PRO_HOST", "0.0.0.0");
    int port               = std::atoi(get_env2("PORT", "MIMO_PRO_PORT", "8124").c_str());
    uint32_t max_ctx       = (uint32_t)std::atoi(get_env2("MAX_CTX", "MIMO_PRO_MAX_CTX", "32768").c_str());
    uint32_t slots         = (uint32_t)std::atoi(get_env2("SLOTS", "MIMO_PRO_SLOTS", "16").c_str());
    bool load_dflash       = (std::atoi(get_env2("MIMO_NO_DFLASH", "NO_DFLASH", "0").c_str()) == 0);
    std::string peer_ip    = get_env2("RANK0_IP", "MIMO_PRO_PEER_IP", "192.168.0.1");
    uint16_t rdma_port     = (uint16_t)std::atoi(get_env2("RDMA_PORT", "MIMO_PRO_RDMA_PORT", "52564").c_str());
    std::string dev0       = get_env2("RDMA_DEV0", "MIMO_PRO_DEV0", "rdma_en13");
    std::string dev1       = get_env2("RDMA_DEV1", "MIMO_PRO_DEV1", "rdma_en4");
    std::string dev2       = get_env2("RDMA_DEV2", "MIMO_PRO_DEV2", "rdma_en3");
    std::string dev3       = get_env2("RDMA_DEV3", "MIMO_PRO_DEV3", "rdma_en2");
    std::string metallib;
    std::string repo_dir   = ".";
    std::string py_bin;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)std::atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)std::atoi(next().c_str());
        else if (a == "--no-dflash") load_dflash = false;
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--python") py_bin = next();
        else if (a == "--peer-ip") peer_ip = next();
        else if (a == "--rdma-port") rdma_port = (uint16_t)std::atoi(next().c_str());
        else if (a == "--dev0") dev0 = next();
        else if (a == "--dev1") dev1 = next();
        else if (a == "--dev2") dev2 = next();
        else if (a == "--dev3") dev3 = next();
    }

    if (metallib.empty()) metallib = repo_dir + "/build/mimo_pro.metallib";
    if (py_bin.empty()) py_bin = repo_dir + "/.venv/bin/python";
    slots = std::clamp<uint32_t>(slots, 1u, MimoEngine::MAX_SLOTS);

    auto t0 = std::chrono::steady_clock::now();

    // Parallel cold start: load BpeDetokenizer + boot tokenizer_helper.py CONCURRENTLY with RDMA + GPU weight loading!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> tok_ok{false};
    std::thread tok_boot([&]() {
        bool ok1 = detok.load(model_dir + "/tokenizer.json");
        bool ok2 = ok1 && tok_client.start(py_bin, repo_dir + "/tokenizer_helper.py", model_dir);
        tok_ok.store(ok2);
    });

    RdmaContext* rdma = rdma_init_rails(
        0, 2, peer_ip.c_str(), rdma_port,
        dev0.c_str(), dev1.c_str(), dev2.c_str(), dev3.c_str());
    if (!rdma) {
        fprintf(stderr, "[mimo-pro-http] FATAL: rdma_init_rails failed\n");
        tok_boot.join();
        return 1;
    }

    MimoEngine eng;
    bool eng_ok = eng.init(model_dir, metallib, 0, 2, rdma, true, max_ctx, load_dflash, slots);
    tok_boot.join();
    if (!eng_ok) {
        fprintf(stderr, "[mimo-pro-http] FATAL: MimoEngine::init failed\n");
        return 1;
    }
    if (!tok_ok.load()) {
        fprintf(stderr, "[mimo-pro-http] FATAL: tokenizer init failed\n");
        return 1;
    }
    eng.set_dflash_enabled(load_dflash);

    NativeEngineWorker worker;
    worker.start(&eng, slots);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_name = model_name;
    sc.model_dir = model_dir;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 128) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[mimo-pro-http] Ready on http://%s:%d in %.2fs (TP=2, slots=%u, max_ctx=%u, dflash=%d)\n",
            host.c_str(), port, ready_s, slots, max_ctx, eng.dflash_enabled() ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    eng.shutdown();
    return 0;
}
