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
#include "mm_sidecar_client.hpp"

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
                                  std::vector<ParsedToolCall>& calls_out,
                                  const char* id_prefix = "call_") {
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
                    calls_out.push_back({gen_hex_id(id_prefix, 16), std::move(fn_name), std::move(args)});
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

static size_t tool_tag_holdback_len(const std::string& s) {
    static constexpr std::string_view kTag = "<tool_call>";
    size_t max_k = std::min(s.size(), kTag.size() - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (s.compare(s.size() - k, k, kTag.data(), k) == 0) return k;
    }
    return 0;
}

static bool has_json_key_unescaped(std::string_view raw_json, std::string_view key) {
    std::string pat;
    pat.reserve(key.size() + 2);
    pat.push_back('"');
    pat.append(key);
    pat.push_back('"');
    size_t pos = 0;
    while ((pos = raw_json.find(pat, pos)) != std::string_view::npos) {
        if (pos == 0 || raw_json[pos - 1] != '\\') {
            size_t p = pos + pat.size();
            while (p < raw_json.size() && (raw_json[p] == ' ' || raw_json[p] == '\t' || raw_json[p] == '\r' || raw_json[p] == '\n')) ++p;
            if (p < raw_json.size() && raw_json[p] == ':') return true;
        }
        pos += pat.size();
    }
    return false;
}

static bool has_json_tools_array(std::string_view raw_json) {
    static constexpr std::string_view pat = "\"tools\"";
    size_t pos = 0;
    while ((pos = raw_json.find(pat, pos)) != std::string_view::npos) {
        if (pos == 0 || raw_json[pos - 1] != '\\') {
            size_t p = pos + pat.size();
            while (p < raw_json.size() && (raw_json[p] == ' ' || raw_json[p] == '\t' || raw_json[p] == '\r' || raw_json[p] == '\n')) ++p;
            if (p < raw_json.size() && raw_json[p] == ':') {
                ++p;
                while (p < raw_json.size() && (raw_json[p] == ' ' || raw_json[p] == '\t' || raw_json[p] == '\r' || raw_json[p] == '\n')) ++p;
                if (p < raw_json.size() && raw_json[p] == '[') {
                    ++p;
                    while (p < raw_json.size() && (raw_json[p] == ' ' || raw_json[p] == '\t' || raw_json[p] == '\r' || raw_json[p] == '\n')) ++p;
                    if (p < raw_json.size() && raw_json[p] != ']') return true;
                }
            }
        }
        pos += pat.size();
    }
    return false;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = false;
    bool has_tools = false;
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
    std::vector<int32_t> mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool in_thinking = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    bool is_multimodal() const { return !mm_positions.empty(); }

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

    bool pop_event_for(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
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
    std::atomic<uint32_t> st_free_pages{0};

    void start(MimoEngine* e, uint32_t slots) {
        eng = e;
        max_slots = std::min<uint32_t>(slots, MimoEngine::MAX_SLOTS);
        free_slots.clear();
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back((int)i);
        st_free_pages.store(eng->free_kv_pages(), std::memory_order_relaxed);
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
        st_free_pages.store(eng->free_kv_pages(), std::memory_order_relaxed);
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
                // Elastic Paged-1024 KV Pool admission control: keep active slots safe from page starvation,
                // while admitting a single max_ctx-1 request immediately whenever no other slots are active!
                const uint32_t free_pg = eng->free_kv_pages();
                const uint32_t headroom_pg = active.empty() ? 0u : ((uint32_t)active.size() + 1u);
                const uint32_t avail_pg = (free_pg > headroom_pg) ? (free_pg - headroom_pg) : 0u;
                uint32_t reserved_pg = 0u;
                while (!pending.empty() && batch.size() < free_slots.size()) {
                    auto& front = pending.front();
                    if (front->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t plen = (uint32_t)front->prompt_ids.size();
                    uint32_t need_pg = MimoEngine::pages_for_tokens(plen + 1u);
                    if (reserved_pg + need_pg > avail_pg) {
                        if (active.empty() && batch.empty() && need_pg <= free_pg) {
                            reserved_pg += need_pg;
                            batch.push_back(std::move(front));
                            pending.pop_front();
                        }
                        break;
                    }
                    reserved_pg += need_pg;
                    batch.push_back(std::move(front));
                    pending.pop_front();
                }
            }
            if (batch.empty()) break;

            // Partition into batchable cold text prompts (len<=512, no prefix hit, non-MM) vs solo cached/long/MM prompts
            std::vector<std::shared_ptr<GenRequest>> cold_q, solo_q;
            for (auto& req : batch) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                if (plen == 0 || plen >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    req->push_event(done);
                    continue;
                }
                if (!req->is_multimodal() && plen <= 512u && !eng->has_prefix_match(req->prompt_ids)) {
                    cold_q.push_back(req);
                } else {
                    solo_q.push_back(req);
                }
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

            // 2. Solo cached / long / multimodal prefill
            for (auto& req : solo_q) {
                if (free_slots.empty()) break;
                int sid = free_slots.front();
                free_slots.erase(free_slots.begin());
                uint32_t cached = 0;
                double pf_ms = 0.0;
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                uint64_t rng = req->seed;
                const bool was_mm = req->is_multimodal();
                int32_t first_tok = 0;
                if (was_mm) {
                    first_tok = eng->prefill_slot_mm(
                        sid, req->prompt_ids, req->mm_positions, req->mm_embeds_bf16,
                        eng->dflash_enabled(), req->temperature, req->top_k, req->top_p, rng, &pf_ms);
                    // Immediately release multimodal embedding buffer once prefill completes
                    std::vector<int32_t>().swap(req->mm_positions);
                    std::vector<uint16_t>().swap(req->mm_embeds_bf16);
                } else {
                    first_tok = eng->prefill_slot_cached(
                        sid, req->prompt_ids, eng->dflash_enabled(),
                        req->temperature, req->top_k, req->top_p, rng, &cached, &pf_ms);
                }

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
                if (!was_mm && plen >= 256u) eng->commit_pending_prefix_snapshot(sid);
                sync_stats();
                if (done_now) {
                    eng->reset_slot(sid);
                    free_slots.push_back(sid);
                    sync_stats();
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
                if (eng->seq_len(sid) + 1u >= eng->max_ctx() ||
                    !eng->can_grow_slot(sid, eng->seq_len(sid) + 1u)) {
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
                    sync_stats();
                    continue;
                }
                int32_t out_buf[32];
                int n_em = 0;
                if (eng->dflash_enabled() && rem >= 2 &&
                    (eng->seq_len(sid) + 34u < eng->max_ctx()) &&
                    eng->can_grow_slot(sid, eng->seq_len(sid) + 34u)) {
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
                    sync_stats();
                }
            } else {
                // Reap any slot that has reached max_ctx or cannot grow by +1 token
                std::vector<int> cap_drop;
                uint32_t ar_extra_pg = 0u;
                const uint32_t free_pg_now = eng->free_kv_pages();
                for (auto& kv : active) {
                    int s = kv.first;
                    uint32_t next_tok = eng->seq_len(s) + 1u;
                    uint32_t need_extra = (next_tok > eng->allocated_tokens(s)) ? 1u : 0u;
                    if (next_tok >= eng->max_ctx() || (ar_extra_pg + need_extra > free_pg_now)) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = kv.second.prompt_tokens;
                        done.cached_tokens = kv.second.cached_tokens;
                        done.gen_tokens = kv.second.gen_tokens;
                        done.finish_length = true;
                        kv.second.req->push_event(done);
                        cap_drop.push_back(s);
                    } else {
                        ar_extra_pg += need_extra;
                    }
                }
                for (int s : cap_drop) {
                    eng->reset_slot(s);
                    active.erase(s);
                    free_slots.push_back(s);
                }
                if (!cap_drop.empty()) sync_stats();
                if (active.size() <= 1) continue;

                int32_t sids[MimoEngine::MAX_SLOTS];
                int32_t anchors[MimoEngine::MAX_SLOTS];
                float temps[MimoEngine::MAX_SLOTS];
                int32_t top_ks[MimoEngine::MAX_SLOTS];
                float top_ps[MimoEngine::MAX_SLOTS];
                uint64_t rngs[MimoEngine::MAX_SLOTS];
                uint32_t n_act = 0;
                bool can_df = eng->dflash_enabled();
                uint32_t df_extra_pg = 0u;
                bool any_stoch = false;
                float max_t = 0.0f;
                for (auto& kv : active) {
                    if (n_act < max_slots) {
                        int s = kv.first;
                        ActiveSlot& sl = kv.second;
                        uint32_t slen = eng->seq_len(s);
                        if (slen + 10u >= eng->max_ctx()) {
                            can_df = false;
                        } else if (slen + 10u > eng->allocated_tokens(s)) {
                            df_extra_pg += 1u;
                        }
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
                if (df_extra_pg > eng->free_kv_pages()) can_df = false;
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
                        sync_stats();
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
    mm_sidecar::Client* mm_client = nullptr;
    std::string model_name = "mimo-v2.6-pro";
    std::string model_dir;
};

static constexpr size_t MAX_HTTP_HDR_BYTES  = 1ull * 1024ull * 1024ull;
static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull * 1024ull * 1024ull;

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

static bool read_http_request(int fd, std::string& buf, HttpRequest& req, bool& too_large) {
    too_large = false;
    size_t hdr_end = std::string::npos;
    std::vector<char> tmp(65536);
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
        if (r <= 0) return false;
        buf.append(tmp.data(), (size_t)r);
        if (buf.size() > MAX_HTTP_HDR_BYTES) { too_large = true; return false; }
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
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
                if (buf.size() > 65536) { too_large = true; return false; }
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                    if (r <= 0) return false;
                    buf.append(tmp.data(), (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (csz > MAX_HTTP_BODY_BYTES || req.body.size() + csz > MAX_HTTP_BODY_BYTES) {
                too_large = true;
                return false;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) {
            too_large = true;
            return false;
        }
        if (buf.capacity() < content_length) buf.reserve(content_length);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
            if (r <= 0) return false;
            buf.append(tmp.data(), (size_t)r);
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
    uint32_t free_pg = sc->worker->st_free_pages.load(std::memory_order_relaxed);
    double acc_pct = prp ? (100.0 * (double)acc / (double)prp) : 0.0;
    double mean_em = cyc ? ((double)em / (double)cyc) : 0.0;
    bool mm_up = (sc->mm_client != nullptr && sc->mm_client->is_running());
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"engine\":\"mimo-pro-metal-cpp\",\"model\":\"%s\","
        "\"max_ctx\":%u,\"kv_pool_tokens\":%u,\"kv_free_pages\":%u,\"kv_total_pages\":%u,"
        "\"multimodal\":true,\"mm_sidecar_running\":%s,"
        "\"dflash\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
        "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
        json_escape(sc->model_name).c_str(),
        sc->eng->max_ctx(), sc->eng->kv_pool_tokens(), free_pg, sc->eng->num_pool_pages(),
        mm_up ? "true" : "false",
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

static std::string make_error_json(const std::string& msg, const char* code = "invalid_request_error") {
    return "{\"error\":{\"message\":\"" + json_escape(msg) +
           "\",\"type\":\"invalid_request_error\",\"code\":\"" + code + "\"}}";
}

// Parse & tokenize request (text-only fast path via TokenizerClient; multimodal path lazily via mm-sidecar on Rank 0).
static bool parse_and_submit_request(
    ServerCtx* sc, const std::string& raw_body, const char* tok_ep, const char* mm_ep,
    bool allow_mm, ParsedPrompt& pp, std::shared_ptr<GenRequest>& greq,
    int& err_status, std::string& err_body
) {
    err_status = 400;
    const bool use_mm = allow_mm && sc->mm_client != nullptr && mm_sidecar::has_multimodal_content(raw_body);

    if (use_mm) {
        // Anthropic /v1/messages defaults thinking OFF unless explicitly enabled via `thinking` or `enable_thinking`
        std::string mm_body;
        std::string_view send_body = raw_body;
        if (std::strcmp(mm_ep, "/v1/messages") == 0 &&
            !has_json_key_unescaped(raw_body, "thinking") &&
            !has_json_key_unescaped(raw_body, "enable_thinking")) {
            size_t brace = raw_body.find('{');
            if (brace != std::string::npos) {
                mm_body.reserve(raw_body.size() + 28);
                mm_body.append(raw_body, 0, brace + 1);
                mm_body.append("\"enable_thinking\":false,");
                mm_body.append(raw_body, brace + 1, std::string::npos);
                send_body = mm_body;
            }
        }
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(send_body, mm_ep);
        if (!mm.ok) {
            err_body = make_error_json("multimodal encode failed: " + mm.error);
            return false;
        }
        if (mm.input_ids.empty()) {
            err_body = make_error_json("empty prompt after multimodal encoding");
            return false;
        }
        if (mm.num_mm_tokens > 0u) {
            if (mm.hidden_size != (uint32_t)MimoConfig::H ||
                mm.mm_positions.size() != mm.num_mm_tokens ||
                mm.mm_embeds_bf16.size() != (size_t)mm.num_mm_tokens * (size_t)MimoConfig::H) {
                err_status = 500;
                err_body = make_error_json("mm-sidecar hidden_size/embedding shape mismatch", "internal_error");
                return false;
            }
        }
        if (mm.input_ids.size() >= sc->eng->max_ctx() ||
            MimoEngine::pages_for_tokens((uint32_t)mm.input_ids.size() + 1u) > sc->eng->num_pool_pages()) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "prompt length (%zu tokens) exceeds maximum context length (%u tokens)",
                     mm.input_ids.size(), sc->eng->max_ctx());
            err_body = make_error_json(msg, "context_length_exceeded");
            return false;
        }
        fprintf(stderr, "[mm] encoded endpoint=%s seq=%zu mm_toks=%u ms=%.1f sidecar_rss=%.0fMiB\n",
                mm_ep, mm.input_ids.size(), (unsigned)mm.num_mm_tokens, mm.encode_ms, mm.sidecar_rss_mb);
        pp.ok = true;
        pp.in_thinking = mm.parsed.in_thinking;
        pp.has_tools = has_json_tools_array(raw_body);
        pp.stream = mm.parsed.stream;
        pp.max_tokens = std::max(1, mm.parsed.max_tokens);
        pp.temperature = mm.parsed.temperature;
        pp.top_p = mm.parsed.top_p;
        if (pp.temperature > 0.0f && pp.top_p >= 0.9999f && !has_json_key_unescaped(raw_body, "top_p")) {
            pp.top_p = 0.95f;
        }
        pp.top_k = mm.parsed.top_k;
        pp.seed = mm.parsed.has_seed
            ? mm.parsed.seed
            : ((pp.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull);
        pp.stop_strings = std::move(mm.parsed.stop_strings);
        pp.req_model = std::move(mm.parsed.model);

        const uint32_t avail_out = sc->eng->max_ctx() - (uint32_t)mm.input_ids.size();
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(mm.input_ids);
        greq->mm_positions = std::move(mm.mm_positions);
        greq->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
        greq->max_tokens = std::clamp<int>(pp.max_tokens, 1, (int)std::min<uint32_t>(avail_out, (uint32_t)INT32_MAX));
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = pp.stop_strings;
        sc->worker->submit(greq);
        return true;
    }

    // Pure-text fast path (100% untouched zero-overhead TokenizerClient + TokGuard)
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(raw_body, tok_ep);
        if (!pp.ok || pp.ids.empty()) {
            err_body = make_error_json(pp.error.empty() ? "invalid or empty prompt" : pp.error);
            return false;
        }
        pp.has_tools = has_json_tools_array(raw_body);
        if (pp.ids.size() >= sc->eng->max_ctx() ||
            MimoEngine::pages_for_tokens((uint32_t)pp.ids.size() + 1u) > sc->eng->num_pool_pages()) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "prompt length (%zu tokens) exceeds maximum context length (%u tokens)",
                     pp.ids.size(), sc->eng->max_ctx());
            err_body = make_error_json(msg, "context_length_exceeded");
            return false;
        }
        const uint32_t avail_out = sc->eng->max_ctx() - (uint32_t)pp.ids.size();
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = std::clamp<int>(pp.max_tokens, 1, (int)std::min<uint32_t>(avail_out, (uint32_t)INT32_MAX));
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        sc->worker->submit(greq);
    }
    return true;
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    std::shared_ptr<GenRequest> greq;
    int err_st = 400;
    std::string err_body;
    if (!parse_and_submit_request(sc, req.body, "openai", "/v1/chat/completions", true, pp, greq, err_st, err_body)) {
        return send_http_json(fd, err_st, err_st == 500 ? "Internal Server Error" : "Bad Request", err_body, req.keep_alive);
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
        bool in_tool_call = false;
        bool emitted_any_tool = false;
        int tool_call_idx = 0;
        std::string hold_buf, tool_buf;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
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
            auto emit_tool_calls = [&](const std::vector<ParsedToolCall>& calls) {
                for (const auto& tc : calls) {
                    sse_batch.append("data: {\"id\":\"").append(req_id)
                             .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
                             .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
                             .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append("\"tool_calls\":[{\"index\":").append(std::to_string(tool_call_idx++))
                             .append(",\"id\":\"").append(tc.id)
                             .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
                             .append(json_escape(tc.name))
                             .append("\",\"arguments\":\"")
                             .append(json_escape(tc.arguments_json))
                             .append("\"}}]},\"finish_reason\":null}]}\n\n");
                    emitted_any_tool = true;
                }
            };
            auto push_content_piece = [&](const std::string& d) {
                if (d.empty()) return;
                if (!pp.has_tools || in_think) {
                    cur_delta.append(d);
                    return;
                }
                hold_buf.append(d);
                while (!hold_buf.empty() || in_tool_call) {
                    if (!in_tool_call) {
                        size_t s = hold_buf.find("<tool_call>");
                        if (s != std::string::npos) {
                            if (s > 0) cur_delta.append(hold_buf, 0, s);
                            tool_buf.assign(hold_buf, s, std::string::npos);
                            hold_buf.clear();
                            in_tool_call = true;
                        } else {
                            size_t keep = tool_tag_holdback_len(hold_buf);
                            if (hold_buf.size() > keep) {
                                cur_delta.append(hold_buf, 0, hold_buf.size() - keep);
                                hold_buf.erase(0, hold_buf.size() - keep);
                            }
                            break;
                        }
                    }
                    if (in_tool_call) {
                        if (!hold_buf.empty()) { tool_buf.append(hold_buf); hold_buf.clear(); }
                        size_t e = tool_buf.find("</tool_call>");
                        if (e == std::string::npos) break;
                        std::string blk = tool_buf.substr(0, e + 12);
                        hold_buf = tool_buf.substr(e + 12);
                        tool_buf.clear();
                        in_tool_call = false;
                        std::string unused_clean;
                        std::vector<ParsedToolCall> calls;
                        parse_mimo_tool_calls(blk, unused_clean, calls, "call_");
                        flush_delta();
                        if (!calls.empty()) emit_tool_calls(calls);
                        else cur_delta.append(blk);
                    }
                }
            };

            if (ev.type == StreamEvent::TOKENS) {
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
                            if (!tail.empty()) push_content_piece(tail);
                            if (!hold_buf.empty()) { cur_delta.append(hold_buf); hold_buf.clear(); }
                            if (in_tool_call && !tool_buf.empty()) { cur_delta.append(tool_buf); tool_buf.clear(); in_tool_call = false; }
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            cur_is_reason = true;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        push_content_piece(d);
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
                    finish_reason = emitted_any_tool ? "tool_calls" : "stop";
                    break;
                }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) push_content_piece(tail);
                if (!hold_buf.empty()) {
                    bool ws_only = (hold_buf.find_first_not_of(" \n\r\t") == std::string::npos);
                    if (!(emitted_any_tool && ws_only)) cur_delta.append(hold_buf);
                    hold_buf.clear();
                }
                if (in_tool_call && !tool_buf.empty()) {
                    cur_delta.append(tool_buf);
                    tool_buf.clear();
                    in_tool_call = false;
                }
                flush_delta();
                if (emitted_any_tool && !ev.finish_length) finish_reason = "tool_calls";
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) return false;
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
    int err_st = 400;
    std::string err_body;
    if (!parse_and_submit_request(sc, req.body, "completions", "/v1/completions", false, pp, greq, err_st, err_body)) {
        return send_http_json(fd, err_st, err_st == 500 ? "Internal Server Error" : "Bad Request", err_body, req.keep_alive);
    }
    greq->in_thinking = false;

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
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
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
    int err_st = 400;
    std::string err_body;
    if (!parse_and_submit_request(sc, req.body, "anthropic", "/v1/messages", true, pp, greq, err_st, err_body)) {
        return send_http_json(fd, err_st, err_st == 500 ? "Internal Server Error" : "Bad Request", err_body, req.keep_alive);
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
        int cur_btype = -1; // -1 = closed, 0 = thinking, 1 = text
        bool in_tool_call = false;
        bool emitted_any_tool = false;
        std::string hold_buf, tool_buf;
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            std::string sse_batch;
            sse_batch.reserve(512);
            std::string cur_delta;
            int delta_btype = in_think ? 0 : 1;
            auto close_cur_block = [&]() {
                if (cur_btype >= 0 && blk_idx >= 0) {
                    sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                             .append(std::to_string(blk_idx)).append("}\n\n");
                    cur_btype = -1;
                }
            };
            auto flush_delta = [&]() {
                if (cur_delta.empty()) return;
                if (delta_btype != cur_btype) {
                    close_cur_block();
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
            auto emit_tool_blocks = [&](const std::vector<ParsedToolCall>& calls) {
                for (const auto& tc : calls) {
                    close_cur_block();
                    ++blk_idx;
                    sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"content_block\":{\"type\":\"tool_use\",\"id\":\"").append(tc.id)
                             .append("\",\"name\":\"").append(json_escape(tc.name))
                             .append("\",\"input\":{}}}\n\n")
                             .append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"")
                             .append(json_escape(tc.arguments_json)).append("\"}}\n\n")
                             .append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                             .append(std::to_string(blk_idx)).append("}\n\n");
                    emitted_any_tool = true;
                }
            };
            auto push_content_piece = [&](const std::string& d) {
                if (d.empty()) return;
                if (!pp.has_tools || in_think) {
                    cur_delta.append(d);
                    return;
                }
                hold_buf.append(d);
                while (!hold_buf.empty() || in_tool_call) {
                    if (!in_tool_call) {
                        size_t s = hold_buf.find("<tool_call>");
                        if (s != std::string::npos) {
                            if (s > 0) cur_delta.append(hold_buf, 0, s);
                            tool_buf.assign(hold_buf, s, std::string::npos);
                            hold_buf.clear();
                            in_tool_call = true;
                        } else {
                            size_t keep = tool_tag_holdback_len(hold_buf);
                            if (hold_buf.size() > keep) {
                                cur_delta.append(hold_buf, 0, hold_buf.size() - keep);
                                hold_buf.erase(0, hold_buf.size() - keep);
                            }
                            break;
                        }
                    }
                    if (in_tool_call) {
                        if (!hold_buf.empty()) { tool_buf.append(hold_buf); hold_buf.clear(); }
                        size_t e = tool_buf.find("</tool_call>");
                        if (e == std::string::npos) break;
                        std::string blk = tool_buf.substr(0, e + 12);
                        hold_buf = tool_buf.substr(e + 12);
                        tool_buf.clear();
                        in_tool_call = false;
                        std::string unused_clean;
                        std::vector<ParsedToolCall> calls;
                        parse_mimo_tool_calls(blk, unused_clean, calls, "toolu_");
                        flush_delta();
                        if (!calls.empty()) emit_tool_blocks(calls);
                        else cur_delta.append(blk);
                    }
                }
            };

            if (ev.type == StreamEvent::TOKENS) {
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
                            push_content_piece(detok.flush());
                            if (!hold_buf.empty()) { cur_delta.append(hold_buf); hold_buf.clear(); }
                            if (in_tool_call && !tool_buf.empty()) { cur_delta.append(tool_buf); tool_buf.clear(); in_tool_call = false; }
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            delta_btype = 0;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        push_content_piece(d);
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
                if (hit_stop) { stop_reason = emitted_any_tool ? "tool_use" : "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                std::string tail = detok.flush();
                if (!tail.empty()) push_content_piece(tail);
                if (!hold_buf.empty()) {
                    bool ws_only = (hold_buf.find_first_not_of(" \n\r\t") == std::string::npos);
                    if (!(emitted_any_tool && ws_only)) cur_delta.append(hold_buf);
                    hold_buf.clear();
                }
                if (in_tool_call && !tool_buf.empty()) {
                    cur_delta.append(tool_buf);
                    tool_buf.clear();
                    in_tool_call = false;
                }
                flush_delta();
                if (emitted_any_tool && !ev.finish_length) stop_reason = "tool_use";
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) return false;
                }
                break;
            }
        }
        std::string tail_ev;
        if (cur_btype >= 0 && blk_idx >= 0) {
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
    std::string cleaned_content = content_acc;
    std::vector<ParsedToolCall> tool_calls;
    if (pp.has_tools && content_acc.find("<tool_call>") != std::string::npos) {
        parse_mimo_tool_calls(content_acc, cleaned_content, tool_calls, "toolu_");
        if (!tool_calls.empty() && std::strcmp(stop_reason, "max_tokens") != 0) stop_reason = "tool_use";
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    bool need_comma = false;
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"}");
        need_comma = true;
    }
    if (!cleaned_content.empty() || tool_calls.empty()) {
        if (need_comma) body.push_back(',');
        body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(cleaned_content)).append("\"}");
        need_comma = true;
    }
    for (const auto& tc : tool_calls) {
        if (need_comma) body.push_back(',');
        body.append("{\"type\":\"tool_use\",\"id\":\"").append(tc.id)
            .append("\",\"name\":\"").append(json_escape(tc.name))
            .append("\",\"input\":").append(tc.arguments_json).append("}");
        need_comma = true;
    }
    body.append("],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        bool too_large = false;
        if (!read_http_request(fd, rbuf, req, too_large)) {
            if (too_large) {
                send_http_json(fd, 413, "Payload Too Large",
                               make_error_json("HTTP request body exceeds 256 MiB limit", "payload_too_large"),
                               false);
            }
            break;
        }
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
    uint32_t max_ctx       = (uint32_t)std::atoi(get_env2("MAX_CTX", "MIMO_PRO_MAX_CTX", "1048576").c_str());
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

    // Lazy multimodal sidecar on Rank 0 ONLY (0ms boot, 0 GiB RSS on text-only; spawns on first image/audio/video!)
    mm_sidecar::Config mm_cfg;
    mm_cfg.model_dir = model_dir;
    if (const char* v = std::getenv("MM_SIDECAR_DIR"); v && v[0]) mm_cfg.sidecar_dir = v;
    if (const char* v = std::getenv("MM_SIDECAR_FAMILY"); v && v[0]) mm_cfg.family = v;
    mm_sidecar::Client mm_client(std::move(mm_cfg));

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.mm_client = &mm_client;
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
    fprintf(stderr, "[mimo-pro-http] Ready on http://%s:%d in %.2fs (TP=2, slots=%u, max_ctx=%u, kv_pool=%u, dflash=%d, mm=lazy)\n",
            host.c_str(), port, ready_s, slots, eng.max_ctx(), eng.kv_pool_tokens(), eng.dflash_enabled() ? 1 : 0);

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
    mm_client.stop();
    tok_client.stop();
    eng.shutdown();
    return 0;
}
