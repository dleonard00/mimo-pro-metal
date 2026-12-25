#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "engine.hpp"

namespace {

struct SlotRuntime {
    bool active = false;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
};

struct MimoHandle {
    mimo::MimoEngine eng;
    SlotRuntime rt[mimo::MimoEngine::MAX_SLOTS];
};

} // namespace

extern "C" {

void* mimo_pro_create(
    const char* model_dir, const char* metallib_path,
    int32_t rank, int32_t world_size,
    const char* bind_or_peer_ip, uint16_t rdma_port,
    const char* dev0, const char* dev1, const char* dev2, const char* dev3,
    uint32_t max_ctx, int32_t load_dflash
) {
    RdmaContext* rdma = rdma_init_rails(rank, world_size, bind_or_peer_ip, rdma_port, dev0, dev1, dev2, dev3);
    if (!rdma) {
        fprintf(stderr, "[c_api][r%d] rdma_init_rails failed\n", rank);
        return nullptr;
    }
    auto* h = new MimoHandle();
    if (!h->eng.init(model_dir, metallib_path, rank, world_size, rdma, true,
                     max_ctx, load_dflash != 0, mimo::MimoEngine::MAX_SLOTS)) {
        delete h;
        return nullptr;
    }
    h->eng.set_dflash_enabled(load_dflash != 0);
    return h;
}

void mimo_pro_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<MimoHandle*>(handle);
}

int32_t mimo_pro_slot_prefill(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)mimo::MimoEngine::MAX_SLOTS || prompt_len == 0) return -1;
    auto* h = static_cast<MimoHandle*>(handle);
    if (prompt_len >= h->eng.max_ctx()) return -2;

    auto& r = h->rt[slot];
    r.active = true;
    r.temp = temp;
    r.top_k = top_k;
    r.top_p = top_p;
    r.rng = seed ? seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)prompt_len);

    std::vector<int32_t> prompt(prompt_ids, prompt_ids + prompt_len);
    uint32_t cached = 0;
    double pms = 0.0;
    int32_t first_tok = h->eng.prefill_slot_cached(
        slot, prompt, h->eng.dflash_enabled(), temp, top_k, top_p, r.rng, &cached, &pms
    );
    r.cur_tok = first_tok;
    if (cached_tokens_out) *cached_tokens_out = cached;
    if (prefill_ms_out) *prefill_ms_out = pms;
    if (first_tok_out) *first_tok_out = first_tok;
    return 0;
}

void mimo_pro_slot_save_prefix(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)mimo::MimoEngine::MAX_SLOTS) return;
    static_cast<MimoHandle*>(handle)->eng.commit_pending_prefix_snapshot(slot);
}

void mimo_pro_slot_release(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)mimo::MimoEngine::MAX_SLOTS) return;
    auto* h = static_cast<MimoHandle*>(handle);
    h->rt[slot].active = false;
    h->eng.reset_slot(slot);
}

int32_t mimo_pro_step_c1(
    void* handle, int32_t slot, int32_t rem_tokens,
    int32_t* emitted_out, int32_t* emitted_cnt_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)mimo::MimoEngine::MAX_SLOTS) return -1;
    auto* h = static_cast<MimoHandle*>(handle);
    auto& eng = h->eng;
    auto& r = h->rt[slot];
    *emitted_cnt_out = 0;
    if (rem_tokens <= 0) return 0;

    uint32_t room = (eng.seq_len(slot) + 1u < eng.max_ctx()) ? (eng.max_ctx() - eng.seq_len(slot) - 1u) : 0u;
    if (room == 0u || !eng.can_grow_slot(slot, eng.seq_len(slot) + 1u)) return -3;

    if (eng.dflash_enabled() && rem_tokens >= 2 && room >= 34u && eng.can_grow_slot(slot, eng.seq_len(slot) + 34u)) {
        std::vector<int32_t> em;
        em.reserve(8);
        int32_t bonus = eng.dflash_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em);
        int cnt = std::min<int>((int)em.size(), rem_tokens);
        for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
        *emitted_cnt_out = cnt;
        r.cur_tok = bonus;
        return 0;
    }

    int32_t sid = slot;
    int32_t nxt = 0;
    eng.forward_batch_decode(&sid, &r.cur_tok, 1u, &nxt, r.temp > 0.0f, r.temp);
    if (r.temp > 0.0f) {
        auto dist = eng.build_target_dist(0, r.temp, r.top_k, r.top_p);
        nxt = mimo::MimoEngine::sample_dist(dist, r.rng);
    }
    r.cur_tok = nxt;
    emitted_out[0] = nxt;
    *emitted_cnt_out = 1;
    return 0;
}

int32_t mimo_pro_step_batch(
    void* handle, const int32_t* slot_ids, int32_t B,
    int32_t* emitted_out, int32_t* cnts_out
) {
    if (!handle || B <= 0 || B > (int32_t)mimo::MimoEngine::MAX_SLOTS) return -1;
    auto* h = static_cast<MimoHandle*>(handle);
    auto& eng = h->eng;

    int32_t anchors[mimo::MimoEngine::MAX_SLOTS];
    float temps[mimo::MimoEngine::MAX_SLOTS];
    int32_t top_ks[mimo::MimoEngine::MAX_SLOTS];
    float top_ps[mimo::MimoEngine::MAX_SLOTS];
    uint64_t rngs[mimo::MimoEngine::MAX_SLOTS];
    bool can_df = eng.dflash_enabled();
    bool any_stoch = false;

    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        if (s < 0 || s >= (int32_t)mimo::MimoEngine::MAX_SLOTS) return -1;
        if (eng.seq_len(s) + 1u >= eng.max_ctx()) return -3;
        if (eng.seq_len(s) + 10u >= eng.max_ctx()) can_df = false;
        anchors[i] = h->rt[s].cur_tok;
        temps[i]   = h->rt[s].temp;
        top_ks[i]  = h->rt[s].top_k;
        top_ps[i]  = h->rt[s].top_p;
        rngs[i]    = h->rt[s].rng;
        if (temps[i] > 0.0f) any_stoch = true;
    }

    if (can_df) {
        int32_t new_anchors[mimo::MimoEngine::MAX_SLOTS] = {};
        eng.dflash_batch_step_k(slot_ids, anchors, temps, top_ks, top_ps, rngs, (uint32_t)B,
                                emitted_out, cnts_out, new_anchors);
        for (int i = 0; i < B; ++i) {
            int s = slot_ids[i];
            h->rt[s].cur_tok = new_anchors[i];
            h->rt[s].rng = rngs[i];
        }
        return 0;
    }

    int32_t argmax_ids[mimo::MimoEngine::MAX_SLOTS] = {};
    float max_t = 0.0f;
    for (int i = 0; i < B; ++i) if (temps[i] > max_t) max_t = temps[i];
    eng.forward_batch_decode(slot_ids, anchors, (uint32_t)B, argmax_ids, any_stoch, max_t);
    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        auto& r = h->rt[s];
        int32_t nxt = argmax_ids[i];
        if (r.temp > 0.0f) {
            auto dist = eng.build_target_dist((uint32_t)i, r.temp, r.top_k, r.top_p);
            nxt = mimo::MimoEngine::sample_dist(dist, r.rng);
        }
        r.cur_tok = nxt;
        emitted_out[i * 8] = nxt;
        cnts_out[i] = 1;
    }
    return 0;
}

void mimo_pro_get_dflash_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted, uint64_t* emitted) {
    if (!handle) return;
    const auto& st = static_cast<MimoHandle*>(handle)->eng.dflash_stats();
    if (cycles) *cycles = st.cycles;
    if (proposed) *proposed = st.proposed;
    if (accepted) *accepted = st.accepted;
    if (emitted) *emitted = st.emitted;
}

} // extern "C"
