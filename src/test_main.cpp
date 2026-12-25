#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine.hpp"

int main(int argc, char** argv) {
    std::string model_dir = "models/MiMo-V2.6-Pro-MOPD";
    std::string metallib = "build/mimo_pro.metallib";
    int rank = 0;
    int world_size = 2;
    std::string peer_ip = "192.168.0.1";
    uint16_t rdma_port = 52564;
    std::string dev0 = "rdma_en13", dev1 = "rdma_en4", dev2 = "rdma_en3", dev3 = "rdma_en2";
    uint32_t max_ctx = 1048576;
    bool use_dflash = true;
    bool worker_only = false;
    bool profile = false;
    bool test_c4 = false;
    int max_new = 128;
    std::vector<int32_t> prompt;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) metallib = argv[++i];
        else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--world-size") == 0 && i + 1 < argc) world_size = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--peer-ip") == 0 && i + 1 < argc) peer_ip = argv[++i];
        else if (std::strcmp(argv[i], "--rdma-port") == 0 && i + 1 < argc) rdma_port = (uint16_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dev0") == 0 && i + 1 < argc) dev0 = argv[++i];
        else if (std::strcmp(argv[i], "--dev1") == 0 && i + 1 < argc) dev1 = argv[++i];
        else if (std::strcmp(argv[i], "--dev2") == 0 && i + 1 < argc) dev2 = argv[++i];
        else if (std::strcmp(argv[i], "--dev3") == 0 && i + 1 < argc) dev3 = argv[++i];
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-dflash") == 0) use_dflash = false;
        else if (std::strcmp(argv[i], "--worker") == 0) worker_only = true;
        else if (std::strcmp(argv[i], "--profile") == 0) profile = true;
        else if (std::strcmp(argv[i], "--c4") == 0) test_c4 = true;
        else if (std::strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                size_t c = s.find(',', p);
                if (c == std::string::npos) c = s.size();
                prompt.push_back(std::atoi(s.substr(p, c - p).c_str()));
                p = c + 1;
            }
        }
    }
    if (prompt.empty()) prompt = {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198};

    RdmaContext* rdma = rdma_init_rails(rank, world_size, peer_ip.c_str(), rdma_port,
                                        dev0.c_str(), dev1.c_str(), dev2.c_str(), dev3.c_str());
    if (!rdma) {
        fprintf(stderr, "[main][r%d] rdma_init_rails failed\n", rank);
        return 1;
    }

    mimo::MimoEngine eng;
    if (!eng.init(model_dir, metallib, rank, world_size, rdma, true, max_ctx,
                  use_dflash && (rank == 0), mimo::MimoEngine::MAX_SLOTS)) {
        fprintf(stderr, "[main][r%d] Init failed\n", rank);
        return 1;
    }
    eng.set_dflash_enabled(use_dflash && (rank == 0));

    if (rank == 1 || worker_only) {
        eng.run_worker_loop();
        return 0;
    }

    uint64_t rng = 42;
    uint32_t cached = 0;
    double pf_ms = 0;
    int32_t tok = eng.prefill_slot_cached(0, prompt, use_dflash, 0.0f, 0, 1.0f, rng, &cached, &pf_ms);
    printf("PREFILL: len=%zu cached=%u pf_ms=%.2f first_tok=%d\n", prompt.size(), cached, pf_ms, tok);

    {
        std::vector<int32_t> out;
        out.push_back(tok);
        auto t0 = std::chrono::steady_clock::now();
        while ((int)out.size() < max_new) {
            if (use_dflash && eng.dflash_enabled()) {
                std::vector<int32_t> em;
                tok = eng.dflash_step_slot(0, tok, 0.0f, 0, 1.0f, rng, em);
                for (int32_t x : em) {
                    if ((int)out.size() < max_new) out.push_back(x);
                }
            } else {
                int32_t sid = 0, nxt = 0;
                eng.forward_batch_decode(&sid, &tok, 1u, &nxt);
                tok = nxt;
                out.push_back(tok);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dec_s = std::chrono::duration<double>(t1 - t0).count();
        printf("DECODE: %zu toks in %.3fs = %.2f tok/s (mode=%s)\n",
               out.size() - 1, dec_s, (double)(out.size() - 1) / dec_s, use_dflash ? "dflash" : "ar");
        if (use_dflash) {
            const auto& st = eng.dflash_stats();
            printf("DFLASH: cycles=%llu proposed=%llu accepted=%llu emitted=%llu mean_emit=%.3f accept_pct=%.1f%%\n",
                   (unsigned long long)st.cycles, (unsigned long long)st.proposed,
                   (unsigned long long)st.accepted, (unsigned long long)st.emitted,
                   st.cycles ? (double)st.emitted / st.cycles : 0.0,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
        }
        printf("TOKENS:");
        for (int32_t x : out) printf(" %d", x);
        printf("\n");
    }

    if (profile) {
        eng.profile_breakdown(0, tok);
    }

    if (test_c4) {
        std::vector<std::vector<int32_t>> prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        int32_t sids[4] = {0, 1, 2, 3};
        int32_t anchors[4] = {};
        float temps[4] = {0, 0, 0, 0};
        int32_t top_ks[4] = {0, 0, 0, 0};
        float top_ps[4] = {1, 1, 1, 1};
        uint64_t rngs[4] = {42, 43, 44, 45};
        std::vector<int32_t> outs[4];
        for (int i = 0; i < 4; ++i) {
            uint32_t c = 0; double pms = 0;
            anchors[i] = eng.prefill_slot_cached(i, prompts[i], use_dflash, 0.0f, 0, 1.0f, rngs[i], &c, &pms);
            outs[i].push_back(anchors[i]);
        }
        auto t0 = std::chrono::steady_clock::now();
        int total_em = 0;
        while (true) {
            int32_t asids[4], aanch[4], atopk[4];
            float atemp[4], atopp[4];
            uint64_t arng[4];
            int idx_map[4];
            uint32_t na = 0;
            for (int i = 0; i < 4; ++i) {
                if ((int)outs[i].size() < max_new) {
                    idx_map[na] = i; asids[na] = sids[i]; aanch[na] = anchors[i];
                    atemp[na] = temps[i]; atopk[na] = top_ks[i]; atopp[na] = top_ps[i]; arng[na] = rngs[i];
                    ++na;
                }
            }
            if (na == 0) break;
            if (use_dflash && eng.dflash_enabled()) {
                if (na == 1) {
                    int i = idx_map[0];
                    std::vector<int32_t> em;
                    anchors[i] = eng.dflash_step_slot(sids[i], anchors[i], temps[i], top_ks[i], top_ps[i], rngs[i], em);
                    for (int32_t x : em) if ((int)outs[i].size() < max_new) { outs[i].push_back(x); ++total_em; }
                } else {
                    int32_t em[32] = {};
                    int32_t cnts[4] = {};
                    int32_t new_a[4] = {};
                    eng.dflash_batch_step_k(asids, aanch, atemp, atopk, atopp, arng, na, em, cnts, new_a);
                    for (uint32_t k = 0; k < na; ++k) {
                        int i = idx_map[k];
                        anchors[i] = new_a[k];
                        rngs[i] = arng[k];
                        for (int j = 0; j < cnts[k]; ++j) {
                            if ((int)outs[i].size() < max_new) { outs[i].push_back(em[k * 8 + j]); ++total_em; }
                        }
                    }
                }
            } else {
                int32_t nxt[4] = {};
                eng.forward_batch_decode(asids, aanch, na, nxt);
                for (uint32_t k = 0; k < na; ++k) {
                    int i = idx_map[k];
                    anchors[i] = nxt[k];
                    if ((int)outs[i].size() < max_new) { outs[i].push_back(nxt[k]); ++total_em; }
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dec_s = std::chrono::duration<double>(t1 - t0).count();
        printf("C4_DECODE: %d toks in %.3fs = %.2f agg tok/s\n", total_em, dec_s, (double)total_em / dec_s);
        if (use_dflash) {
            const auto& st = eng.dflash_stats();
            printf("DFLASH_CUM: cycles=%llu proposed=%llu accepted=%llu emitted=%llu accept_pct=%.1f%%\n",
                   (unsigned long long)st.cycles, (unsigned long long)st.proposed,
                   (unsigned long long)st.accepted, (unsigned long long)st.emitted,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
        }
    }
    return 0;
}
