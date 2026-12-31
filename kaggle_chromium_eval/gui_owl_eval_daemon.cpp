#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct CaptureState {
    int32_t n_embd = 0;
    bool capturing = false;
    std::vector<float> rows;
};

static bool cb_eval_result_norm(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<CaptureState *>(user_data);
    if (!st || !st->capturing || !t) return false;
    if (std::strcmp(t->name, "result_norm") != 0) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != st->n_embd) return false;
    const size_t n_elems = static_cast<size_t>(ggml_nelements(t));
    const size_t old_sz  = st->rows.size();
    st->rows.resize(old_sz + n_elems);
    ggml_backend_tensor_get(t, st->rows.data() + old_sz, 0, n_elems * sizeof(float));
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <mmproj.gguf> [n_ctx=8192] [n_batch=512] [n_gpu_layers=99]\n", argv[0]);
        return 1;
    }
    const char * model_path  = argv[1];
    const char * mmproj_path = argv[2];
    const int32_t n_ctx      = argc > 3 ? std::atoi(argv[3]) : 8192;
    const int32_t n_batch    = argc > 4 ? std::atoi(argv[4]) : 512;
    const int32_t n_gpu      = argc > 5 ? std::atoi(argv[5]) : 99;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { llama_backend_free(); return 1; }

    CaptureState cap;
    cap.n_embd = llama_model_n_embd(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(n_batch);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // Phase 0: Embeddings-only mode skips the 2560x151,936 (388.9M MAC/tok) lm_head matmul.
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cparams.cb_eval = cb_eval_result_norm;
    cparams.cb_eval_user_data = &cap;
    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) { llama_model_free(model); llama_backend_free(); return 1; }

    mtmd_context_params vparams = mtmd_context_params_default();
    vparams.use_gpu = (n_gpu != 0);
    // Phase 0 (llama.cpp#29251): disable F16 ViT FlashAttn to eliminate 45.8x attn_out error;
    // gate image_max_tokens=512 so raw ViT patches S_v = 4*512 <= 2048 (<=256 MiB FP32 scratch).
    vparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    vparams.image_max_tokens = 512;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, model, vparams);
    if (!mctx) { llama_free(lctx); llama_model_free(model); llama_backend_free(); return 1; }

    llama_batch_ext * batch = llama_batch_ext_init(lctx);
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    constexpr llama_token ACTOR_TOKEN = 151669;

    std::printf("READY\n");
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        std::istringstream iss(line);
        std::string img_path, out_path, instr;
        if (!std::getline(iss, img_path, '\t') ||
            !std::getline(iss, out_path, '\t') ||
            !std::getline(iss, instr)) {
            std::printf("ERR parse\n"); std::fflush(stdout); continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        // Phase 0: full clear before M-RoPE image chunks (never partial seq_rm across images).
        llama_memory_clear(llama_get_memory(lctx), false);

        mtmd_helper_bitmap_wrapper bmp_wrap = mtmd_helper_bitmap_init_from_file(mctx, img_path.c_str(), false, opt);
        if (!bmp_wrap.bitmap) {
            if (bmp_wrap.video_ctx) mtmd_helper_video_free(bmp_wrap.video_ctx);
            std::printf("ERR bitmap\n"); std::fflush(stdout); continue;
        }

        const std::string prompt = std::string("<|im_start|>user\n") + mtmd_default_marker() +
            "Locate the UI element: " + instr + "<|im_end|>\n<|im_start|>assistant\n";
        mtmd_input_text inp_text = { prompt.c_str(), prompt.size(), true, true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bmp_arr[1] = { bmp_wrap.bitmap };
        const int32_t tok_rc = mtmd_tokenize(mctx, chunks, &inp_text, bmp_arr, 1);
        mtmd_bitmap_free(bmp_wrap.bitmap);
        if (bmp_wrap.video_ctx) mtmd_helper_video_free(bmp_wrap.video_ctx);
        if (tok_rc != 0) {
            mtmd_input_chunks_free(chunks);
            std::printf("ERR tokenize %d\n", tok_rc); std::fflush(stdout); continue;
        }

        int32_t grid_w = 0, grid_h = 0, vis_start = 0, vis_count = 0, tok_cursor = 0;
        const size_t n_chunks = mtmd_input_chunks_size(chunks);
        for (size_t i = 0; i < n_chunks; ++i) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            const size_t ch_n = mtmd_input_chunk_get_n_tokens(ch);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
                vis_start = tok_cursor;
                vis_count = static_cast<int32_t>(ch_n);
                for (size_t k = 0; k < ch_n; ++k) {
                    const mtmd_decoder_pos dp = mtmd_image_tokens_get_decoder_pos(it, 0, k);
                    grid_w = std::max(grid_w, static_cast<int32_t>(dp.x) + 1);
                    grid_h = std::max(grid_h, static_cast<int32_t>(dp.y) + 1);
                }
            }
            tok_cursor += static_cast<int32_t>(ch_n);
        }

        cap.rows.clear();
        cap.rows.reserve(static_cast<size_t>(tok_cursor + 1) * static_cast<size_t>(cap.n_embd));
        cap.capturing = true;

        llama_pos n_past = 0;
        const int32_t ev_rc = mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, n_batch, false, &n_past);
        mtmd_input_chunks_free(chunks);
        if (ev_rc != 0) {
            cap.capturing = false;
            std::printf("ERR eval_chunks %d\n", ev_rc); std::fflush(stdout); continue;
        }
        const size_t prompt_rows = cap.rows.size() / static_cast<size_t>(cap.n_embd);

        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, ACTOR_TOKEN);
        llama_batch_ext_set_pos(batch, idx, &n_past);
        llama_batch_ext_set_output_logits(batch, idx, true);
        const int32_t dec_rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        cap.capturing = false;
        if (dec_rc != 0) {
            std::printf("ERR decode_actor %d\n", dec_rc); std::fflush(stdout); continue;
        }

        const size_t total_rows = cap.rows.size() / static_cast<size_t>(cap.n_embd);
        if (prompt_rows != static_cast<size_t>(tok_cursor) || vis_count <= 0 || grid_h * grid_w != vis_count || total_rows <= prompt_rows || static_cast<size_t>(vis_start + vis_count) > prompt_rows) {
            std::printf("ERR shape %zu %zu %d %d\n", total_rows, prompt_rows, vis_start, vis_count);
            std::fflush(stdout); continue;
        }

        const int32_t header[4] = { grid_h, grid_w, vis_count, cap.n_embd };
        const float * actor_ptr = cap.rows.data() + (total_rows - 1) * static_cast<size_t>(cap.n_embd);
        const float * vis_ptr   = cap.rows.data() + static_cast<size_t>(vis_start) * static_cast<size_t>(cap.n_embd);

        std::ofstream ofs(out_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(header), sizeof(header));
        ofs.write(reinterpret_cast<const char *>(actor_ptr), static_cast<std::streamsize>(cap.n_embd) * sizeof(float));
        ofs.write(reinterpret_cast<const char *>(vis_ptr), static_cast<std::streamsize>(vis_count) * cap.n_embd * sizeof(float));
        if (!ofs.good()) { std::printf("ERR write\n"); std::fflush(stdout); continue; }

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        std::printf("OK %d %d %d %d %lld\n", grid_h, grid_w, vis_count, tok_cursor + 1, static_cast<long long>(ms));
        std::fflush(stdout);
    }

    llama_batch_ext_free(batch);
    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
