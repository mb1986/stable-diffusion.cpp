#ifndef __SD_MODEL_DIFFUSION_MOSS_IMAGE_HPP__
#define __SD_MODEL_DIFFUSION_MOSS_IMAGE_HPP__

#include <algorithm>
#include <array>
#include <cinttypes>
#include <tuple>

#include "core/pe_cache.h"

#include "model/common/ggml_block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

namespace MOSSImage {
    struct MOSSImageConfig {
        int64_t dim      = 3072;
        int64_t ffn_dim  = 8192;
        int64_t text_dim = 4096;
        int64_t channels = 128;
        int64_t head_dim = 128;
        int64_t depth    = 42;
        int64_t freq_dim = 256;

        static MOSSImageConfig detect_from_weights(const String2TensorStorage& weights, const std::string& prefix) {
            MOSSImageConfig config;
            int64_t depth = 0;
            for (const auto& [name, tensor] : weights) {
                if (!starts_with(name, prefix + ".")) {
                    continue;
                }
                auto key = name.substr(prefix.size() + 1);
                if (key == "video_embedder.weight") {
                    config.channels = tensor.logical_ne0();
                    config.dim      = tensor.ne[1];
                } else if (key == "text_embedder.proj.weight") {
                    config.text_dim = tensor.logical_ne0();
                } else if (key == "layers.0.proj.ffn_down.weight") {
                    config.ffn_dim = tensor.logical_ne0();
                } else if (key == "layers.0.q_norm.weight") {
                    config.head_dim = tensor.ne[0];
                } else if (key == "time_embedding.0.weight") {
                    config.freq_dim = tensor.logical_ne0();
                }
                if (starts_with(key, "layers.")) {
                    depth = std::max<int64_t>(depth, std::stoi(key.substr(7)) + 1);
                }
            }
            if (depth) {
                config.depth = depth;
                LOG_VERBOSE("moss_image: dim = %" PRId64 ", ffn_dim = %" PRId64 ", depth = %" PRId64 ", head_dim = %" PRId64,
                            config.dim, config.ffn_dim, config.depth, config.head_dim);
            }
            return config;
        }
    };

    struct TextBlock : public GGMLBlock {
        MOSSImageConfig config;

        TextBlock(const MOSSImageConfig& config)
            : config(config) {
            blocks["norm1"]    = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["norm2"]    = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["q_norm"]   = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["k_norm"]   = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["qkv"]      = std::make_shared<Linear>(config.dim, config.dim * 3, true);
            blocks["proj"]     = std::make_shared<Linear>(config.dim, config.dim, true);
            blocks["ffn_up"]   = std::make_shared<Linear>(config.dim, config.ffn_dim, true);
            blocks["ffn_gate"] = std::make_shared<Linear>(config.dim, config.ffn_dim, true);
            blocks["ffn_down"] = std::make_shared<Linear>(config.ffn_dim, config.dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe) {
            auto c      = ctx->ggml_ctx;
            auto linear = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, h); };
            auto norm   = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<RMSNorm>(blocks[name])->forward(ctx, h); };
            auto y      = norm("norm1", x);
            auto qkv    = linear("qkv", y);
            auto split  = [&](int i) {
                // q/k feed rms_norm and v a permuted copy, which read these strided views in place.
                return ggml_view_4d(c, qkv, config.head_dim, config.dim / config.head_dim, x->ne[1], x->ne[2], config.head_dim * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * config.dim * qkv->nb[0]);
            };
            auto q = norm("q_norm", split(0));
            auto k = norm("k_norm", split(1));
            auto v = split(2);
            y      = Rope::attention(ctx, q, k, v, pe, nullptr, 1.f, false);
            y      = linear("proj", y);
            x      = ggml_add(c, x, y);
            y      = norm("norm2", x);
            y      = ggml_ext_situ(ctx, linear("ffn_up", y), linear("ffn_gate", y));
            y      = linear("ffn_down", y);
            return ggml_add(c, x, y);
        }
    };

    struct Block : public GGMLBlock {
        MOSSImageConfig config;

        Block(const MOSSImageConfig& config)
            : config(config) {
            blocks["norm1"]            = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["norm2"]            = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["q_norm"]           = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["k_norm"]           = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["proj.qkv"]         = std::make_shared<Linear>(config.dim, config.dim * 3, false);
            blocks["proj.o"]           = std::make_shared<Linear>(config.dim, config.dim, false);
            blocks["proj.ffn_up_gate"] = std::make_shared<Linear>(config.dim, config.ffn_dim * 2, false);
            blocks["proj.ffn_down"]    = std::make_shared<Linear>(config.ffn_dim, config.dim, false);
        }

        // Roped q and k as [head_dim, tokens, heads], v as [head_dim, heads, tokens, batch].
        std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*> qkv(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, const std::array<ggml_tensor*, 6>& mod) {
            auto c      = ctx->ggml_ctx;
            auto linear = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, h); };
            auto norm   = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<RMSNorm>(blocks[name])->forward(ctx, h); };
            auto y      = norm("norm1", x);
            y           = ggml_ext_modulate(ctx, y, mod[0], mod[1]);
            auto qkv    = linear("proj.qkv", y);
            auto split  = [&](int i) {
                return ggml_view_4d(c, qkv, config.head_dim, config.dim / config.head_dim, x->ne[1], x->ne[2],
                                    config.head_dim * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * config.dim * qkv->nb[0]);
            };
            auto q = Rope::apply_rope(ctx, norm("q_norm", split(0)), pe, false);
            auto k = Rope::apply_rope(ctx, norm("k_norm", split(1)), pe, false);
            return {q, k, split(2)};
        }

        ggml_tensor* finish(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, const std::array<ggml_tensor*, 6>& mod) {
            auto c       = ctx->ggml_ctx;
            auto linear  = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, h); };
            auto norm    = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<RMSNorm>(blocks[name])->forward(ctx, h); };
            auto part    = [&](int i) { return mod[i]; };
            auto y       = ggml_ext_attention_ext(ctx, q, k, v, config.dim / config.head_dim, nullptr, true, ctx->flash_attn_enabled);
            y            = linear("proj.o", y);
            y            = ggml_mul(c, y, part(2));
            x            = ggml_add(c, x, y);
            y            = norm("norm2", x);
            y            = ggml_ext_modulate(ctx, y, part(3), part(4));
            auto up_gate = linear("proj.ffn_up_gate", y);
            y            = ggml_ext_situ(ctx, up_gate);
            y            = linear("proj.ffn_down", y);
            y            = ggml_mul(c, y, part(5));
            return ggml_add(c, x, y);
        }

        // The image and text also attend to the reference keys and values of this block (Moss-Image-Edit).
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, const std::array<ggml_tensor*, 6>& mod, ggml_tensor* ref_k = nullptr, ggml_tensor* ref_v = nullptr) {
            auto [q, k, v] = qkv(ctx, x, pe, mod);
            if (ref_k != nullptr) {
                k = ggml_concat(ctx->ggml_ctx, k, ref_k, 1);
                v = ggml_concat(ctx->ggml_ctx, ggml_cont(ctx->ggml_ctx, v), ggml_cont(ctx->ggml_ctx, ref_v), 2);
            }
            return finish(ctx, x, q, k, v, mod);
        }

        // Reference tokens at t = 0 attend only to each other. Returns their next stream, or nullptr for the last
        // block, whose stream nothing reads.
        ggml_tensor* forward_ref(GGMLRunnerContext* ctx, ggml_tensor* r, ggml_tensor* pe, const std::array<ggml_tensor*, 6>& mod, ggml_tensor** ref_k, ggml_tensor** ref_v, bool last) {
            auto [q, k, v] = qkv(ctx, r, pe, mod);
            *ref_k         = k;
            *ref_v         = v;
            return last ? nullptr : finish(ctx, r, q, k, v, mod);
        }
    };

    // The references depend on neither the text, the image nor the timestep, so their per-layer keys and values are
    // computed by the first call of a sampling run and reused by every later one, cond and uncond alike.
    struct RefCache {
        enum class Mode {
            NONE,
            STORE,
            REUSE
        };
        Mode mode = Mode::NONE;
        std::string name;
        ggml_type type = GGML_TYPE_F32;
    };

    struct Model : public GGMLBlock {
        MOSSImageConfig config;

        Model(const MOSSImageConfig& config)
            : config(config) {
            blocks["video_embedder"]     = std::make_shared<Linear>(config.channels, config.dim, true);
            blocks["text_embedder.proj"] = std::make_shared<Linear>(config.text_dim, config.dim, true);
            for (int i = 0; i < 2; ++i) {
                blocks["text_embedder.blocks." + std::to_string(i)] = std::make_shared<TextBlock>(config);
            }
            blocks["time_embedding.0"]        = std::make_shared<Linear>(config.freq_dim, config.dim, true);
            blocks["time_embedding.2"]        = std::make_shared<Linear>(config.dim, config.dim, true);
            blocks["shared_block_modulation"] = std::make_shared<Linear>(config.dim, 6 * config.dim, true);
            blocks["video_head_modulation"]   = std::make_shared<Linear>(config.dim, 2 * config.dim, true);
            for (int64_t i = 0; i < config.depth; ++i) {
                blocks["layers." + std::to_string(i)] = std::make_shared<Block>(config);
            }
            blocks["final_norm_video"]   = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["final_linear_video"] = std::make_shared<Linear>(config.dim, config.channels, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* image,
                             ggml_tensor* time,
                             ggml_tensor* text,
                             ggml_tensor* pe,
                             const std::vector<int>& skip,
                             const std::vector<ggml_tensor*>& refs = {},
                             ggml_tensor* ref_time                 = nullptr,
                             ggml_tensor* ref_pe                   = nullptr,
                             const RefCache& cache                 = {}) {
            auto c            = ctx->ggml_ctx;
            auto linear       = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, h); };
            auto embed_time   = [&](ggml_tensor* t) { return linear("time_embedding.2", ggml_silu(c, linear("time_embedding.0", t))); };
            auto split_mod    = [&](ggml_tensor* mod) {
                std::array<ggml_tensor*, 6> parts;
                for (int i = 0; i < 6; ++i) {
                    parts[i] = ggml_ext_slice(ctx, mod, 0, i * config.dim, (i + 1) * config.dim);
                    if (ctx->graph != nullptr) {
                        ggml_build_forward_expand(ctx->graph, parts[i]);
                    }
                }
                return parts;
            };
            int64_t image_len = image->ne[0] * image->ne[1];
            auto x            = linear("video_embedder", DiT::patchify(ctx, image, 1, 1));
            text              = linear("text_embedder.proj", text);
            auto text_pe      = ggml_ext_slice(ctx, pe, 3, image_len, image_len + text->ne[1]);
            for (int i = 0; i < 2; ++i) {
                text = std::dynamic_pointer_cast<TextBlock>(blocks["text_embedder.blocks." + std::to_string(i)])->forward(ctx, text, text_pe);
            }
            time       = embed_time(time);
            auto mod   = linear("shared_block_modulation", time);
            auto head  = linear("video_head_modulation", time);
            auto parts = split_mod(mod);
            x          = ggml_concat(c, x, text, 1);

            ggml_tensor* r = nullptr;
            std::array<ggml_tensor*, 6> ref_parts{};
            for (auto ref : refs) {
                auto tokens = linear("video_embedder", DiT::patchify(ctx, ref, 1, 1));
                r           = r == nullptr ? tokens : ggml_concat(c, r, tokens, 1);
            }
            if (r != nullptr) {
                ref_parts = split_mod(linear("shared_block_modulation", embed_time(ref_time)));
            }

            for (int64_t i = 0; i < config.depth; ++i) {
                auto block              = std::dynamic_pointer_cast<Block>(blocks["layers." + std::to_string(i)]);
                const std::string group = "moss_image.layers." + std::to_string(i);
                const std::string layer = cache.name + "." + std::to_string(i);
                ggml_tensor* ref_k      = nullptr;
                ggml_tensor* ref_v      = nullptr;
                if (cache.mode == RefCache::Mode::REUSE) {
                    auto load = [&](const char* name) {
                        auto t = ctx->load_cache_tensor(layer + "." + name);
                        GGML_ASSERT(t != nullptr);
                        return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32);
                    };
                    ref_k = load("k");
                    ref_v = load("v");
                } else if (r != nullptr) {
                    r = block->forward_ref(ctx, r, ref_pe, ref_parts, &ref_k, &ref_v, i == config.depth - 1);
                    sd::ggml_graph_cut::mark_graph_cut(r, group, "ref");
                    if (cache.mode == RefCache::Mode::STORE) {
                        auto persist = [&](ggml_tensor* t, const char* name) {
                            auto copy = ggml_cast(c, t, cache.type);
                            sd::ggml_graph_cut::mark_graph_cut(copy, group, std::string("ref_") + name);
                            ctx->persist_cache_tensor(layer + "." + name, copy);
                        };
                        persist(ref_k, "k");
                        persist(ref_v, "v");
                    }
                }
                if (std::find(skip.begin(), skip.end(), i) == skip.end()) {
                    x = block->forward(ctx, x, pe, parts, ref_k, ref_v);
                    sd::ggml_graph_cut::mark_graph_cut(x, group, "x");
                }
            }
            x          = ggml_ext_slice(ctx, x, 1, 0, image_len);
            x          = std::dynamic_pointer_cast<RMSNorm>(blocks["final_norm_video"])->forward(ctx, x);
            auto shift = ggml_ext_slice(ctx, head, 0, 0, config.dim);
            auto scale = ggml_ext_slice(ctx, head, 0, config.dim, 2 * config.dim);
            x          = ggml_ext_modulate(ctx, x, shift, scale);
            x          = linear("final_linear_video", x);
            return DiT::unpatchify(ctx, x, image->ne[1], image->ne[0], 1, 1);
        }
    };

    struct MOSSImageRunner : public DiffusionModelRunner {
        sd::PECache pe_cache_;
        MOSSImageConfig config;
        Model model;
        std::vector<float> time_data, ref_time_data;
        bool ref_cache_disabled = false;

        MOSSImageRunner(ggml_backend_t backend, const String2TensorStorage& weights, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager), config(MOSSImageConfig::detect_from_weights(weights, prefix)), model(config) {
            model.init(params_ctx, weights, prefix);
        }

        std::string get_desc() override { return "MOSS-Image"; }
        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        bool has_ref_cache(const RefCache& cache, int64_t ref_len) {
            const int64_t heads = config.dim / config.head_dim;
            for (int64_t i = 0; i < config.depth; ++i) {
                const auto name = cache.name + "." + std::to_string(i);
                auto k          = get_cache_tensor_by_name(name + ".k");
                auto v          = get_cache_tensor_by_name(name + ".v");
                if (k == nullptr || v == nullptr || k->type != cache.type || v->type != cache.type ||
                    k->ne[0] != config.head_dim || k->ne[1] != ref_len || k->ne[2] != heads || k->ne[3] != 1 ||
                    v->ne[0] != config.head_dim || v->ne[1] != heads || v->ne[2] != ref_len || v->ne[3] != 1) {
                    return false;
                }
            }
            return true;
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& inputs) override {
            if (!inputs.x || !inputs.context || !inputs.timesteps || inputs.context->empty()) {
                LOG_ERROR("MOSS-Image requires latents, timesteps and text features");
                return {};
            }
            std::vector<int> skip;
            if (auto extra = std::get_if<SkipLayerDiffusionExtra>(&inputs.extra)) {
                if (extra->skip_layers) {
                    skip = *extra->skip_layers;
                }
            }
            static const std::vector<sd::Tensor<float>> no_refs;
            const auto& ref_latents = inputs.ref_latents != nullptr && inputs.ref_image_params.pass_to_dit ? *inputs.ref_latents : no_refs;

            if (!runner_started()) {
                ref_cache_disabled = false;
            }
            RefCache cache;
            int64_t ref_len = 0;
            if (!ref_latents.empty() && !ref_cache_disabled) {
                uint64_t hash = 1469598103934665603ull;
                auto mix      = [&](const void* data, size_t size) {
                    for (size_t i = 0; i < size; ++i) {
                        hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 1099511628211ull;
                    }
                };
                for (const auto& ref : ref_latents) {
                    for (int64_t d : ref.shape()) {
                        mix(&d, sizeof(d));
                    }
                    mix(ref.values().data(), ref.values().size() * sizeof(float));
                    ref_len += ref.shape()[0] * ref.shape()[1];
                }
                char name[64];
                snprintf(name, sizeof(name), "moss_image.ref_kv.%016" PRIx64, hash);
                cache.name = name;
                cache.type = flash_attn_enabled ? GGML_TYPE_F16 : GGML_TYPE_F32;
                cache.mode = has_ref_cache(cache, ref_len) ? RefCache::Mode::REUSE : RefCache::Mode::STORE;
            }

            auto run = [&](const RefCache& active) {
                auto graph = [&]() {
                    auto gf   = new_graph_custom(65536);
                    auto x    = make_input(*inputs.x);
                    auto text = make_input(*inputs.context);
                    GGML_ASSERT(x->ne[3] == 1 && x->ne[2] == config.channels && text->ne[0] == config.text_dim);
                    int64_t h = x->ne[1], w = x->ne[0], nt = text->ne[1];
                    sd::PECacheKey pe_key("moss_image.pe");
                    pe_key.add(h).add(w).add(nt).add(config.head_dim).add(circular_x_enabled).add(circular_y_enabled);
                    auto pe = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                        Rope::Embedding embedding;
                        embedding.positions.append_image(static_cast<int>(h), static_cast<int>(w));
                        embedding.positions.images.back().height_axis = 2;
                        embedding.positions.images.back().width_axis  = 3;
                        embedding.positions.append_tokens(nt);
                        for (int64_t token = 0; token < h * w + nt; ++token) {
                            float pos[4] = {0.f, float(token - h * w), 0.f, 0.f};
                            if (token < h * w) {
                                pos[1] = float(nt);
                                pos[2] = float(token / w) - float(h - 1) / 2.f;
                                pos[3] = float(token % w) - float(w - 1) / 2.f;
                            }
                            embedding.ids.push_back({pos[0], pos[1], pos[2], pos[3]});
                        }
                        embedding.values = Rope::embed_nd(embedding.ids, 1, 10000.f, std::vector<int>(4, static_cast<int>(config.head_dim / 4)), embedding.layout, &embedding.frequencies);
                        auto values      = finish_rope_pe(std::move(embedding));
                        return sd::Tensor<float>({2, 2, config.head_dim / 2, h * w + nt}, std::move(values));
                    }));
                    time_data.resize(config.freq_dim);
                    for (int64_t i = 0; i < config.freq_dim / 2; ++i) {
                        double angle                       = inputs.timesteps->values()[0] * std::pow(10000.0, -double(i) / double(config.freq_dim / 2));
                        time_data[i]                       = float(std::cos(angle));
                        time_data[i + config.freq_dim / 2] = float(std::sin(angle));
                    }
                    auto time = ggml_new_tensor_3d(compute_ctx, GGML_TYPE_F32, config.freq_dim, 1, 1);
                    set_backend_tensor_data(time, time_data.data());

                    // Reference image i sits at (i + 1, 0, rows and columns centered), at t = 0.
                    std::vector<ggml_tensor*> refs;
                    ggml_tensor* ref_pe   = nullptr;
                    ggml_tensor* ref_time = nullptr;
                    if (!ref_latents.empty() && active.mode != RefCache::Mode::REUSE) {
                        sd::PECacheKey ref_pe_key("moss_image.ref_pe");
                        ref_pe_key.add(config.head_dim).add(circular_x_enabled).add(circular_y_enabled);
                        int64_t len = 0;
                        for (const auto& latent : ref_latents) {
                            auto ref = make_input(latent);
                            GGML_ASSERT(ref->ne[3] == 1 && ref->ne[2] == config.channels);
                            ref_pe_key.add(ref->ne[1]).add(ref->ne[0]);
                            len += ref->ne[0] * ref->ne[1];
                            refs.push_back(ref);
                        }
                        ref_pe = make_input(pe_cache_.get_or_create(ref_pe_key, [&]() {
                            Rope::Embedding embedding;
                            for (size_t i = 0; i < refs.size(); ++i) {
                                int64_t rh = refs[i]->ne[1], rw = refs[i]->ne[0];
                                embedding.positions.append_image(static_cast<int>(rh), static_cast<int>(rw));
                                embedding.positions.images.back().height_axis = 2;
                                embedding.positions.images.back().width_axis  = 3;
                                for (int64_t token = 0; token < rh * rw; ++token) {
                                    embedding.ids.push_back({float(i + 1), 0.f, float(token / rw) - float(rh - 1) / 2.f, float(token % rw) - float(rw - 1) / 2.f});
                                }
                            }
                            embedding.values = Rope::embed_nd(embedding.ids, 1, 10000.f, std::vector<int>(4, static_cast<int>(config.head_dim / 4)), embedding.layout, &embedding.frequencies);
                            auto values      = finish_rope_pe(std::move(embedding));
                            return sd::Tensor<float>({2, 2, config.head_dim / 2, len}, std::move(values));
                        }));
                        ref_time_data.assign(config.freq_dim, 0.f);
                        std::fill(ref_time_data.begin(), ref_time_data.begin() + config.freq_dim / 2, 1.f);
                        ref_time = ggml_new_tensor_3d(compute_ctx, GGML_TYPE_F32, config.freq_dim, 1, 1);
                        set_backend_tensor_data(ref_time, ref_time_data.data());
                    }

                    auto ctx = get_context(gf);
                    ggml_build_forward_expand(gf, model.forward(&ctx, x, time, text, pe, skip, refs, ref_time, ref_pe, active));
                    return gf;
                };
                return restore_trailing_singleton_dims(GGMLRunner::compute(graph, n_threads, false), inputs.x->dim());
            };

            auto result = run(cache);
            if (result.empty() && last_compute_status() == GGML_STATUS_ALLOC_FAILED &&
                (cache.mode != RefCache::Mode::NONE || has_cache_tensors())) {
                free_cache_ctx_and_buffer();
                ref_cache_disabled = true;
                LOG_WARN("MOSS-Image: insufficient memory for the reference cache; recomputing the references every step of this sampling run");
                return run(RefCache{});
            }
            if (!result.empty() && cache.mode == RefCache::Mode::STORE) {
                if (!has_ref_cache(cache, ref_len)) {
                    free_cache_ctx_and_buffer();
                    ref_cache_disabled = true;
                    LOG_WARN("MOSS-Image: incomplete reference cache; disabling it for this sampling run");
                } else {
                    LOG_INFO("MOSS-Image: cached the keys and values of %" PRId64 " reference tokens (%s)", ref_len, ggml_type_name(cache.type));
                }
            }
            return result;
        }
    };
}  // namespace MOSSImage

#endif  // __SD_MODEL_DIFFUSION_MOSS_IMAGE_HPP__
