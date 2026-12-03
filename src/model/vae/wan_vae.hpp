#ifndef __SD_MODEL_VAE_WAN_VAE_HPP__
#define __SD_MODEL_VAE_WAN_VAE_HPP__

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include "core/ggml_extend_backend.h"
#include "core/ggml_tensor_utils.h"
#include "ggml-alloc.h"

#include "model/common/block.hpp"
#include "model/vae/vae.hpp"
#include "model_loader.h"

namespace WAN {

    constexpr int CACHE_T = 2;

    inline int64_t attention_chunk_elements = int64_t(1) << 28;

    class CausalConv3d : public GGMLBlock {
    protected:
        int64_t in_channels;
        int64_t out_channels;
        std::tuple<int, int, int> kernel_size;
        std::tuple<int, int, int> stride;
        std::tuple<int, int, int> padding;
        std::tuple<int, int, int> dilation;
        bool bias;
        float scale = 1.f;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            auto weight = tensor_storage_map.find(prefix + "weight");
            if (weight != tensor_storage_map.end() && weight->second.ne[2] == 1 &&
                weight->second.ne[3] == in_channels * out_channels) {
                // Image VAE exports may retain Conv3d weights with a singleton temporal kernel.
                std::get<0>(kernel_size) = 1;
                std::get<0>(padding)     = 0;
            }
            params["weight"] = ggml_new_tensor_4d(ctx,
                                                  GGML_TYPE_F16,
                                                  std::get<2>(kernel_size),
                                                  std::get<1>(kernel_size),
                                                  std::get<0>(kernel_size),
                                                  in_channels * out_channels);
            if (bias) {
                params["bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
            }
        }

    public:
        CausalConv3d(int64_t in_channels,
                     int64_t out_channels,
                     std::tuple<int, int, int> kernel_size,
                     std::tuple<int, int, int> stride   = {1, 1, 1},
                     std::tuple<int, int, int> padding  = {0, 0, 0},
                     std::tuple<int, int, int> dilation = {1, 1, 1},
                     bool bias                          = true)
            : in_channels(in_channels),
              out_channels(out_channels),
              kernel_size(std::move(kernel_size)),
              stride(std::move(stride)),
              padding(std::move(padding)),
              dilation(std::move(dilation)),
              bias(bias) {}

        void set_scale(float scale_value) {
            scale = scale_value;
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cache_x = nullptr) {
            // x: [N*IC, ID, IH, IW]
            // result: x: [N*OC, ID, IH, IW]
            ggml_tensor* w = params["weight"];
            ggml_tensor* b = nullptr;
            if (bias) {
                b = params["bias"];
            }

            int lp0 = std::get<2>(padding);
            int rp0 = std::get<2>(padding);
            int lp1 = std::get<1>(padding);
            int rp1 = std::get<1>(padding);
            int lp2 = 2 * std::get<0>(padding);
            int rp2 = 0;

            if (cache_x != nullptr && lp2 > 0) {
                x = ggml_concat(ctx->ggml_ctx, cache_x, x, 2);
                lp2 -= (int)cache_x->ne[2];
            }

            x = ggml_ext_pad_ext(ctx, x, lp0, rp0, lp1, rp1, lp2, rp2, 0, 0, ctx->circular_x_enabled, ctx->circular_y_enabled);
            return ggml_ext_conv_3d(ctx, x, w, b, in_channels,
                                    std::get<2>(stride), std::get<1>(stride), std::get<0>(stride),
                                    0, 0, 0,
                                    std::get<2>(dilation), std::get<1>(dilation), std::get<0>(dilation),
                                    false, ctx->conv3d_direct_enabled, scale, true);
        }
    };

    class RMS_norm : public UnaryBlock {
    protected:
        int64_t dim;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            ggml_type wtype = GGML_TYPE_F32;
            auto iter       = tensor_storage_map.find(prefix + "gamma");
            if (iter != tensor_storage_map.end()) {
                params["gamma"] = ggml_new_tensor(ctx, wtype, iter->second.n_dims, &iter->second.ne[0]);
            } else {
                params["gamma"] = ggml_new_tensor_1d(ctx, wtype, dim);
            }
        }

    public:
        RMS_norm(int64_t dim)
            : dim(dim) {}

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            // x: [N*IC, ID, IH, IW], IC == dim
            // assert N == 1

            ggml_tensor* w = params["gamma"];
            w              = ggml_reshape_1d(ctx->ggml_ctx, w, ggml_nelements(w));
            auto h         = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 3, 0, 1, 2));  // [ID, IH, IW, N*IC]
            h              = ggml_rms_norm(ctx->ggml_ctx, h, 1e-12f);
            h              = ggml_mul(ctx->ggml_ctx, h, w);
            h              = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, h, 1, 2, 3, 0));

            return h;
        }
    };

    class Conv2dBut3d : public Conv2d {
    public:
        using Conv2d::Conv2d;

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            ggml_tensor* x_swapped = ggml_permute(ctx->ggml_ctx, x, 0, 1, 3, 2);
            x_swapped              = ggml_cont(ctx->ggml_ctx, x_swapped);

            ggml_tensor* out = Conv2d::forward(ctx, x_swapped);

            ggml_tensor* out_swapped = ggml_permute(ctx->ggml_ctx, out, 0, 1, 3, 2);

            out_swapped = ggml_cont(ctx->ggml_ctx, out_swapped);

            return out_swapped;
        }
    };

    class Resample : public GGMLBlock {
    protected:
        int64_t dim;
        std::string mode;

    public:
        Resample(int64_t dim, const std::string& mode, bool wan2_2 = false, bool is_2D = false)
            : dim(dim), mode(mode) {
            if (mode == "upsample2d") {
                if (wan2_2) {
                    blocks["resample.1"] = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim, {3, 3}, {1, 1}, {1, 1}));
                } else {
                    blocks["resample.1"] = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim / 2, {3, 3}, {1, 1}, {1, 1}));
                }
            } else if (mode == "upsample3d") {
                if (wan2_2) {
                    blocks["resample.1"] = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim, {3, 3}, {1, 1}, {1, 1}));
                } else {
                    blocks["resample.1"] = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim / 2, {3, 3}, {1, 1}, {1, 1}));
                }
                if (is_2D) {
                    blocks["time_conv"] = std::make_shared<Conv2dBut3d>(dim, dim * 2, std::pair<int, int>{1, 1});
                } else {
                    blocks["time_conv"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(dim, dim * 2, {3, 1, 1}, {1, 1, 1}, {1, 0, 0}));
                }
            } else if (mode == "downsample2d") {
                blocks["resample.1"] = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim, {3, 3}, {2, 2}));
            } else if (mode == "downsample3d") {
                blocks["resample.1"] = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim, {3, 3}, {2, 2}));
                if (is_2D) {
                    blocks["time_conv"] = std::make_shared<Conv2dBut3d>(dim, dim, std::pair<int, int>{1, 1});
                } else {
                    blocks["time_conv"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(dim, dim, {3, 1, 1}, {2, 1, 1}, {0, 0, 0}));
                }
            } else if (mode == "none") {
                // nn.Identity()
            } else {
                GGML_ASSERT(false && "invalid mode");
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t b,
                             std::vector<ggml_tensor*>& feat_cache,
                             int& feat_idx,
                             int chunk_idx) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            int64_t c = x->ne[3] / b;
            int64_t t = x->ne[2];
            int64_t h = x->ne[1];
            int64_t w = x->ne[0];

            if (mode == "upsample3d") {
                if (feat_cache.size() > 0) {
                    int idx = feat_idx;
                    feat_idx += 1;
                    if (chunk_idx == 0) {
                        // feat_cache[idx] == nullptr, pass
                    } else {
                        auto time_conv = std::dynamic_pointer_cast<CausalConv3d>(blocks["time_conv"]);

                        auto cache_x = ggml_ext_slice(ctx, x, 2, -CACHE_T, x->ne[2]);
                        if (cache_x->ne[2] < 2 && feat_cache[idx] != nullptr) {  // chunk_idx >= 2
                            // cache last frame of last two chunk
                            cache_x = ggml_concat(ctx->ggml_ctx,
                                                  ggml_ext_slice(ctx, feat_cache[idx], 2, -1, feat_cache[idx]->ne[2]),
                                                  cache_x,
                                                  2);
                        }
                        if (chunk_idx == 1 && cache_x->ne[2] < 2) {  // Rep
                            cache_x = ggml_ext_pad_ext(ctx, cache_x, 0, 0, 0, 0, (int)cache_x->ne[2], 0, 0, 0);
                            // aka cache_x = torch.cat([torch.zeros_like(cache_x).to(cache_x.device),cache_x],dim=2)
                        }
                        if (chunk_idx == 1) {
                            x = time_conv->forward(ctx, x);
                        } else {
                            x = time_conv->forward(ctx, x, feat_cache[idx]);
                        }
                        feat_cache[idx] = cache_x;
                        x               = ggml_reshape_4d(ctx->ggml_ctx, x, w * h, t, c, 2);               // (2, c, t, h*w)
                        x               = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 3, 1, 2));  // (c, t, 2, h*w)
                        x               = ggml_reshape_4d(ctx->ggml_ctx, x, w, h, 2 * t, c);               // (c, t*2, h, w)
                    }
                }
            }

            t = x->ne[2];
            if (mode != "none") {
                auto resample_1 = std::dynamic_pointer_cast<Conv2d>(blocks["resample.1"]);

                x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 1, 3, 2));  // (t, c, h, w)
                if (mode == "upsample2d") {
                    x = ggml_upscale(ctx->ggml_ctx, x, 2, GGML_SCALE_MODE_NEAREST);
                } else if (mode == "upsample3d") {
                    x = ggml_upscale(ctx->ggml_ctx, x, 2, GGML_SCALE_MODE_NEAREST);
                } else if (mode == "downsample2d") {
                    x = ggml_ext_pad(ctx, x, 1, 1, 0, 0, ctx->circular_x_enabled, ctx->circular_y_enabled);
                } else if (mode == "downsample3d") {
                    x = ggml_ext_pad(ctx, x, 1, 1, 0, 0, ctx->circular_x_enabled, ctx->circular_y_enabled);
                }
                x = resample_1->forward(ctx, x);
                x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 1, 3, 2));  // (c, t, h, w)
            }

            if (mode == "downsample3d") {
                if (feat_cache.size() > 0) {
                    int idx = feat_idx;
                    if (feat_cache[idx] == nullptr) {
                        feat_cache[idx] = x;
                        feat_idx += 1;
                    } else {
                        auto time_conv = std::dynamic_pointer_cast<CausalConv3d>(blocks["time_conv"]);

                        auto cache_x    = ggml_ext_slice(ctx, x, 2, -1, x->ne[2]);
                        x               = ggml_concat(ctx->ggml_ctx,
                                                      ggml_ext_slice(ctx, feat_cache[idx], 2, -1, feat_cache[idx]->ne[2]),
                                                      x,
                                                      2);
                        x               = time_conv->forward(ctx, x);
                        feat_cache[idx] = cache_x;
                        feat_idx += 1;
                    }
                }
            }

            return x;
        }
    };

    class AvgDown3D : public GGMLBlock {
    protected:
        int64_t in_channels;
        int64_t out_channels;
        int factor_t;
        int factor_s;
        int factor;
        int64_t group_size;

    public:
        AvgDown3D(int64_t in_channels, int64_t out_channels, int factor_t, int factor_s = 1)
            : in_channels(in_channels), out_channels(out_channels), factor_t(factor_t), factor_s(factor_s) {
            factor = factor_t * factor_s * factor_s;
            GGML_ASSERT(in_channels * factor % out_channels == 0);
            group_size = in_channels * factor / out_channels;
        }
        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t B = 1) {
            // x: [B*IC, T, H, W]
            // return: [B*OC, T/factor_t, H/factor_s, W/factor_s]
            GGML_ASSERT(B == 1);
            int64_t C = x->ne[3];
            int64_t T = x->ne[2];
            int64_t H = x->ne[1];
            int64_t W = x->ne[0];

            int pad_t = (factor_t - T % factor_t) % factor_t;

            x = ggml_ext_pad_ext(ctx, x, 0, 0, 0, 0, pad_t, 0, 0, 0);
            T = x->ne[2];

            x = ggml_reshape_4d(ctx->ggml_ctx, x, W * H, factor_t, T / factor_t, C);                                                  // [C, T/factor_t, factor_t, H*W]
            x = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, x, 0, 2, 1, 3));                                                 // [C, factor_t, T/factor_t, H*W]
            x = ggml_reshape_4d(ctx->ggml_ctx, x, W, factor_s, (H / factor_s) * (T / factor_t), factor_t * C);                        // [C*factor_t, T/factor_t*H/factor_s, factor_s, W]
            x = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, x, 0, 2, 1, 3));                                                 // [C*factor_t, factor_s, T/factor_t*H/factor_s, W]
            x = ggml_reshape_4d(ctx->ggml_ctx, x, factor_s, W / factor_s, (H / factor_s) * (T / factor_t), factor_s * factor_t * C);  // [C*factor_t*factor_s, T/factor_t*H/factor_s, W/factor_s, factor_s]
            x = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, x, 1, 2, 0, 3));                                                 // [C*factor_t*factor_s, factor_s, T/factor_t*H/factor_s, W/factor_s]
            x = ggml_reshape_3d(ctx->ggml_ctx, x, (W / factor_s) * (H / factor_s) * (T / factor_t), group_size, out_channels);        // [out_channels, group_size, T/factor_t*H/factor_s*W/factor_s]

            x = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, x, 1, 0, 2, 3));  // [out_channels, T/factor_t*H/factor_s*W/factor_s, group_size]
            x = ggml_mean(ctx->ggml_ctx, x);                                           // [out_channels, T/factor_t*H/factor_s*W/factor_s, 1]
            x = ggml_reshape_4d(ctx->ggml_ctx, x, W / factor_s, H / factor_s, T / factor_t, out_channels);
            return x;
        }
    };

    class DupUp3D : public GGMLBlock {
    protected:
        int64_t in_channels;
        int64_t out_channels;
        int64_t factor_t;
        int64_t factor_s;
        int64_t factor;
        int64_t repeats;

    public:
        DupUp3D(int64_t in_channels, int64_t out_channels, int64_t factor_t, int64_t factor_s = 1)
            : in_channels(in_channels), out_channels(out_channels), factor_t(factor_t), factor_s(factor_s) {
            factor = factor_t * factor_s * factor_s;
            GGML_ASSERT(out_channels * factor % in_channels == 0);
            repeats = out_channels * factor / in_channels;
        }
        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             bool first_chunk = false,
                             int64_t B        = 1) {
            // x: [B*IC, T, H, W]
            // return: [B*OC, T/factor_t, H/factor_s, W/factor_s]
            GGML_ASSERT(B == 1);
            int64_t C = x->ne[3];
            int64_t T = x->ne[2];
            int64_t H = x->ne[1];
            int64_t W = x->ne[0];

            auto x_ = x;
            for (int64_t i = 1; i < repeats; i++) {
                x = ggml_concat(ctx->ggml_ctx, x, x_, 2);
            }

            C = out_channels;

            x = ggml_reshape_4d(ctx->ggml_ctx, x, W, H * T, factor_s, factor_s * factor_t * C);  // [C*factor_t*factor_s, factor_s, T*H, W]
            x = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, x, 2, 0, 1, 3));            // [C*factor_t*factor_s, T*H, W, factor_s]
            x = ggml_reshape_4d(ctx->ggml_ctx, x, factor_s * W, H * T, factor_s, factor_t * C);  // [C*factor_t, factor_s, T*H, W*factor_s]
            x = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, x, 0, 2, 1, 3));            // [C*factor_t, T*H, factor_s, W*factor_s]
            x = ggml_reshape_4d(ctx->ggml_ctx, x, factor_s * W * factor_s * H, T, factor_t, C);  // [C, factor_t, T, H*factor_s*W*factor_s]
            x = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, x, 0, 2, 1, 3));            // [C, T, factor_t, H*factor_s*W*factor_s]
            x = ggml_reshape_4d(ctx->ggml_ctx, x, factor_s * W, factor_s * H, factor_t * T, C);  // [C, T*factor_t, H*factor_s, W*factor_s]

            if (first_chunk) {
                x = ggml_ext_slice(ctx, x, 2, factor_t - 1, x->ne[2]);
            }

            return x;
        }
    };

    class ResidualBlock : public GGMLBlock {
    protected:
        int64_t in_dim;
        int64_t out_dim;
        bool is_2D;

    public:
        ResidualBlock(int64_t in_dim, int64_t out_dim, bool is_2D = false)
            : in_dim(in_dim), out_dim(out_dim), is_2D(is_2D) {
            blocks["residual.0"] = std::shared_ptr<GGMLBlock>(new RMS_norm(in_dim));
            // residual.1 is nn.SiLU()
            if (is_2D) {
                blocks["residual.2"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(in_dim, out_dim, {3, 3}, {1, 1}, {1, 1}));
            } else {
                blocks["residual.2"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(in_dim, out_dim, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
            }
            blocks["residual.3"] = std::shared_ptr<GGMLBlock>(new RMS_norm(out_dim));
            // residual.4 is nn.SiLU()
            // residual.5 is nn.Dropout()
            if (is_2D) {
                blocks["residual.6"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(out_dim, out_dim, {3, 3}, {1, 1}, {1, 1}));
            } else {
                blocks["residual.6"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(out_dim, out_dim, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
            }
            if (in_dim != out_dim) {
                if (is_2D) {
                    blocks["shortcut"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(in_dim, out_dim, {1, 1}));
                } else {
                    blocks["shortcut"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(in_dim, out_dim, {1, 1, 1}));
                }
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t b,
                             std::vector<ggml_tensor*>& feat_cache,
                             int& feat_idx) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            ggml_tensor* h = x;
            if (in_dim != out_dim) {
                if (is_2D) {
                    auto shortcut = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["shortcut"]);

                    h = shortcut->forward(ctx, x);
                } else {
                    auto shortcut = std::dynamic_pointer_cast<CausalConv3d>(blocks["shortcut"]);

                    h = shortcut->forward(ctx, x);
                }
            }

            for (int i = 0; i < 7; i++) {
                if (i == 0 || i == 3) {  // RMS_norm
                    auto layer = std::dynamic_pointer_cast<RMS_norm>(blocks["residual." + std::to_string(i)]);
                    x          = layer->forward(ctx, x);
                } else if (i == 2 || i == 6) {  // CausalConv3d
                    auto layer = std::dynamic_pointer_cast<CausalConv3d>(blocks["residual." + std::to_string(i)]);

                    if (feat_cache.size() > 0) {
                        int idx      = feat_idx;
                        auto cache_x = ggml_ext_slice(ctx, x, 2, -CACHE_T, x->ne[2]);
                        if (cache_x->ne[2] < 2 && feat_cache[idx] != nullptr) {
                            // cache last frame of last two chunk
                            cache_x = ggml_concat(ctx->ggml_ctx,
                                                  ggml_ext_slice(ctx, feat_cache[idx], 2, -1, feat_cache[idx]->ne[2]),
                                                  cache_x,
                                                  2);
                        }
                        if (is_2D) {
                            auto layer = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["residual." + std::to_string(i)]);

                            x = layer->forward(ctx, x);
                        } else {
                            x = layer->forward(ctx, x, feat_cache[idx]);
                        }
                        feat_cache[idx] = cache_x;
                        feat_idx += 1;
                    }
                } else if (i == 1 || i == 4) {
                    x = ggml_silu(ctx->ggml_ctx, x);
                } else {  // i == 5
                    // nn.Dropout(), ignore
                }
            }

            x = ggml_add(ctx->ggml_ctx, x, h);
            return x;
        }
    };

    class Down_ResidualBlock : public GGMLBlock {
    protected:
        int mult;
        bool down_flag;

    public:
        Down_ResidualBlock(int64_t in_dim,
                           int64_t out_dim,
                           int mult,
                           bool temperal_downsample = false,
                           bool down_flag           = false,
                           bool is_2D               = false)
            : mult(mult), down_flag(down_flag) {
            blocks["avg_shortcut"] = std::shared_ptr<GGMLBlock>(new AvgDown3D(in_dim, out_dim, temperal_downsample ? 2 : 1, down_flag ? 2 : 1));

            int i = 0;
            for (; i < mult; i++) {
                blocks["downsamples." + std::to_string(i)] = std::shared_ptr<GGMLBlock>(new ResidualBlock(in_dim, out_dim, is_2D));
                in_dim                                     = out_dim;
            }
            if (down_flag) {
                std::string mode                           = temperal_downsample ? "downsample3d" : "downsample2d";
                blocks["downsamples." + std::to_string(i)] = std::shared_ptr<GGMLBlock>(new Resample(out_dim, mode, true, is_2D));
                i++;
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t b,
                             std::vector<ggml_tensor*>& feat_cache,
                             int& feat_idx,
                             int chunk_idx) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            ggml_tensor* x_copy = x;

            auto avg_shortcut = std::dynamic_pointer_cast<AvgDown3D>(blocks["avg_shortcut"]);

            int i = 0;
            for (; i < mult; i++) {
                std::string block_name = "downsamples." + std::to_string(i);
                auto block             = std::dynamic_pointer_cast<ResidualBlock>(blocks[block_name]);

                x = block->forward(ctx, x, b, feat_cache, feat_idx);
            }

            if (down_flag) {
                std::string block_name = "downsamples." + std::to_string(i);
                auto block             = std::dynamic_pointer_cast<Resample>(blocks[block_name]);
                x                      = block->forward(ctx, x, b, feat_cache, feat_idx, chunk_idx);
            }

            auto shortcut = avg_shortcut->forward(ctx, x_copy, b);

            x = ggml_add(ctx->ggml_ctx, x, shortcut);

            return x;
        }
    };

    class Up_ResidualBlock : public GGMLBlock {
    protected:
        int mult;
        bool up_flag;

    public:
        Up_ResidualBlock(int64_t in_dim,
                         int64_t out_dim,
                         int mult,
                         bool temperal_upsample = false,
                         bool up_flag           = false,
                         bool is_2D             = false)
            : mult(mult), up_flag(up_flag) {
            if (up_flag) {
                blocks["avg_shortcut"] = std::shared_ptr<GGMLBlock>(new DupUp3D(in_dim, out_dim, temperal_upsample ? 2 : 1, up_flag ? 2 : 1));
            }

            int i = 0;
            for (; i < mult; i++) {
                blocks["upsamples." + std::to_string(i)] = std::shared_ptr<GGMLBlock>(new ResidualBlock(in_dim, out_dim, is_2D));
                in_dim                                   = out_dim;
            }
            if (up_flag) {
                std::string mode                         = temperal_upsample ? "upsample3d" : "upsample2d";
                blocks["upsamples." + std::to_string(i)] = std::shared_ptr<GGMLBlock>(new Resample(out_dim, mode, true, is_2D));
                i++;
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t b,
                             std::vector<ggml_tensor*>& feat_cache,
                             int& feat_idx,
                             int chunk_idx) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            ggml_tensor* x_copy = x;

            int i = 0;
            for (; i < mult; i++) {
                std::string block_name = "upsamples." + std::to_string(i);
                auto block             = std::dynamic_pointer_cast<ResidualBlock>(blocks[block_name]);

                x = block->forward(ctx, x, b, feat_cache, feat_idx);
            }

            if (up_flag) {
                std::string block_name = "upsamples." + std::to_string(i);
                auto block             = std::dynamic_pointer_cast<Resample>(blocks[block_name]);
                x                      = block->forward(ctx, x, b, feat_cache, feat_idx, chunk_idx);

                auto avg_shortcut = std::dynamic_pointer_cast<DupUp3D>(blocks["avg_shortcut"]);
                auto shortcut     = avg_shortcut->forward(ctx, x_copy, chunk_idx == 0, b);

                x = ggml_add(ctx->ggml_ctx, x, shortcut);
            }

            return x;
        }
    };

    class AttentionBlock : public GGMLBlock {
    protected:
        int64_t dim;

    public:
        AttentionBlock(int64_t dim)
            : dim(dim) {
            blocks["norm"]   = std::shared_ptr<GGMLBlock>(new RMS_norm(dim));
            blocks["to_qkv"] = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim * 3, {1, 1}));
            blocks["proj"]   = std::shared_ptr<GGMLBlock>(new Conv2d(dim, dim, {1, 1}));
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t b) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            auto norm   = std::dynamic_pointer_cast<RMS_norm>(blocks["norm"]);
            auto to_qkv = std::dynamic_pointer_cast<Conv2d>(blocks["to_qkv"]);
            auto proj   = std::dynamic_pointer_cast<Conv2d>(blocks["proj"]);

            auto identity = x;

            x = norm->forward(ctx, x);

            x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 1, 3, 2));  // (t, c, h, w)

            const int64_t n = x->ne[3];
            const int64_t c = x->ne[2];
            const int64_t h = x->ne[1];
            const int64_t w = x->ne[0];

            auto qkv     = to_qkv->forward(ctx, x);
            auto qkv_vec = ggml_ext_chunk(ctx, qkv, 3, 2);

            auto q = qkv_vec[0];
            q      = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, q, 2, 0, 1, 3));  // [t, h, w, c]
            q      = ggml_reshape_3d(ctx->ggml_ctx, q, c, h * w, n);                  // [t, h * w, c]

            auto k = qkv_vec[1];
            k      = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, k, 2, 0, 1, 3));  // [t, h, w, c]
            k      = ggml_reshape_3d(ctx->ggml_ctx, k, c, h * w, n);                  // [t, h * w, c]

            auto v = qkv_vec[2];
            v      = ggml_reshape_3d(ctx->ggml_ctx, v, h * w, c, n);  // [t, c, h * w]

            v = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, v, 1, 0, 2, 3));  // [t, h * w, c]

            // One head over the whole frame: without flash attention the scores of a 2048x2048 Wan 2.1 image
            // alone take 16 GiB, so large frames attend in query chunks.
            const int64_t tokens = h * w;
            const int64_t chunk  = std::max<int64_t>((tokens + 63) / 64, attention_chunk_elements / (tokens * n));
            if (chunk >= tokens) {
                x = ggml_ext_attention_ext(ctx, q, k, v, 1, nullptr, false, ctx->flash_attn_enabled);  // [t, h * w, c]
            } else {
                x = nullptr;
                for (int64_t start = 0; start < tokens; start += chunk) {
                    auto q_rows = ggml_ext_cont(ctx,
                                                ggml_view_3d(ctx->ggml_ctx, q, c, std::min(chunk, tokens - start), n,
                                                             q->nb[1], q->nb[2], start * q->nb[1]));
                    auto rows   = ggml_ext_attention_ext(ctx, q_rows, k, v, 1, nullptr, false, ctx->flash_attn_enabled);
                    x           = x == nullptr ? rows : ggml_concat(ctx->ggml_ctx, x, rows, 1);
                }
            }

            x = ggml_ext_cont(ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));  // [t, c, h * w]
            x = ggml_reshape_4d(ctx->ggml_ctx, x, w, h, c, n);                   // [t, c, h, w]

            x = proj->forward(ctx, x);

            x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 1, 3, 2));  // (c, t, h, w)

            x = ggml_add(ctx->ggml_ctx, x, identity);
            return x;
        }
    };

    class Encoder3d : public GGMLBlock {
    protected:
        bool wan2_2;
        int64_t in_channels;
        int64_t dim;
        int64_t z_dim;
        std::vector<int> dim_mult;
        int num_res_blocks;
        std::vector<bool> temperal_downsample;
        bool is_2D = false;

    public:
        Encoder3d(int64_t dim                           = 128,
                  int64_t z_dim                         = 4,
                  int64_t in_channels                   = 3,
                  std::vector<int> dim_mult             = {1, 2, 4, 4},
                  int num_res_blocks                    = 2,
                  std::vector<bool> temperal_downsample = {false, true, true},
                  bool wan2_2                           = false,
                  bool is_2D                            = false)
            : in_channels(in_channels),
              dim(dim),
              z_dim(z_dim),
              dim_mult(dim_mult),
              num_res_blocks(num_res_blocks),
              temperal_downsample(temperal_downsample),
              wan2_2(wan2_2),
              is_2D(is_2D) {
            // attn_scales is always []
            std::vector<int64_t> dims = {dim};
            for (int u : dim_mult) {
                dims.push_back(dim * u);
            }

            if (is_2D) {
                blocks["conv1"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(in_channels, dims[0], {3, 3}, {1, 1}, {1, 1}));
            } else {
                blocks["conv1"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(in_channels, dims[0], {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
            }

            int index = 0;
            int64_t in_dim;
            int64_t out_dim;
            for (int i = 0; i < dims.size() - 1; i++) {
                in_dim  = dims[i];
                out_dim = dims[i + 1];
                if (wan2_2) {
                    bool t_down_flag = i < temperal_downsample.size() ? temperal_downsample[i] : false;
                    auto block       = std::shared_ptr<GGMLBlock>(new Down_ResidualBlock(in_dim,
                                                                                         out_dim,
                                                                                         num_res_blocks,
                                                                                         t_down_flag,
                                                                                         i != dim_mult.size() - 1,
                                                                                         is_2D));

                    blocks["downsamples." + std::to_string(index++)] = block;
                } else {
                    for (int j = 0; j < num_res_blocks; j++) {
                        auto block                                       = std::shared_ptr<GGMLBlock>(new ResidualBlock(in_dim, out_dim, is_2D));
                        blocks["downsamples." + std::to_string(index++)] = block;
                        in_dim                                           = out_dim;
                    }

                    if (i != dim_mult.size() - 1) {
                        std::string mode                                 = temperal_downsample[i] ? "downsample3d" : "downsample2d";
                        auto block                                       = std::shared_ptr<GGMLBlock>(new Resample(out_dim, mode));
                        blocks["downsamples." + std::to_string(index++)] = block;
                    }
                }
            }

            blocks["middle.0"] = std::shared_ptr<GGMLBlock>(new ResidualBlock(out_dim, out_dim, is_2D));
            blocks["middle.1"] = std::shared_ptr<GGMLBlock>(new AttentionBlock(out_dim));
            blocks["middle.2"] = std::shared_ptr<GGMLBlock>(new ResidualBlock(out_dim, out_dim, is_2D));

            blocks["head.0"] = std::shared_ptr<GGMLBlock>(new RMS_norm(out_dim));
            // head.1 is nn.SiLU()
            if (is_2D) {
                blocks["head.2"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(out_dim, z_dim, {3, 3}, {1, 1}, {1, 1}));
            } else {
                blocks["head.2"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(out_dim, z_dim, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t b,
                             std::vector<ggml_tensor*>& feat_cache,
                             int& feat_idx,
                             int chunk_idx) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            auto conv1    = std::dynamic_pointer_cast<CausalConv3d>(blocks["conv1"]);
            auto middle_0 = std::dynamic_pointer_cast<ResidualBlock>(blocks["middle.0"]);
            auto middle_1 = std::dynamic_pointer_cast<AttentionBlock>(blocks["middle.1"]);
            auto middle_2 = std::dynamic_pointer_cast<ResidualBlock>(blocks["middle.2"]);
            auto head_0   = std::dynamic_pointer_cast<RMS_norm>(blocks["head.0"]);
            auto head_2   = std::dynamic_pointer_cast<CausalConv3d>(blocks["head.2"]);

            // conv1
            if (is_2D) {
                auto conv1 = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["conv1"]);
                x          = conv1->forward(ctx, x);
            } else if (feat_cache.size() > 0) {
                int idx      = feat_idx;
                auto cache_x = ggml_ext_slice(ctx, x, 2, -CACHE_T, x->ne[2]);
                if (cache_x->ne[2] < 2 && feat_cache[idx] != nullptr) {
                    // cache last frame of last two chunk
                    cache_x = ggml_concat(ctx->ggml_ctx,
                                          ggml_ext_slice(ctx, feat_cache[idx], 2, -1, feat_cache[idx]->ne[2]),
                                          cache_x,
                                          2);
                }

                x               = conv1->forward(ctx, x, feat_cache[idx]);
                feat_cache[idx] = cache_x;
                feat_idx += 1;
            } else {
                x = conv1->forward(ctx, x);
            }
            // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.encoder.prelude", "x");

            // downsamples
            std::vector<int64_t> dims = {dim};
            for (int u : dim_mult) {
                dims.push_back(dim * u);
            }
            int index = 0;
            for (int i = 0; i < dims.size() - 1; i++) {
                if (wan2_2) {
                    auto layer = std::dynamic_pointer_cast<Down_ResidualBlock>(blocks["downsamples." + std::to_string(index++)]);

                    x = layer->forward(ctx, x, b, feat_cache, feat_idx, chunk_idx);
                } else {
                    for (int j = 0; j < num_res_blocks; j++) {
                        auto layer = std::dynamic_pointer_cast<ResidualBlock>(blocks["downsamples." + std::to_string(index++)]);

                        x = layer->forward(ctx, x, b, feat_cache, feat_idx);
                    }

                    if (i != dim_mult.size() - 1) {
                        auto layer = std::dynamic_pointer_cast<Resample>(blocks["downsamples." + std::to_string(index++)]);

                        x = layer->forward(ctx, x, b, feat_cache, feat_idx, chunk_idx);
                    }
                }
                // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.encoder.down." + std::to_string(i), "x");
            }

            // middle
            x = middle_0->forward(ctx, x, b, feat_cache, feat_idx);
            x = middle_1->forward(ctx, x, b);
            x = middle_2->forward(ctx, x, b, feat_cache, feat_idx);
            // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.encoder.mid", "x");

            // head
            x = head_0->forward(ctx, x);
            x = ggml_silu(ctx->ggml_ctx, x);
            if (is_2D) {
                auto head_2 = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["head.2"]);
                x           = head_2->forward(ctx, x);
            } else if (feat_cache.size() > 0) {
                int idx      = feat_idx;
                auto cache_x = ggml_ext_slice(ctx, x, 2, -CACHE_T, x->ne[2]);
                if (cache_x->ne[2] < 2 && feat_cache[idx] != nullptr) {
                    // cache last frame of last two chunk
                    cache_x = ggml_concat(ctx->ggml_ctx,
                                          ggml_ext_slice(ctx, feat_cache[idx], 2, -1, feat_cache[idx]->ne[2]),
                                          cache_x,
                                          2);
                }

                x               = head_2->forward(ctx, x, feat_cache[idx]);
                feat_cache[idx] = cache_x;
                feat_idx += 1;
            } else {
                x = head_2->forward(ctx, x);
            }

            return x;
        }
    };

    class Decoder3d : public GGMLBlock {
    protected:
        bool wan2_2;
        int64_t out_channels;
        int64_t dim;
        int64_t z_dim;
        std::vector<int> dim_mult;
        int num_res_blocks;
        std::vector<bool> temperal_upsample;
        bool is_2D = false;

    public:
        Decoder3d(int64_t dim                         = 128,
                  int64_t z_dim                       = 4,
                  int64_t out_channels                = 3,
                  std::vector<int> dim_mult           = {1, 2, 4, 4},
                  int num_res_blocks                  = 2,
                  std::vector<bool> temperal_upsample = {true, true, false},
                  bool wan2_2                         = false,
                  bool is_2D                          = false)
            : out_channels(out_channels),
              dim(dim),
              z_dim(z_dim),
              dim_mult(dim_mult),
              num_res_blocks(num_res_blocks),
              temperal_upsample(temperal_upsample),
              wan2_2(wan2_2),
              is_2D(is_2D) {
            // attn_scales is always []
            std::vector<int64_t> dims = {dim_mult[dim_mult.size() - 1] * dim};
            for (int i = static_cast<int>(dim_mult.size()) - 1; i >= 0; i--) {
                dims.push_back(dim * dim_mult[i]);
            }

            // init block
            if (is_2D) {
                blocks["conv1"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(z_dim, dims[0], {3, 3}, {1, 1}, {1, 1}));
            } else {
                blocks["conv1"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(z_dim, dims[0], {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
            }

            // middle blocks
            blocks["middle.0"] = std::shared_ptr<GGMLBlock>(new ResidualBlock(dims[0], dims[0], is_2D));
            blocks["middle.1"] = std::shared_ptr<GGMLBlock>(new AttentionBlock(dims[0]));
            blocks["middle.2"] = std::shared_ptr<GGMLBlock>(new ResidualBlock(dims[0], dims[0], is_2D));

            // upsample blocks
            int index = 0;
            int64_t in_dim;
            int64_t out_dim;
            for (int i = 0; i < dims.size() - 1; i++) {
                in_dim  = dims[i];
                out_dim = dims[i + 1];
                if (wan2_2) {
                    bool t_up_flag = i < temperal_upsample.size() ? temperal_upsample[i] : false;
                    auto block     = std::shared_ptr<GGMLBlock>(new Up_ResidualBlock(in_dim,
                                                                                     out_dim,
                                                                                     num_res_blocks + 1,
                                                                                     t_up_flag,
                                                                                     i != dim_mult.size() - 1,
                                                                                     is_2D));

                    blocks["upsamples." + std::to_string(index++)] = block;
                } else {
                    if (i == 1 || i == 2 || i == 3) {
                        in_dim = in_dim / 2;
                    }
                    for (int j = 0; j < num_res_blocks + 1; j++) {
                        auto block                                     = std::shared_ptr<GGMLBlock>(new ResidualBlock(in_dim, out_dim, is_2D));
                        blocks["upsamples." + std::to_string(index++)] = block;
                        in_dim                                         = out_dim;
                    }

                    if (i != dim_mult.size() - 1) {
                        std::string mode                               = temperal_upsample[i] ? "upsample3d" : "upsample2d";
                        auto block                                     = std::shared_ptr<GGMLBlock>(new Resample(out_dim, mode));
                        blocks["upsamples." + std::to_string(index++)] = block;
                    }
                }
            }

            // output blocks
            blocks["head.0"]  = std::shared_ptr<GGMLBlock>(new RMS_norm(out_dim));
            int64_t final_dim = out_channels;
            // head.1 is nn.SiLU()
            if (is_2D) {
                blocks["head.2"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(out_dim, final_dim, {3, 3}, {1, 1}, {1, 1}));

            } else {
                blocks["head.2"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(out_dim, final_dim, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}));
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             int64_t b,
                             std::vector<ggml_tensor*>& feat_cache,
                             int& feat_idx,
                             int chunk_idx) {
            x = forward_mid(ctx, x, b, feat_cache, feat_idx);
            return forward_up(ctx, x, b, feat_cache, feat_idx, chunk_idx);
        }

        int64_t mid_channels() const {
            return dim * dim_mult[dim_mult.size() - 1];
        }

        // Latent rows forward_up reads above and below a row: one per 3x3 convolution, halved (rounded up) by
        // each nearest 2x upsampling on the way back from the output.
        int up_context_rows() const {
            const int stages = static_cast<int>(dim_mult.size());
            int rows         = 1;  // head.2
            for (int i = stages - 1; i >= 0; i--) {
                rows += 2 * (num_res_blocks + 1);
                if (i > 0) {
                    rows += 1;  // the convolution after upsampling into this stage
                    rows = (rows + 1) / 2;
                }
            }
            return rows;
        }

        ggml_tensor* forward_mid(GGMLRunnerContext* ctx,
                                 ggml_tensor* x,
                                 int64_t b,
                                 std::vector<ggml_tensor*>& feat_cache,
                                 int& feat_idx) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            auto conv1    = std::dynamic_pointer_cast<CausalConv3d>(blocks["conv1"]);
            auto middle_0 = std::dynamic_pointer_cast<ResidualBlock>(blocks["middle.0"]);
            auto middle_1 = std::dynamic_pointer_cast<AttentionBlock>(blocks["middle.1"]);
            auto middle_2 = std::dynamic_pointer_cast<ResidualBlock>(blocks["middle.2"]);

            // conv1
            if (is_2D) {
                auto conv1 = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["conv1"]);
                x          = conv1->forward(ctx, x);
            } else if (feat_cache.size() > 0) {
                int idx      = feat_idx;
                auto cache_x = ggml_ext_slice(ctx, x, 2, -CACHE_T, x->ne[2]);
                if (cache_x->ne[2] < 2 && feat_cache[idx] != nullptr) {
                    // cache last frame of last two chunk
                    cache_x = ggml_concat(ctx->ggml_ctx,
                                          ggml_ext_slice(ctx, feat_cache[idx], 2, -1, feat_cache[idx]->ne[2]),
                                          cache_x,
                                          2);
                }

                x               = conv1->forward(ctx, x, feat_cache[idx]);
                feat_cache[idx] = cache_x;
                feat_idx += 1;
            } else {
                x = conv1->forward(ctx, x);
            }
            // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.decoder.prelude", "x");

            // middle
            x = middle_0->forward(ctx, x, b, feat_cache, feat_idx);
            x = middle_1->forward(ctx, x, b);
            x = middle_2->forward(ctx, x, b, feat_cache, feat_idx);
            // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.decoder.mid", "x");
            return x;
        }

        // Everything after the middle block is local in space, so a band of rows decodes on its own.
        ggml_tensor* forward_up(GGMLRunnerContext* ctx,
                                ggml_tensor* x,
                                int64_t b,
                                std::vector<ggml_tensor*>& feat_cache,
                                int& feat_idx,
                                int chunk_idx) {
            auto head_0 = std::dynamic_pointer_cast<RMS_norm>(blocks["head.0"]);
            auto head_2 = std::dynamic_pointer_cast<CausalConv3d>(blocks["head.2"]);

            // upsamples
            std::vector<int64_t> dims = {dim_mult[dim_mult.size() - 1] * dim};
            for (int i = static_cast<int>(dim_mult.size()) - 1; i >= 0; i--) {
                dims.push_back(dim * dim_mult[i]);
            }
            int index = 0;
            for (int i = 0; i < dims.size() - 1; i++) {
                if (wan2_2) {
                    auto layer = std::dynamic_pointer_cast<Up_ResidualBlock>(blocks["upsamples." + std::to_string(index++)]);

                    x = layer->forward(ctx, x, b, feat_cache, feat_idx, chunk_idx);
                } else {
                    for (int j = 0; j < num_res_blocks + 1; j++) {
                        auto layer = std::dynamic_pointer_cast<ResidualBlock>(blocks["upsamples." + std::to_string(index++)]);

                        x = layer->forward(ctx, x, b, feat_cache, feat_idx);
                    }

                    if (i != dim_mult.size() - 1) {
                        auto layer = std::dynamic_pointer_cast<Resample>(blocks["upsamples." + std::to_string(index++)]);

                        x = layer->forward(ctx, x, b, feat_cache, feat_idx, chunk_idx);
                    }
                }
                // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.decoder.up." + std::to_string(i), "x");
            }

            // head
            x = head_0->forward(ctx, x);
            x = ggml_silu(ctx->ggml_ctx, x);
            if (is_2D) {
                auto head_2 = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["head.2"]);
                x           = head_2->forward(ctx, x);
            } else if (feat_cache.size() > 0) {
                int idx      = feat_idx;
                auto cache_x = ggml_ext_slice(ctx, x, 2, -CACHE_T, x->ne[2]);
                if (cache_x->ne[2] < 2 && feat_cache[idx] != nullptr) {
                    // cache last frame of last two chunk
                    cache_x = ggml_concat(ctx->ggml_ctx,
                                          ggml_ext_slice(ctx, feat_cache[idx], 2, -1, feat_cache[idx]->ne[2]),
                                          cache_x,
                                          2);
                }

                x               = head_2->forward(ctx, x, feat_cache[idx]);
                feat_cache[idx] = cache_x;
                feat_idx += 1;
            } else {
                x = head_2->forward(ctx, x);
            }

            return x;
        }
    };

    class WanVAE : public GGMLBlock {
    public:
        bool wan2_2                           = false;
        bool decode_only                      = true;
        int64_t input_channels                = 3;
        int patch_size                        = 1;
        int64_t dim                           = 96;
        int64_t dec_dim                       = 96;
        int64_t z_dim                         = 16;
        std::vector<int> dim_mult             = {1, 2, 4, 4};
        int num_res_blocks                    = 2;
        std::vector<bool> temperal_upsample   = {true, true, false};
        std::vector<bool> temperal_downsample = {false, true, true};
        bool is_2D                            = false;

        int _conv_num = 33;
        int _conv_idx = 0;
        std::vector<ggml_tensor*> _feat_map;
        int _enc_conv_num = 28;
        int _enc_conv_idx = 0;
        std::vector<ggml_tensor*> _enc_feat_map;

        void clear_cache() {
            _conv_idx     = 0;
            _feat_map     = std::vector<ggml_tensor*>(_conv_num, nullptr);
            _enc_conv_idx = 0;
            _enc_feat_map = std::vector<ggml_tensor*>(_enc_conv_num, nullptr);
        }

    public:
        WanVAE(bool decode_only = true, SDVersion version = VERSION_WAN2, bool is_2D = false)
            : decode_only(decode_only),
              wan2_2(version == VERSION_WAN2_2_TI2V),
              is_2D(is_2D) {
            // attn_scales is always []
            if (wan2_2) {
                dim            = 160;
                dec_dim        = 256;
                z_dim          = 48;
                input_channels = 12;
                patch_size     = 2;

                _conv_num     = 34;
                _enc_conv_num = 26;
            } else if (version == VERSION_QWEN_IMAGE_LAYERED || version == VERSION_MING_IMAGE) {
                input_channels = 4;
            }

            if (version == VERSION_QWEN_IMAGE_2_1) {
                wan2_2         = true;
                dec_dim        = 144;
                z_dim          = 64;
                input_channels = 4;
                dim_mult       = {1, 2, 4, 8, 8};
            }

            if (is_2D) {
                temperal_upsample.assign(dim_mult.size() - 1, false);
                temperal_downsample.assign(dim_mult.size() - 1, false);
            }
            if (version == VERSION_QWEN_IMAGE_2_1) {
                // Temporal shortcut factors still affect single-frame channel grouping.
                temperal_upsample   = {true, true, true, false};
                temperal_downsample = {false, true, true, true};
                _conv_num           = 2 * (2 + static_cast<int>(dim_mult.size()) * (num_res_blocks + 1)) + 3 + (is_2D ? 0 : 2);
                _enc_conv_num       = 2 * (2 + static_cast<int>(dim_mult.size()) * num_res_blocks) + 3 + (is_2D ? 0 : 2);
            }

            if (!decode_only) {
                blocks["encoder"] = std::shared_ptr<GGMLBlock>(new Encoder3d(dim, z_dim * 2, input_channels, dim_mult, num_res_blocks, temperal_downsample, wan2_2, is_2D));
                if (is_2D) {
                    blocks["conv1"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(z_dim * 2, z_dim * 2, {1, 1}));
                } else {
                    blocks["conv1"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(z_dim * 2, z_dim * 2, {1, 1, 1}));
                }
            }
            blocks["decoder"] = std::shared_ptr<GGMLBlock>(new Decoder3d(dec_dim, z_dim, input_channels, dim_mult, num_res_blocks, temperal_upsample, wan2_2, is_2D));
            if (is_2D) {
                blocks["conv2"] = std::shared_ptr<GGMLBlock>(new Conv2dBut3d(z_dim, z_dim, {1, 1}));
            } else {
                blocks["conv2"] = std::shared_ptr<GGMLBlock>(new CausalConv3d(z_dim, z_dim, {1, 1, 1}));
            }
            if (version == VERSION_QWEN_IMAGE_2_1) {
                // Keep large VAE activations within the FP16 convolution range.
                const float conv_scale = 1.f / 128.f;
                std::vector<GGMLBlock*> all_blocks;
                get_all_blocks(all_blocks);
                for (auto block : all_blocks) {
                    if (auto conv = dynamic_cast<Conv2d*>(block)) {
                        conv->set_scale(conv_scale);
                    } else if (auto conv = dynamic_cast<CausalConv3d*>(block)) {
                        conv->set_scale(conv_scale);
                    }
                }
            }
        }

        static ggml_tensor* patchify(GGMLRunnerContext* runner_ctx, ggml_tensor* x, int64_t patch_size, int64_t b = 1) {
            auto ctx = runner_ctx->ggml_ctx;
            // x: [b*c, f, h*q, w*r]
            // return: [b*c*r*q, f, h, w]
            if (patch_size == 1) {
                return x;
            }
            int64_t r = patch_size;
            int64_t q = patch_size;
            int64_t c = x->ne[3] / b;
            int64_t f = x->ne[2];
            int64_t h = x->ne[1] / q;
            int64_t w = x->ne[0] / r;

            x = ggml_reshape_4d(ctx, x, r * w, q, h, f * c * b);                               // [b*c*f, h, q, w*r]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));  // [b*c*f, q, h, w*r]
            x = ggml_reshape_4d(ctx, x, r, w, h * q, f * c * b);                               // [b*c*f, q*h, w, r]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 1, 2, 0, 3));  // [b*c*f, r, q*h, w]
            x = ggml_reshape_4d(ctx, x, w * h, q * r, f, c * b);                               // [b*c, f, r*q, h*w]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));  // [b*c, r*q, f, h*w]
            x = ggml_reshape_4d(ctx, x, w, h, f, q * r * c * b);                               // [b*c*r*q, f, h, w]

            return x;
        }

        static ggml_tensor* unpatchify(GGMLRunnerContext* runner_ctx,
                                       ggml_tensor* x,
                                       int64_t patch_size,
                                       int64_t b = 1) {
            auto ctx = runner_ctx->ggml_ctx;
            // x: [b*c*r*q, f, h, w]
            // return: [b*c, f, h*q, w*r]
            if (patch_size == 1) {
                return x;
            }
            int64_t r = patch_size;
            int64_t q = patch_size;
            int64_t c = x->ne[3] / b / q / r;
            int64_t f = x->ne[2];
            int64_t h = x->ne[1];
            int64_t w = x->ne[0];

            x = ggml_reshape_4d(ctx, x, w * h, f, q * r, c * b);                               // [b*c, r*q, f, h*w]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));  // [b*c, f, r*q, h*w]
            x = ggml_reshape_4d(ctx, x, w, h * q, r, f * c * b);                               // [b*c*f, r, q*h, w]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 2, 0, 1, 3));  // [b*c*f, q*h, w, r]
            x = ggml_reshape_4d(ctx, x, r * w, h, q, f * c * b);                               // [b*c*f, q, h, w*r]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));  // [b*c*f, h, q, w*r]
            x = ggml_reshape_4d(ctx, x, r * w, q * h, f, c * b);                               // [b*c, f, h*q, w*r]
            return x;
        }

        ggml_tensor* encode(GGMLRunnerContext* ctx,
                            ggml_tensor* x,
                            int64_t b = 1) {
            // x: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            GGML_ASSERT(decode_only == false);

            if (x->ne[2] > 1 && is_2D) {
                LOG_WARN("Using 2D VAE to encode video, expect poor results");
            }

            clear_cache();

            x = patchify(ctx, x, patch_size, b);
            // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.encode.prelude", "x");

            auto encoder = std::dynamic_pointer_cast<Encoder3d>(blocks["encoder"]);
            auto conv1   = std::dynamic_pointer_cast<CausalConv3d>(blocks["conv1"]);

            int64_t t     = x->ne[2];
            int64_t iter_ = 1 + (t - 1) / 4;
            ggml_tensor* out;
            for (int i = 0; i < iter_; i++) {
                _enc_conv_idx = 0;
                if (i == 0) {
                    auto in = ggml_ext_slice(ctx, x, 2, 0, 1);  // [b*c, 1, h, w]
                    out     = encoder->forward(ctx, in, b, _enc_feat_map, _enc_conv_idx, i);
                } else {
                    // if is_2D, drop 3 out of 4 frames
                    auto in   = ggml_ext_slice(ctx, x, 2, 1 + 4 * (i - 1), (is_2D ? 1 - 3 : 1) + 4 * i);  // [b*c, 4, h, w]
                    auto out_ = encoder->forward(ctx, in, b, _enc_feat_map, _enc_conv_idx, i);
                    out       = ggml_concat(ctx->ggml_ctx, out, out_, 2);
                }
            }
            if (is_2D) {
                auto conv1 = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["conv1"]);
                out        = conv1->forward(ctx, out);
            } else {
                out = conv1->forward(ctx, out);
            }
            auto mu = ggml_ext_chunk(ctx, out, 2, 3)[0];
            // sd::ggml_graph_cut::mark_graph_cut(mu, "wan_vae.encode.final", "mu");
            clear_cache();
            return mu;
        }

        ggml_tensor* decode(GGMLRunnerContext* ctx,
                            ggml_tensor* z,
                            int64_t b = 1) {
            // z: [b*c, t, h, w]
            GGML_ASSERT(b == 1);

            if (z->ne[2] > 1 && is_2D) {
                LOG_WARN("Using 2D VAE to decode video, expect poor results");
            }

            clear_cache();

            auto decoder = std::dynamic_pointer_cast<Decoder3d>(blocks["decoder"]);
            auto conv2   = std::dynamic_pointer_cast<CausalConv3d>(blocks["conv2"]);

            int64_t iter_ = z->ne[2];
            auto x        = z;
            if (is_2D) {
                auto conv2 = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["conv2"]);
                x          = conv2->forward(ctx, z);
            } else {
                x = conv2->forward(ctx, z);
            }
            // sd::ggml_graph_cut::mark_graph_cut(x, "wan_vae.decode.prelude", "x");
            ggml_tensor* out;
            for (int i = 0; i < iter_; i++) {
                _conv_idx = 0;
                if (i == 0) {
                    auto in = ggml_ext_slice(ctx, x, 2, i, i + 1);  // [b*c, 1, h, w]
                    out     = decoder->forward(ctx, in, b, _feat_map, _conv_idx, i);
                } else {
                    auto in   = ggml_ext_slice(ctx, x, 2, i, i + 1);  // [b*c, 1, h, w]
                    auto out_ = decoder->forward(ctx, in, b, _feat_map, _conv_idx, i);
                    out       = ggml_concat(ctx->ggml_ctx, out, out_, 2);
                    if (is_2D) {
                        // repeat frames to avoid mismatch
                        for (int j = 0; j < 4 - 1; j++) {
                            out = ggml_concat(ctx->ggml_ctx, out, out_, 2);
                        }
                    }
                }
            }
            out = unpatchify(ctx, out, patch_size, b);
            // sd::ggml_graph_cut::mark_graph_cut(out, "wan_vae.decode.final", "out");
            clear_cache();
            return out;
        }

        // decode() of a single frame, split after the decoder's middle block.
        ggml_tensor* decode_mid(GGMLRunnerContext* ctx, ggml_tensor* z, int64_t b = 1) {
            GGML_ASSERT(b == 1 && z->ne[2] == 1);
            clear_cache();

            auto decoder = std::dynamic_pointer_cast<Decoder3d>(blocks["decoder"]);
            auto conv2   = std::dynamic_pointer_cast<CausalConv3d>(blocks["conv2"]);

            auto x = z;
            if (is_2D) {
                auto conv2 = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["conv2"]);
                x          = conv2->forward(ctx, z);
            } else {
                x = conv2->forward(ctx, z);
            }
            _conv_idx = 0;
            x         = decoder->forward_mid(ctx, ggml_ext_slice(ctx, x, 2, 0, 1), b, _feat_map, _conv_idx);
            clear_cache();
            return x;
        }

        ggml_tensor* decode_up(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t b = 1) {
            clear_cache();
            auto decoder = std::dynamic_pointer_cast<Decoder3d>(blocks["decoder"]);
            _conv_idx    = 0;
            auto out     = decoder->forward_up(ctx, x, b, _feat_map, _conv_idx, 0);
            out          = unpatchify(ctx, out, patch_size, b);
            clear_cache();
            return out;
        }

        int64_t decode_mid_channels() {
            return std::dynamic_pointer_cast<Decoder3d>(blocks["decoder"])->mid_channels();
        }

        int decode_up_context_rows() {
            return std::dynamic_pointer_cast<Decoder3d>(blocks["decoder"])->up_context_rows();
        }

        ggml_tensor* decode_tiled_chunk(GGMLRunnerContext* ctx,
                                        ggml_tensor* z,
                                        int chunk_idx,
                                        int64_t b         = 1,
                                        int decode_frames = 1) {
            // z: [b*c, t, h, w]
            GGML_ASSERT(b == 1);
            GGML_ASSERT(decode_frames >= 1);

            auto decoder = std::dynamic_pointer_cast<Decoder3d>(blocks["decoder"]);
            auto conv2   = std::dynamic_pointer_cast<CausalConv3d>(blocks["conv2"]);

            ggml_tensor* x;
            if (is_2D) {
                auto conv2_2d = std::dynamic_pointer_cast<Conv2dBut3d>(blocks["conv2"]);
                x             = conv2_2d->forward(ctx, z);
            } else {
                x = conv2->forward(ctx, z);
            }

            ggml_tensor* out = nullptr;
            for (int64_t frame = 0; frame < x->ne[2];) {
                const int global_frame = chunk_idx + static_cast<int>(frame);
                // The first latent frame bypasses temporal upsampling and primes the causal caches.
                const int64_t count = !is_2D && global_frame > 0 ? std::min<int64_t>(decode_frames, x->ne[2] - frame) : 1;
                auto in             = ggml_ext_slice(ctx, x, 2, frame, frame + count);
                _conv_idx           = 0;
                auto out_frame      = decoder->forward(ctx, in, b, _feat_map, _conv_idx, global_frame);
                if (is_2D && global_frame > 0) {
                    auto repeated = out_frame;
                    for (int repeat = 1; repeat < 4; ++repeat) {
                        repeated = ggml_concat(ctx->ggml_ctx, repeated, out_frame, 2);
                    }
                    out_frame = repeated;
                }
                out = out == nullptr ? out_frame : ggml_concat(ctx->ggml_ctx, out, out_frame, 2);
                frame += count;
            }
            return unpatchify(ctx, out, patch_size, b);
        }
    };

    struct WanVAERunner : public VAE {
        float scale_factor = 1.0f;
        bool decode_only   = true;
        WanVAE ae;

        WanVAERunner(ggml_backend_t backend,
                     const String2TensorStorage& tensor_storage_map      = {},
                     const std::string prefix                            = "",
                     bool decode_only                                    = false,
                     SDVersion version                                   = VERSION_WAN2,
                     std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : VAE(version, backend, prefix, weight_manager), decode_only(decode_only) {
            const auto conv_in = tensor_storage_map.find((prefix.empty() ? "" : prefix + ".") + "decoder.conv1.weight");
            const bool is_2D   = conv_in != tensor_storage_map.end() && conv_in->second.ne[2] > 3;
            LOG_VERBOSE("Wan VAE convolution type: %s", is_2D ? "2D" : "3D");
            ae = WanVAE(decode_only, version, is_2D);
            ae.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "wan_vae";
        }

        bool supports_temporal_tiling(VAETemporalDirection direction) const override {
            return direction == VAETemporalDirection::DECODE;
        }

        int get_temporal_tile_output_scale(VAETemporalDirection direction) const override {
            SD_UNUSED(direction);
            return 4;
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) override {
            ae.get_param_tensors(tensors, weight_prefix);
        }

        sd::Tensor<float> vae_output_to_latents(const sd::Tensor<float>& vae_output, std::shared_ptr<RNG> rng) override {
            SD_UNUSED(rng);
            return vae_output;
        }

        std::pair<sd::Tensor<float>, sd::Tensor<float>> get_latents_mean_std(const sd::Tensor<float>& latents) {
            int channel_dim = latents.dim() == 5 ? 3 : 2;
            std::vector<int64_t> stats_shape(static_cast<size_t>(latents.dim()), 1);
            if (latents.shape()[channel_dim] == 16) {  // Wan2.1 VAE
                stats_shape[static_cast<size_t>(channel_dim)] = 16;

                auto mean_tensor = sd::Tensor<float>::from_vector({-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
                                                                   0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f});
                mean_tensor.reshape_(stats_shape);
                auto std_tensor = sd::Tensor<float>::from_vector({2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                                                                  3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f});
                std_tensor.reshape_(stats_shape);
                return {std::move(mean_tensor), std::move(std_tensor)};
            }
            if (latents.shape()[channel_dim] == 48) {  // Wan2.2 VAE
                stats_shape[static_cast<size_t>(channel_dim)] = 48;

                auto mean_tensor = sd::Tensor<float>::from_vector({-0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f,
                                                                   -0.1382f, 0.0542f, 0.2813f, 0.0891f, 0.1570f, -0.0098f, 0.0375f, -0.1825f,
                                                                   -0.2246f, -0.1207f, -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f,
                                                                   -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f, -0.2799f, -0.1230f,
                                                                   -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.0520f, 0.3748f,
                                                                   0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f});
                mean_tensor.reshape_(stats_shape);
                auto std_tensor = sd::Tensor<float>::from_vector({0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
                                                                  0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
                                                                  0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
                                                                  0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
                                                                  0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
                                                                  0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f});
                std_tensor.reshape_(stats_shape);
                return {std::move(mean_tensor), std::move(std_tensor)};
            }
            if (version == VERSION_QWEN_IMAGE_2_1 && latents.shape()[channel_dim] == 64) {
                stats_shape[static_cast<size_t>(channel_dim)] = 64;
                auto mean_tensor                              = sd::Tensor<float>::from_vector({0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
                                                                                                1.8873f, -1.7177f, -0.6510f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
                                                                                                2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
                                                                                                -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
                                                                                                -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
                                                                                                -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
                                                                                                -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
                                                                                                0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f});
                auto std_tensor                               = sd::Tensor<float>::from_vector({3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
                                                                                                3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
                                                                                                3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
                                                                                                3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
                                                                                                3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
                                                                                                3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
                                                                                                3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
                                                                                                3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f});
                mean_tensor.reshape_(stats_shape);
                std_tensor.reshape_(stats_shape);
                return {std::move(mean_tensor), std::move(std_tensor)};
            }
            GGML_ABORT("unexpected latent channel dimension %lld for version %d",
                       (long long)latents.shape()[channel_dim],
                       version);
        }

        sd::Tensor<float> diffusion_to_vae_latents(const sd::Tensor<float>& latents) override {
            if (version == VERSION_MING_IMAGE) {
                return latents / 8.0064f;
            }
            auto [mean_tensor, std_tensor] = get_latents_mean_std(latents);
            return (latents * std_tensor) / scale_factor + mean_tensor;
        }

        sd::Tensor<float> vae_to_diffusion_latents(const sd::Tensor<float>& latents) override {
            if (version == VERSION_MING_IMAGE) {
                return latents * 8.0064f;
            }
            auto [mean_tensor, std_tensor] = get_latents_mean_std(latents);
            return ((latents - mean_tensor) * scale_factor) / std_tensor;
        }

        int get_encoder_output_channels(int input_channels) {
            return static_cast<int>(ae.z_dim);
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& z_tensor, bool decode_graph) {
            ggml_cgraph* gf = new_graph_custom(10240 * z_tensor.shape()[2]);
            ggml_tensor* z  = make_input(z_tensor);

            auto runner_ctx = get_context();

            ggml_tensor* out = decode_graph ? ae.decode(&runner_ctx, z) : ae.encode(&runner_ctx, z);

            ggml_build_forward_expand(gf, out);

            return gf;
        }

        // Negative plans bands only when the whole frame does not fit; 0 never bands, N > 0 forces N bands.
        int forced_bands = -1;

        using VAE::decode;

        bool band_decode_eligible(const sd::Tensor<float>& z, bool decode_video, bool circular_y) const {
            const int64_t frames = z.dim() == 5 ? z.shape()[2] : 1;
            return !decode_video && !circular_y && frames == 1 && forced_bands != 0 &&
                   (sd_version_is_krea2(version) || version == VERSION_QWEN_IMAGE_2_1);
        }

        // An exact decode replaces the requested spatial tiles for single images; the tiles stay the fallback.
        sd::Tensor<float> decode(int n_threads,
                                 const sd::Tensor<float>& x,
                                 sd_tiling_params_t tiling_params,
                                 bool decode_video = false,
                                 bool circular_x   = false,
                                 bool circular_y   = false,
                                 bool silent       = false) override {
            if (resolve_tiling_params(tiling_params).enabled && band_decode_eligible(x, decode_video, circular_y)) {
                sd_tiling_params_t whole = tiling_params;
                whole.enabled            = false;
                auto output              = VAE::decode(n_threads, x, whole, decode_video, circular_x, circular_y, silent);
                if (!output.empty() || last_compute_status() != GGML_STATUS_ALLOC_FAILED) {
                    return output;
                }
                LOG_WARN("Wan VAE: no room for an exact decode; using the requested tiles");
            }
            return VAE::decode(n_threads, x, tiling_params, decode_video, circular_x, circular_y, silent);
        }

        ggml_cgraph* build_mid_graph(const sd::Tensor<float>& z) {
            ggml_cgraph* gf = new_graph_custom(10240);
            auto runner_ctx = get_context();
            ggml_build_forward_expand(gf, ae.decode_mid(&runner_ctx, make_input(z)));
            return gf;
        }

        ggml_cgraph* build_up_graph(const sd::Tensor<float>& mid_rows) {
            ggml_cgraph* gf = new_graph_custom(10240);
            auto runner_ctx = get_context();
            ggml_build_forward_expand(gf, ae.decode_up(&runner_ctx, make_input(mid_rows)));
            return gf;
        }

        ggml_cgraph* build_up_graph(int64_t width, int64_t rows) {
            ggml_cgraph* gf = new_graph_custom(10240);
            auto runner_ctx = get_context();
            ggml_tensor* in = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, width, rows, 1, ae.decode_mid_channels());
            ggml_build_forward_expand(gf, ae.decode_up(&runner_ctx, in));
            return gf;
        }

        // Device memory a graph needs: its compute buffer plus the largest operand conversion a cuBLAS matmul takes
        // from the CUDA pool, which aborts the process instead of failing the graph when it runs short. Depending on
        // the device, a matmul with a non-F32 operand computes in F32 (both operands converted, src0 in chunks of at
        // most 512 MiB, as on the P40) or in F16 (the F32 operand converted, an F16 result), so this takes the larger.
        size_t estimate_graph_bytes(get_graph_cb_t get_graph) {
            ggml_cgraph* gf = nullptr;
            if (!prepare_compute_graph(get_graph, &gf)) {
                return SIZE_MAX;
            }
            size_t buffer         = 0;
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_backend));
            ggml_gallocr_reserve_n_size(galloc, gf, nullptr, nullptr, &buffer);
            ggml_gallocr_free(galloc);
            size_t pool = 0;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                ggml_tensor* node = ggml_graph_node(gf, i);
                if (node->op != GGML_OP_MUL_MAT ||
                    (node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32)) {
                    continue;
                }
                constexpr size_t max_src0_convert = 512ull << 20;
                const ggml_tensor* src0 = node->src[0];
                const ggml_tensor* src1 = node->src[1];
                const size_t src0_f32   = ggml_nelements(src0) * sizeof(float);
                const size_t row_f32    = src0_f32 / std::max<int64_t>(1, src0->ne[1]);
                size_t as_f32           = src1->type == GGML_TYPE_F32 ? 0 : ggml_nelements(src1) * sizeof(float);
                if (src0->type != GGML_TYPE_F32) {
                    as_f32 += std::min(src0_f32, std::max<size_t>(1, max_src0_convert / row_f32) * row_f32);
                }
                size_t as_f16 = ggml_nelements(node) * sizeof(ggml_fp16_t);
                for (const ggml_tensor* src : {src0, src1}) {
                    as_f16 += src->type == GGML_TYPE_F32 ? ggml_nelements(src) * sizeof(ggml_fp16_t) : 0;
                }
                pool = std::max(pool, std::max(as_f32, as_f16));
            }
            free_compute_ctx();
            return buffer + pool;
        }

        // Free device memory for one graph, less what the weights take when they are staged per graph.
        size_t decode_budget() {
            constexpr size_t slack    = 512ull << 20;
            ggml_backend_dev_t device = ggml_backend_get_device(runtime_backend);
            size_t free_bytes         = 0;
            size_t total_bytes        = 0;
            ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
            free_bytes += reusable_compute_buffer_bytes();
            std::map<std::string, ggml_tensor*> tensors;
            get_param_tensors(tensors);
            for (const auto& entry : tensors) {
                ggml_backend_buffer_t buffer = entry.second->buffer;
                if (buffer == nullptr || ggml_backend_buffer_is_host(buffer) ||
                    ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer)) != device) {
                    free_bytes -= std::min(free_bytes, ggml_nbytes(entry.second));
                }
            }
            return free_bytes > slack ? free_bytes - slack : 0;
        }

        // Kept latent rows [start, end) of count bands whose inputs, widened by context rows on each side but
        // clipped at the frame, are equal; the two edge bands therefore keep more rows.
        static std::vector<std::pair<int64_t, int64_t>> make_bands(int64_t rows, int64_t context, int64_t count) {
            const int64_t input = std::min(rows, (rows + 2 * context * (count - 1) + count - 1) / count);
            std::vector<std::pair<int64_t, int64_t>> bands;
            int64_t start = 0;
            while (start < rows) {
                const int64_t keep = start == 0 ? input - context : input - 2 * context;
                const bool last    = static_cast<int64_t>(bands.size()) + 1 >= count;
                const int64_t end  = last ? rows : std::min(rows, start + std::max<int64_t>(1, keep));
                bands.emplace_back(start, end);
                start = end;
            }
            return bands;
        }

        // Other devices a large frame may spread its bands over, each with a helper decoder holding its own copy of
        // the weights read from decode_loader.
        std::vector<ggml_backend_t> decode_devices;
        std::shared_ptr<ModelLoader> decode_loader;

        struct DecodeHelper {
            std::unique_ptr<WanVAERunner> runner;
            ggml_backend_buffer_t weights = nullptr;

            ~DecodeHelper() {
                runner.reset();
                if (weights != nullptr) {
                    ggml_backend_buffer_free(weights);
                }
            }
        };

        void set_decode_devices(std::vector<ggml_backend_t> backends, std::shared_ptr<ModelLoader> loader) {
            decode_devices = std::move(backends);
            decode_loader  = std::move(loader);
        }

        void make_decode_helper(DecodeHelper& helper, ggml_backend_t backend) {
            helper.runner = std::make_unique<WanVAERunner>(backend, decode_loader->get_tensor_storage_map(), weight_prefix, true, version);
            helper.runner->set_flash_attention_enabled(flash_attn_enabled);
            helper.runner->set_sage_attention_enabled(sage_attn_enabled);
            helper.runner->set_scale_overrides(linear_scale, attn_scale);
            helper.runner->set_circular_axes(circular_x_enabled, circular_y_enabled);
            helper.runner->set_conv2d_direct_enabled(conv2d_direct_enabled);
            helper.runner->set_conv3d_direct_enabled(conv3d_direct_enabled);
        }

        bool load_decode_helper(DecodeHelper& helper, ggml_backend_t backend) {
            std::map<std::string, ggml_tensor*> tensors;
            helper.runner->get_param_tensors(tensors);
            helper.weights = ggml_backend_alloc_ctx_tensors(helper.runner->params_ctx, backend);
            if (helper.weights == nullptr) {
                LOG_WARN("not enough memory for a Wan VAE decode helper on %s", ggml_backend_name(backend));
                return false;
            }
            std::set<std::string> names;
            for (const auto& entry : tensors) {
                names.insert(entry.first);
            }
            if (!decode_loader->load_tensors(
                    [&](const TensorStorage& tensor_storage, ggml_tensor** dst_tensor) {
                        auto it = tensors.find(tensor_storage.name);
                        if (it != tensors.end()) {
                            *dst_tensor = it->second;
                        }
                        return true;
                    },
                    false,
                    &names,
                    false)) {
                LOG_WARN("failed to load Wan VAE decode helper weights on %s", ggml_backend_name(backend));
                return false;
            }
            return true;
        }

        sd::Tensor<float> decode_band(int n_threads, const sd::Tensor<float>& mid, std::pair<int64_t, int64_t> band, int64_t context) {
            const int64_t rows     = mid.shape()[1];
            const int64_t in_start = std::max<int64_t>(0, band.first - context);
            const int64_t in_end   = std::min<int64_t>(rows, band.second + context);
            auto mid_rows          = sd::ops::slice(mid, 1, in_start, in_end);
            auto out               = restore_trailing_singleton_dims(
                GGMLRunner::compute([&]() { return build_up_graph(mid_rows); }, n_threads, false),
                static_cast<size_t>(mid.dim()));
            if (out.empty()) {
                return {};
            }
            const int64_t scale = out.shape()[1] / (in_end - in_start);
            return sd::ops::slice(out, 1, (band.first - in_start) * scale, (band.second - in_start) * scale);
        }

        // Returns false to leave the frame to the whole-frame decode.
        bool decode_in_bands(const int n_threads, const sd::Tensor<float>& z, sd::Tensor<float>& output) {
            const int64_t width   = z.shape()[0];
            const int64_t rows    = z.shape()[1];
            const int64_t context = ae.decode_up_context_rows();
            if (rows <= 2 * context + 1) {
                return false;
            }
            size_t budget = decode_budget();
            if (forced_bands < 0 && estimate_graph_bytes([&]() { return build_graph(z, true); }) <= budget) {
                return false;
            }

            const int64_t t0 = ggml_time_ms();
            auto mid         = restore_trailing_singleton_dims(
                GGMLRunner::compute([&]() { return build_mid_graph(z); }, n_threads, false),
                static_cast<size_t>(z.dim()));
            if (mid.empty()) {
                return false;
            }
            // The middle block's buffer would otherwise stay allocated under the bands.
            release_compute_workspace();
            const int64_t t_mid = ggml_time_ms();

            // Bands go to this device and to helpers on decode_devices; this device must fit every band, as it redoes
            // the ones a helper fails. The plan takes the band count that minimises rounds times band height.
            constexpr size_t slack = 512ull << 20;
            budget                 = decode_budget();
            std::vector<size_t> budgets;
            if (decode_loader != nullptr && weight_adapter == nullptr) {
                std::map<std::string, ggml_tensor*> tensors;
                get_param_tensors(tensors);
                size_t weight_bytes = 0;
                for (const auto& entry : tensors) {
                    weight_bytes += ggml_nbytes(entry.second);
                }
                for (ggml_backend_t backend : decode_devices) {
                    size_t free_bytes  = 0;
                    size_t total_bytes = 0;
                    ggml_backend_dev_memory(ggml_backend_get_device(backend), &free_bytes, &total_bytes);
                    budgets.push_back(free_bytes > weight_bytes + slack ? free_bytes - weight_bytes - slack : 0);
                }
            }
            auto input_rows = [&](int64_t c) {
                return std::min(rows, make_bands(rows, context, c)[0].second + context);
            };
            auto helpers_fitting = [&](size_t bytes) {
                return static_cast<int64_t>(std::count_if(budgets.begin(), budgets.end(), [&](size_t b) { return b >= bytes; }));
            };
            const int64_t max_count = rows - 2 * context;
            int64_t count           = 0;
            size_t band_bytes       = 0;
            int64_t best_cost       = 0;
            for (int64_t c = forced_bands > 0 ? std::min<int64_t>(forced_bands, max_count) : 2; c <= max_count; ++c) {
                const int64_t in_rows = input_rows(c);
                const size_t bytes    = estimate_graph_bytes([&]() { return build_up_graph(width, in_rows); });
                const int64_t fitting = helpers_fitting(bytes);
                const int64_t cost    = (c + fitting) / (fitting + 1) * in_rows;
                if (forced_bands > 0 || (bytes <= budget && (count == 0 || cost < best_cost))) {
                    count      = c;
                    band_bytes = bytes;
                    best_cost  = cost;
                }
                if (forced_bands > 0 || (count > 0 && fitting == static_cast<int64_t>(budgets.size()) && c > fitting)) {
                    break;
                }
            }
            if (count == 0) {
                LOG_WARN("Wan VAE: not even a band of %lld latent rows fits in %.0f MB",
                         (long long)(2 * context + 1), budget / 1048576.0);
                return false;
            }
            const auto bands = make_bands(rows, context, count);

            std::vector<ggml_backend_t> helper_backends;
            for (size_t h = 0; h < budgets.size() && helper_backends.size() + 1 < bands.size(); ++h) {
                if (budgets[h] >= band_bytes) {
                    helper_backends.push_back(decode_devices[h]);
                }
            }
            std::vector<DecodeHelper> helpers(helper_backends.size());
            for (size_t h = 0; h < helpers.size(); ++h) {
                make_decode_helper(helpers[h], helper_backends[h]);
            }
            LOG_INFO("Wan VAE: decoding %lld latent rows in %zu bands (%lld context rows each side), ~%.0f MB each, on %zu device(s)",
                     (long long)rows, bands.size(), (long long)context, band_bytes / 1048576.0, helpers.size() + 1);

            std::vector<sd::Tensor<float>> outputs(bands.size());
            std::atomic<size_t> next_band{0};
            std::atomic<int> helper_bands{0};
            auto work = [&](WanVAERunner* runner, bool helper) {
                for (size_t i = next_band++; i < bands.size(); i = next_band++) {
                    try {
                        outputs[i] = runner->decode_band(n_threads, mid, bands[i], context);
                    } catch (...) {
                        LOG_WARN("Wan VAE band %zu failed on %s", i, ggml_backend_name(runner->runtime_backend));
                    }
                    if (outputs[i].empty()) {
                        return;
                    }
                    if (helper) {
                        ++helper_bands;
                    }
                }
            };
            std::mutex load_mutex;
            std::vector<std::thread> threads;
            for (size_t h = 0; h < helpers.size(); ++h) {
                threads.emplace_back([&, h]() {
                    ggml_backend_t backend = helper_backends[h];
                    try {
                        {
                            std::lock_guard<std::mutex> lock(load_mutex);
                            if (!load_decode_helper(helpers[h], backend)) {
                                return;
                            }
                        }
                        if (helpers[h].runner->decode_budget() < band_bytes) {
                            LOG_WARN("Wan VAE decode helper on %s skipped: no room for a band", ggml_backend_name(backend));
                            return;
                        }
                        work(helpers[h].runner.get(), true);
                        helpers[h].runner->runner_end();
                    } catch (...) {
                        LOG_WARN("Wan VAE decode helper on %s failed", ggml_backend_name(backend));
                    }
                });
            }
            work(this, false);
            for (auto& thread : threads) {
                thread.join();
            }
            helpers.clear();

            for (size_t i = 0; i < bands.size(); ++i) {
                if (outputs[i].empty()) {
                    outputs[i] = decode_band(n_threads, mid, bands[i], context);
                    if (outputs[i].empty()) {
                        output = {};
                        return true;
                    }
                }
            }
            if (helper_bands > 0) {
                LOG_INFO("Wan VAE: decoded %d of %zu bands on other devices", helper_bands.load(), bands.size());
            }
            const int64_t scale = outputs[0].shape()[1] / (bands[0].second - bands[0].first);
            auto shape          = outputs[0].shape();
            shape[1]            = rows * scale;
            output              = sd::Tensor<float>(shape);
            for (size_t i = 0; i < bands.size(); ++i) {
                sd::ops::slice_assign(&output, 1, bands[i].first * scale, bands[i].second * scale, outputs[i]);
            }
            LOG_VERBOSE("Wan VAE: middle block %.2fs, bands %.2fs", (t_mid - t0) / 1000.0, (ggml_time_ms() - t_mid) / 1000.0);
            return true;
        }

        ggml_cgraph* build_temporal_tile_graph(const sd::Tensor<float>& z_tensor, int chunk_idx, int decode_frames) {
            ggml_cgraph* gf = new_graph_custom(std::max<size_t>(20480, 10240 * z_tensor.shape()[2]));

            ae.clear_cache();

            for (size_t feat_idx = 0; feat_idx < ae._feat_map.size(); feat_idx++) {
                auto feat_cache        = get_cache_tensor_by_name("feat_idx:" + std::to_string(feat_idx));
                ae._feat_map[feat_idx] = feat_cache;
            }

            ggml_tensor* z = make_input(z_tensor);

            auto runner_ctx = get_context(gf);

            ggml_tensor* out = ae.decode_tiled_chunk(&runner_ctx, z, chunk_idx, 1,
                                                     version == VERSION_WAN2_2_TI2V ? decode_frames : 1);

            for (size_t feat_idx = 0; feat_idx < ae._feat_map.size(); feat_idx++) {
                ggml_tensor* feat_cache = ae._feat_map[feat_idx];
                if (feat_cache != nullptr) {
                    runner_ctx.persist_cache_tensor("feat_idx:" + std::to_string(feat_idx), feat_cache);
                }
            }

            ggml_build_forward_expand(gf, out);

            return gf;
        }

        sd::Tensor<float> _compute_temporal_tiled(const int n_threads,
                                                  const sd::Tensor<float>& input,
                                                  VAETemporalDirection direction,
                                                  const VAETemporalTilingConfig& config) override {
            GGML_ASSERT(direction == VAETemporalDirection::DECODE);
            VAETemporalTilingConfig stateful_config = config;
            stateful_config.overlap                 = 0;
            auto plan                               = make_vae_temporal_tile_plan(input.shape()[2], stateful_config);

            if (sd_version_is_wan(version) && !ae.is_2D && plan.tiles.size() > 1 &&
                plan.tiles.size() <= 3 && plan.tile_frames > 2 &&
                plan.tiles.back().end - plan.tiles.back().start == 1) {
                // Longer plans retain full middle tiles, so balancing their tail cannot shrink the largest decoded output.
                auto& previous = plan.tiles[plan.tiles.size() - 2];
                auto& last     = plan.tiles.back();
                --previous.end;
                --last.start;
            }

            LOG_VERBOSE("Wan VAE stateful temporal tiling: tile_frames=%d, decode_frames=%d, total latent frames=%lld, tiles=%d",
                        plan.tile_frames,
                        version == VERSION_WAN2_2_TI2V && !ae.is_2D ? config.decode_frames : 1,
                        (long long)input.shape()[2],
                        (int)plan.tiles.size());

            free_cache_ctx_and_buffer();
            ae.clear_cache();

            auto output = process_vae_temporal_tiles(input, plan, [&](const sd::Tensor<float>& input_tile, const VAETemporalTile& tile) {
                LOG_VERBOSE("Wan VAE temporal tile %d/%d: latent frames [%lld, %lld)",
                            tile.index + 1,
                            (int)plan.tiles.size(),
                            (long long)tile.start,
                            (long long)tile.end);
                auto get_graph = [&]() -> ggml_cgraph* {
                    return build_temporal_tile_graph(input_tile, static_cast<int>(tile.start), config.decode_frames);
                };
                return restore_trailing_singleton_dims(
                    GGMLRunner::compute(get_graph, n_threads, false),
                    static_cast<size_t>(input.dim()));
            });

            free_cache_ctx_and_buffer();
            ae.clear_cache();
            return output;
        }

        sd::Tensor<float> _compute(const int n_threads,
                                   const sd::Tensor<float>& z,
                                   bool decode_graph) override {
            sd::Tensor<float> input;
            if (z.dim() == 4) {
                input = z.unsqueeze(2);
            }
            const auto& frame = input.empty() ? z : input;
            sd::Tensor<float> banded;
            if (decode_graph && band_decode_eligible(frame, false, circular_y_enabled) &&
                decode_in_bands(n_threads, frame, banded)) {
                if (!banded.empty() && z.dim() == 4) {
                    banded.squeeze_(2);
                }
                return banded;
            }
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(input.empty() ? z : input, decode_graph);
            };
            auto result = restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false),
                                                          input.empty() ? z.dim() : input.dim());
            if (!result.empty() && z.dim() == 4) {
                result.squeeze_(2);
            }
            return result;
        }

        void test() {
            ggml_init_params params;
            params.mem_size   = static_cast<size_t>(1024 * 1024) * 1024;  // 1G
            params.mem_buffer = nullptr;
            params.no_alloc   = false;

            ggml_context* ctx = ggml_init(params);
            GGML_ASSERT(ctx != nullptr);

            if (true) {
                // cpu f32, pass
                // cpu f16, pass
                // cuda f16, pass
                // cuda f32, pass
                auto z = sd::load_tensor_from_file_as_tensor<float>("wan_vae_z.bin");
                print_sd_tensor(z);
                sd::Tensor<float> out;

                int64_t t0   = ggml_time_ms();
                auto out_opt = _compute(8, z, true);
                int64_t t1   = ggml_time_ms();

                GGML_ASSERT(!out_opt.empty());
                out = std::move(out_opt);
                print_sd_tensor(out);
                LOG_VERBOSE("decode test done in %ldms", t1 - t0);
            }
        };

        static void load_from_file_and_test(const std::string& file_path) {
            // ggml_backend_t backend = ggml_backend_cuda_init(0);
            ggml_backend_t backend            = sd_backend_cpu_init();
            ggml_type model_data_type         = GGML_TYPE_F16;
            auto model_manager                = std::make_shared<ModelManager>();
            std::shared_ptr<WanVAERunner> vae = std::make_shared<WanVAERunner>(backend, String2TensorStorage{}, "first_stage_model", false, VERSION_WAN2_2_TI2V, model_manager);
            {
                LOG_INFO("loading from '%s'", file_path.c_str());

                ModelLoader model_loader;
                if (!model_loader.init_from_file_and_convert_name(file_path, "vae.")) {
                    LOG_ERROR("init model loader from file failed: '%s'", file_path.c_str());
                    return;
                }

                if (!model_manager->set_loader(model_loader) ||
                    !model_manager->register_runner_params(ModelComponent::VAE,
                                                           *vae,
                                                           ModelManager::ResidencyMode::ParamBackend,
                                                           backend,
                                                           backend) ||
                    !model_manager->validate_registered_tensors()) {
                    LOG_ERROR("register wan vae tensors with model manager failed");
                    return;
                }

                LOG_INFO("vae model loaded");
            }
            vae->test();
        }
    };

}  // namespace WAN

#endif  // __SD_MODEL_VAE_WAN_VAE_HPP__
