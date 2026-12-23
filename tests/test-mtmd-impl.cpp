#include "testing.h"

#include "mtmd-audio.h"
#include "mtmd-image.h"
#include "mtmd-internal.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// this test file contains:
// 1. test cases for mtmd helpers
// 2. test cases for internal mtmd components
// internal headers can be included here

struct test_registry {
    using fn_t = void (*)(testing &);

    struct entry {
        std::string name;
        fn_t fn;
    };

    static std::vector<entry> & all() {
        static std::vector<entry> entries;
        return entries;
    }

    test_registry(const char * name, fn_t fn) {
        all().push_back({ name, fn });
    }
};

#define MAKE_TEST(name)                                               \
    static void name(testing & t);                                    \
    static const test_registry test_registry_ ## name(#name, &name);  \
    static void name(testing & t)


//
// mtmd_image
//

MAKE_TEST(test_image_preprocessor_lfm2) {
    clip_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.set_limit_image_tokens(64, 256);

    // { image size, expected tiling }
    const std::vector<std::pair<clip_image_size, bool>> cases = {
        { {  704, 704 }, false },
        // 720 / (patch_size * n_merge) is exactly 22.5, so this only matches HF
        // if round_by_factor rounds half to even (22) instead of away from zero (23)
        { {  720, 720 }, false },
        { {  736, 736 }, true  },
        { { 1024, 977 }, true  },
        { { 1056, 384 }, false },
    };

    for (const auto & [size, expected] : cases) {
        const bool actual = mtmd_image_preprocessor_lfm2::should_tile(hparams, size);

        t.assert_equal(
            "tiling for " + std::to_string(size.width) + "x" + std::to_string(size.height),
            std::string(expected ? "tiled" : "single"),
            std::string(actual   ? "tiled" : "single"));
    }
}

MAKE_TEST(test_pixtral_resize_opencv) {
    clip_hparams hp;
    hp.image_longest_edge = 1540;
    hp.patch_size = 14;
    hp.n_merge = 2;
    hp.image_floor_before_align = true;
    auto target = [&](int w, int h) {
        return mtmd_image_preprocessor_longest_edge::get_target_size(hp, {w, h});
    };
    t.assert_equal("floor before alignment", 84, target(2000, 110).height);
    hp.image_floor_before_align = false;
    hp.image_round_half_even = true;
    t.assert_equal("round before alignment", 112, target(2000, 110).height);
    t.assert_equal("round 84.5 to even", 84, target(3080, 169).height);
    t.assert_equal("thin image", 28, target(4000, 1).height);

    clip_image_u8 img;
    img.set_size({2, 2}, false);
    img.set_pixel(1, 0, {255, 0, 0});
    img.set_pixel(0, 1, {255, 0, 0});
    clip_image_f32 resized;
    resized.resize_bicubic_opencv(img, {4, 4});
    const auto & pixels = resized.get_ro_buf();
    // cv2.resize(..., interpolation=cv2.INTER_CUBIC) on a float32 checkerboard
    const float expected[] = {-0.23318481f, 0.16888428f, 0.83111572f, 1.23318481f};
    for (int x = 0; x < 4; ++x) {
        t.assert_true("red " + std::to_string(x), std::abs(pixels.at(3*x) - expected[x]) < 1e-6f);
    }

    img.set_size({2, 2}, true);
    clip_image_f32 placeholder;
    placeholder.resize_bicubic_opencv(img, {4, 4});
    t.assert_true("placeholder", placeholder.is_placeholder());
}

//
// mtmd temporal merge
//

MAKE_TEST(test_temporal_merge_grouping) {
    std::vector<mtmd::bitmap_ptr> pool; // keeps the bitmaps alive until the end of the test

    // spec chars:
    //   v = video frame, w = video frame of another size, a = audio, i = plain image, t = text
    auto make_parts = [&pool](const std::string & spec) {
        std::vector<mtmd_internal_part> parts;
        for (char c : spec) {
            if (c == 't') {
                parts.push_back({ "hello", nullptr });
                continue;
            }
            mtmd_bitmap * bm = nullptr;
            switch (c) {
                case 'v': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                case 'w': bm = mtmd_bitmap_init(200, 200, nullptr);   break;
                case 'a': bm = mtmd_bitmap_init_from_audio(100, nullptr); break;
                case 'i': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                default: throw std::runtime_error(std::string("unknown spec char: ") + c);
            }
            mtmd_bitmap_set_mergeable(bm, c != 'i');
            pool.emplace_back(bm);
            parts.push_back({ "", bm });
        }
        return parts;
    };

    // { parts, n_merge, expected size of each group }
    const std::vector<std::tuple<std::string, int, std::string>> cases = {
        { "vv",   2, "2"    },
        { "vvv",  2, "21"   },
        { "vvvv", 2, "22"   },
        { "vvi",  2, "21"   },
        { "tvvt", 2, "2"    },
        { "vtv",  2, "11"   }, // text in between breaks the merge
        { "vw",   2, "11"   }, // different sizes cannot be merged
        { "aa",   2, "11"   }, // audio is never merged
        { "ii",   2, "11"   }, // two unrelated images must stay separated
        { "iv",   2, "11"   },
        { "vi",   2, "11"   },
        { "vv",   1, "11"   }, // model without temporal merge
    };

    for (const auto & [spec, n_merge, expected] : cases) {
        auto parts  = make_parts(spec);
        auto groups = mtmd_group_mergeable_bitmaps(parts, n_merge);

        std::string actual;
        for (const auto & group : groups) {
            actual += std::to_string(group.size());
        }

        const std::string name = "\"" + spec + "\" with n_merge=" + std::to_string(n_merge);
        t.assert_equal("groups for " + name, expected, actual);

        size_t n_bitmap_parts = 0;
        for (const auto & p : parts) {
            n_bitmap_parts += p.bitmap != nullptr ? 1 : 0;
        }
        t.assert_equal("remaining bitmap parts for " + name, groups.size(), n_bitmap_parts);
    }
}

MAKE_TEST(test_temporal_merge_identity) {
    mtmd::bitmap_ptr a(mtmd_bitmap_init(32, 32, nullptr));
    mtmd::bitmap_ptr b(mtmd_bitmap_init(32, 32, nullptr));
    mtmd::bitmap_ptr c(mtmd_bitmap_init(32, 32, nullptr));
    mtmd_bitmap_set_id(a.get(), "frame-a");
    mtmd_bitmap_set_id(b.get(), "frame-b");
    mtmd_bitmap_set_id(c.get(), "frame-c");
    const auto ab = mtmd_bitmap_group_id({a.get(), b.get()});
    t.assert_equal("single image identity unchanged", std::string("frame-a"), mtmd_bitmap_group_id({a.get()}));
    t.assert_equal("same merged frames", ab, mtmd_bitmap_group_id({a.get(), b.get()}));
    t.assert_equal("second frame participates", true, ab != mtmd_bitmap_group_id({a.get(), c.get()}));
    t.assert_equal("frame order participates", true, ab != mtmd_bitmap_group_id({b.get(), a.get()}));
    t.assert_equal("empty group", std::string(), mtmd_bitmap_group_id({}));
    mtmd_bitmap_set_id(c.get(), nullptr);
    t.assert_equal("unknown second frame", std::string(), mtmd_bitmap_group_id({a.get(), c.get()}));
    t.assert_equal("unknown first frame", std::string(), mtmd_bitmap_group_id({c.get(), a.get()}));
    mtmd_bitmap_set_id(a.get(), "a:b");
    mtmd_bitmap_set_id(b.get(), "c");
    const auto delimited = mtmd_bitmap_group_id({a.get(), b.get()});
    mtmd_bitmap_set_id(a.get(), "a");
    mtmd_bitmap_set_id(b.get(), "b:c");
    t.assert_equal("unambiguous member boundaries", true, delimited != mtmd_bitmap_group_id({a.get(), b.get()}));
}

//
// mtmd decoder positions
//

MAKE_TEST(test_decoder_pos_minicpmv4_7) {
    // transformers 5.19 MiniCPMV4_7Model.get_rope_index, five text tokens then <image>, so the chunk starts at pos_0 = 6.
    // The chat template inserts "\n" after the image. llama.cpp does not, and these rows leave that token out.
    struct test_case {
        int ov_nx, ov_ny, n_col, n_row, nx, ny;
        llama_pos pos_text; // T, H and W of the first text token after the image are all this value
        std::vector<std::array<uint32_t, 3>> pos; // {Z, H, W} for every token of the chunk. Z is the RoPE origin, not the KV slot t
    };
    const llama_pos pos_0 = 6;
    const std::vector<test_case> cases = {
        // overview 5 wide by 2 high, four 7x2 crops, canvas 14 by 4. Text starts at 20.
        { 5, 2, 2, 2, 7, 2, 20, {
            {5, 5, 5}, {5, 5, 8}, {5, 5, 11}, {5, 5, 15}, {5, 5, 18}, // overview row 0
            {5, 8, 5}, {5, 8, 8}, {5, 8, 11}, {5, 8, 15}, {5, 8, 18}, // overview row 1
            {5, 9, 19}, {5, 5, 5},                                     // </image>, <slice>
            {5, 5, 5}, {5, 5, 6}, {5, 5, 7}, {5, 5, 8}, {5, 5, 9}, {5, 5, 10}, {5, 5, 11}, // crop (0,0) row 0
            {5, 6, 5}, {5, 6, 6}, {5, 6, 7}, {5, 6, 8}, {5, 6, 9}, {5, 6, 10}, {5, 6, 11}, // crop (0,0) row 1
            {5, 6, 11}, {5, 5, 12},                                                        // </slice>, <slice>
            {5, 5, 12}, {5, 5, 13}, {5, 5, 14}, {5, 5, 15}, {5, 5, 16}, {5, 5, 17}, {5, 5, 18}, // crop (0,1) row 0
            {5, 6, 12}, {5, 6, 13}, {5, 6, 14}, {5, 6, 15}, {5, 6, 16}, {5, 6, 17}, {5, 6, 18}, // crop (0,1) row 1
            {5, 6, 18}, {5, 6, 19}, {5, 7, 5},                                              // </slice>, newline, <slice>
            {5, 7, 5}, {5, 7, 6}, {5, 7, 7}, {5, 7, 8}, {5, 7, 9}, {5, 7, 10}, {5, 7, 11}, // crop (1,0) row 0
            {5, 8, 5}, {5, 8, 6}, {5, 8, 7}, {5, 8, 8}, {5, 8, 9}, {5, 8, 10}, {5, 8, 11}, // crop (1,0) row 1
            {5, 8, 11}, {5, 7, 12},                                                        // </slice>, <slice>
            {5, 7, 12}, {5, 7, 13}, {5, 7, 14}, {5, 7, 15}, {5, 7, 16}, {5, 7, 17}, {5, 7, 18}, // crop (1,1) row 0
            {5, 8, 12}, {5, 8, 13}, {5, 8, 14}, {5, 8, 15}, {5, 8, 16}, {5, 8, 17}, {5, 8, 18}, // crop (1,1) row 1
            {5, 8, 18},                                                                        // </slice>
        } },
        // overview 4 by 3, no crops. Text starts at 10.
        { 4, 3, 0, 0, 0, 0, 10, {
            {5, 5, 5}, {5, 5, 6}, {5, 5, 7}, {5, 5, 8}, // overview row 0
            {5, 6, 5}, {5, 6, 6}, {5, 6, 7}, {5, 6, 8}, // overview row 1
            {5, 7, 5}, {5, 7, 6}, {5, 7, 7}, {5, 7, 8}, // overview row 2
            {5, 8, 9},                                 // </image>
        } },
    };

    for (const auto & tc : cases) {
        const std::string name = std::to_string(tc.ov_nx) + "x" + std::to_string(tc.ov_ny) + " overview, " +
            std::to_string(tc.n_col) + "x" + std::to_string(tc.n_row) + " crops of " +
            std::to_string(tc.nx) + "x" + std::to_string(tc.ny);
        mtmd::input_chunk_ptr chunk(mtmd_test_create_canvas_chunk(tc.ov_nx, tc.ov_ny, tc.n_col, tc.n_row, tc.nx, tc.ny));
        const mtmd_image_tokens * image_tokens = mtmd_input_chunk_get_tokens_image(chunk.get());
        const size_t n_tokens = mtmd_image_tokens_get_n_tokens(image_tokens);
        t.assert_equal(name + " token count", tc.pos.size(), n_tokens);
        mtmd::input_chunk_ptr saved(mtmd_input_chunk_get_placeholder(chunk.get()));
        if (!t.assert_true(name + " placeholder reload", saved != nullptr)) {
            continue;
        }
        const auto * restored = mtmd_input_chunk_get_tokens_image(saved.get());
        if (!t.assert_true(name + " restored token count", n_tokens == mtmd_image_tokens_get_n_tokens(restored))) {
            continue;
        }

        // The mask orders cells by t, then (y, x) (llama_kv_cell_ext::is_2d_gt). Text must start after the last t.
        mtmd_decoder_pos prev{};
        for (size_t i = 0; i < n_tokens; i++) {
            const mtmd_decoder_pos got = mtmd_image_tokens_get_decoder_pos(image_tokens, pos_0, i);
            const auto cached = mtmd_image_tokens_get_decoder_pos(restored, pos_0, i);
            t.assert_true(name + " cached position " + std::to_string(i),
                std::tie(cached.t, cached.y, cached.x, cached.z) == std::tie(got.t, got.y, got.x, got.z));
            const auto & want = tc.pos[i];
            t.assert_equal(name + " Z " + std::to_string(i), want[0], got.z);
            t.assert_equal(name + " H " + std::to_string(i), want[1], got.y);
            t.assert_equal(name + " W " + std::to_string(i), want[2], got.x);
            if (i > 0) {
                t.assert_true(name + " order " + std::to_string(i),
                    std::tie(prev.t, prev.y, prev.x) < std::tie(got.t, got.y, got.x));
            }
            prev = got;
        }
        const llama_pos n_pos = mtmd_image_tokens_get_n_pos(image_tokens);
        t.assert_equal(name + " text position", tc.pos_text, pos_0 + n_pos);
        t.assert_true(name + " text is after the chunk", n_tokens > 0 && (llama_pos) prev.t < pos_0 + n_pos);
    }

    // one 1x1 slice: the markers need more KV positions than the 1x1 canvas, so the text starts one position after the last t
    {
        mtmd::input_chunk_ptr chunk(mtmd_test_create_canvas_chunk(1, 1, 1, 1, 1, 1));
        const mtmd_image_tokens * image_tokens = mtmd_input_chunk_get_tokens_image(chunk.get());
        const llama_pos n_pos = mtmd_image_tokens_get_n_pos(image_tokens);
        t.assert_equal("1x1 slice: text starts after the last KV position", (llama_pos) 4, n_pos);
        const size_t n_tokens = mtmd_image_tokens_get_n_tokens(image_tokens);
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(image_tokens, pos_0, n_tokens - 1);
        t.assert_true("1x1 slice: the chunk ends before the text", (llama_pos) last.t < pos_0 + n_pos);
    }
}

//
// Legacy image placeholder written by the fork before MiniCPM-V 4.7 (v3).
MAKE_TEST(test_image_placeholder_v3) {
    static const unsigned char wire[] = {
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x76, 0x33, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    mtmd::input_chunk_ptr chunk(mtmd_input_chunk_load(reinterpret_cast<const char *>(wire), sizeof(wire)));
    if (!t.assert_true("read v3 chunk", chunk != nullptr)) {
        return;
    }
    t.assert_equal("v3 id", std::string("v3"), std::string(mtmd_input_chunk_get_id(chunk.get())));
    t.assert_equal("v3 image tokens", size_t(6), mtmd_input_chunk_get_n_tokens(chunk.get()));
    t.assert_equal("v3 image positions", llama_pos(3), mtmd_input_chunk_get_n_pos(chunk.get()));
}

// mtmd_audio
//

MAKE_TEST(test_audio_preprocessor_conformer) {
    clip_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 512;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    // 0.4 s of tones, 0.2 s of silence, 0.4 s of a quiet tone
    const double pi = 3.14159265358979323846;
    const int sr = hparams.audio_sample_rate;
    std::vector<float> samples(sr, 0.0f);
    for (int i = 0; i < sr; i++) {
        const double ts = (double) i / sr;
        if (i < 0.4 * sr) {
            samples[i] = (float) (0.3 * std::sin(2 * pi * 300 * ts) + 0.2 * std::sin(2 * pi * 1200 * ts) + 0.1 * std::sin(2 * pi * 3500 * ts));
        } else if (i >= 0.6 * sr) {
            samples[i] = (float) (1e-3 * std::sin(2 * pi * 800 * ts));
        }
    }

    mtmd_audio_preprocessor_conformer preproc(hparams);
    preproc.initialize();
    std::vector<mtmd_audio_mel> mels;
    if (!t.assert_true("preprocess", preproc.preprocess(samples.data(), samples.size(), mels))) {
        return;
    }
    const mtmd_audio_mel & mel = mels[0];
    t.assert_equal("n_len", (int64_t) 101, mel.n_len);

    // reference values from NeMo AudioToMelSpectrogramPreprocessor (liquid-audio 1.3.0)
    // { mel bin, frame, value }
    const std::vector<std::tuple<int, int, float>> cases = {
        {   8,  0,  3.6104f }, // tones
        {  24, 50, -0.6371f }, // silence
        {  24, 60, -0.0476f }, // silence -> quiet tone
        { 100, 20, -0.0913f }, // tones, high bin
    };
    for (const auto & [bin, frame, expected] : cases) {
        const float actual = mel.data[bin * mel.n_len + frame];
        t.assert_true("mel[" + std::to_string(bin) + "][" + std::to_string(frame) + "] = " + std::to_string(actual) + ", expected " + std::to_string(expected), std::fabs(actual - expected) < 1e-3f);
    }
}

//
// main
//

int main(int argc, char ** argv) {
    testing t(std::cout);
    t.verbose = true;

    // usage: test-mtmd-impl [filter_regex]
    for (int i = 1; i < argc; i++) {
        t.set_filter(argv[i]);
    }

    for (const auto & e : test_registry::all()) {
        t.test(e.name, e.fn);
    }

    return t.summary();
}
