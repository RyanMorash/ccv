#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// SCALED_DOT_PRODUCT_ATTENTION.

TEST_SETUP()
{
	ccv_nnc_init();
}

#define NONE { .info = {} }
#define OFFSETS(count, ...) { .info = CPU_TENSOR_NHWC(32S, count), .values = (const int[]){ __VA_ARGS__ } }
#define VARLEN(_scale, _is_causal, _max_seqlen_q, _max_seqlen_kv) ccv_nnc_cmd(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, 0, ((ccv_nnc_cmd_param_t){.size={.dim={1,1,1}},.scaled_dot_product_attention={.scale=_scale,.is_causal=_is_causal,.is_varlen=1,.max_seqlen_q=_max_seqlen_q,.max_seqlen_kv=_max_seqlen_kv}}), 0)

PARITY_CASE("parity attention",
	{ .name = "self attention", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.158113883, 0), .input_size = 3, .inputs = { IN(NHWC(1, 256, 8, 40)), IN(NHWC(1, 256, 8, 40)), IN(NHWC(1, 256, 8, 40)) }, .output_size = 1, .outputs = { NHWC(1, 256, 8, 40) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "cross attention", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 192, 4, 64)), IN(NHWC(2, 77, 4, 64)), IN(NHWC(2, 77, 4, 64)) }, .output_size = 1, .outputs = { NHWC(2, 192, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "one head", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0883883476, 0), .input_size = 3, .inputs = { IN(NHWC(1, 333, 1, 128)), IN(NHWC(1, 333, 1, 128)), IN(NHWC(1, 333, 1, 128)) }, .output_size = 1, .outputs = { NHWC(1, 333, 1, 128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "in place", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 300, 4, 64)), IN(NHWC(2, 300, 4, 64)), IN(NHWC(2, 300, 4, 64)) }, .output_size = 1, .outputs = { NHWC(2, 300, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "joint text and image", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0883883476, 0), .input_size = 3, .inputs = { IN(NHWC(1, 1088, 24, 128)), IN(NHWC(1, 1088, 24, 128)), IN(NHWC(1, 1088, 24, 128)) }, .output_size = 1, .outputs = { NHWC(1, 1088, 24, 128) }, .kind = PARITY_ACCUM },
	{ .name = "UNet", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 1024, 10, 64)), IN(NHWC(2, 1024, 10, 64)), IN(NHWC(2, 1024, 10, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1024, 10, 64) }, .kind = PARITY_ACCUM },
	{ .name = "UNet with text", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 1024, 20, 64)), IN(NHWC(2, 77, 20, 64)), IN(NHWC(2, 77, 20, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1024, 20, 64) }, .kind = PARITY_ACCUM },
	{ .name = "video with text", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0883883476, 0), .input_size = 3, .inputs = { IN(NHWC(1, 780, 40, 128)), IN(NHWC(1, 512, 40, 128)), IN(NHWC(1, 512, 40, 128)) }, .output_size = 1, .outputs = { NHWC(1, 780, 40, 128) }, .kind = PARITY_ACCUM },
	{ .name = "wide heads", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0625000000, 0), .input_size = 3, .inputs = { IN(NHWC(1, 512, 12, 256)), IN(NHWC(1, 512, 12, 256)), IN(NHWC(1, 512, 12, 256)) }, .output_size = 1, .outputs = { NHWC(1, 512, 12, 256) }, .kind = PARITY_ACCUM },
	{ .name = "3 dimensions", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 333, 64)), IN(NHWC(2, 129, 64)), IN(NHWC(2, 129, 64)) }, .output_size = 1, .outputs = { NHWC(2, 333, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3 dimensions, wide", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0441941738, 0), .input_size = 3, .inputs = { IN(NHWC(1, 576, 512)), IN(NHWC(1, 576, 512)), IN(NHWC(1, 576, 512)) }, .output_size = 1, .outputs = { NHWC(1, 576, 512) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "one query, one key", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(1, 1, 3, 64)), IN(NHWC(1, 1, 3, 64)), IN(NHWC(1, 1, 3, 64)) }, .output_size = 1, .outputs = { NHWC(1, 1, 3, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "one query", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 1, 3, 64)), IN(NHWC(2, 300, 3, 64)), IN(NHWC(2, 300, 3, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 3, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "one key", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 300, 3, 64)), IN(NHWC(2, 1, 3, 64)), IN(NHWC(2, 1, 3, 64)) }, .output_size = 1, .outputs = { NHWC(2, 300, 3, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "around a block, smaller", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.176776695, 0), .input_size = 3, .inputs = { IN(NHWC(1, 127, 2, 32)), IN(NHWC(1, 255, 2, 32)), IN(NHWC(1, 255, 2, 32)) }, .output_size = 1, .outputs = { NHWC(1, 127, 2, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "around a block", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.176776695, 0), .input_size = 3, .inputs = { IN(NHWC(1, 128, 2, 32)), IN(NHWC(1, 256, 2, 32)), IN(NHWC(1, 256, 2, 32)) }, .output_size = 1, .outputs = { NHWC(1, 128, 2, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "around a block, larger", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.176776695, 0), .input_size = 3, .inputs = { IN(NHWC(1, 129, 2, 32)), IN(NHWC(1, 257, 2, 32)), IN(NHWC(1, 257, 2, 32)) }, .output_size = 1, .outputs = { NHWC(1, 129, 2, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "odd head dimension", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.113960576, 0), .input_size = 3, .inputs = { IN(NHWC(1, 131, 3, 77)), IN(NHWC(1, 67, 3, 77)), IN(NHWC(1, 67, 3, 77)) }, .output_size = 1, .outputs = { NHWC(1, 131, 3, 77) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "odd head dimension, one query", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.113960576, 0), .input_size = 3, .inputs = { IN(NHWC(1, 1, 3, 77)), IN(NHWC(1, 300, 3, 77)), IN(NHWC(1, 300, 3, 77)) }, .output_size = 1, .outputs = { NHWC(1, 1, 3, 77) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "odd head dimension, more keys than a block", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.152498570, 0), .input_size = 3, .inputs = { IN(NHWC(2, 150, 3, 43)), IN(NHWC(2, 600, 3, 43)), IN(NHWC(2, 600, 3, 43)) }, .output_size = 1, .outputs = { NHWC(2, 150, 3, 43) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "odd head dimension, wider values", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.152498570, 0), .input_size = 3, .inputs = { IN(NHWC(1, 150, 3, 43)), IN(NHWC(1, 300, 3, 43)), IN(NHWC(1, 300, 3, 67)) }, .output_size = 1, .outputs = { NHWC(1, 150, 3, 67) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "tiny head dimension", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.577350269, 0), .input_size = 3, .inputs = { IN(NHWC(1, 65, 5, 3)), IN(NHWC(1, 33, 5, 3)), IN(NHWC(1, 33, 5, 3)) }, .output_size = 1, .outputs = { NHWC(1, 65, 5, 3) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "head dimension of 1", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(1.00000000, 0), .input_size = 3, .inputs = { IN(NHWC(1, 65, 5, 1)), IN(NHWC(1, 33, 5, 1)), IN(NHWC(1, 33, 5, 1)) }, .output_size = 1, .outputs = { NHWC(1, 65, 5, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "wider values", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 100, 4, 64)), IN(NHWC(2, 90, 4, 64)), IN(NHWC(2, 90, 4, 96)) }, .output_size = 1, .outputs = { NHWC(2, 100, 4, 96) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "narrower values", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 100, 4, 64)), IN(NHWC(2, 90, 4, 64)), IN(NHWC(2, 90, 4, 24)) }, .output_size = 1, .outputs = { NHWC(2, 100, 4, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "head dimension above 512", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0395284708, 0), .input_size = 3, .inputs = { IN(NHWC(2, 65, 2, 640)), IN(NHWC(2, 130, 2, 640)), IN(NHWC(2, 130, 2, 640)) }, .output_size = 1, .outputs = { NHWC(2, 65, 2, 640) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "head dimension of 513", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0441510786, 0), .input_size = 3, .inputs = { IN(NHWC(1, 33, 1, 513)), IN(NHWC(1, 35, 1, 513)), IN(NHWC(1, 35, 1, 513)) }, .output_size = 1, .outputs = { NHWC(1, 33, 1, 513) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

// With fewer keys, the first queries see none. All of these zeros make for a small RMS, thus, need a larger k.
PARITY_CASE("parity attention, causal and grouped queries",
	{ .name = "causal", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.176776695, 1), .input_size = 3, .inputs = { IN(NHWC(1, 128, 4, 32)), IN(NHWC(1, 128, 4, 32)), IN(NHWC(1, 128, 4, 32)) }, .output_size = 1, .outputs = { NHWC(1, 128, 4, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "causal, text encoder", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(1, 512, 12, 64)), IN(NHWC(1, 512, 12, 64)), IN(NHWC(1, 512, 12, 64)) }, .output_size = 1, .outputs = { NHWC(1, 512, 12, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "causal, odd", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.117851130, 1), .input_size = 3, .inputs = { IN(NHWC(2, 333, 3, 72)), IN(NHWC(2, 333, 3, 72)), IN(NHWC(2, 333, 3, 72)) }, .output_size = 1, .outputs = { NHWC(2, 333, 3, 72) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "causal, one new query", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(1, 1, 4, 64)), IN(NHWC(1, 65, 4, 64)), IN(NHWC(1, 65, 4, 64)) }, .output_size = 1, .outputs = { NHWC(1, 1, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "causal, more keys", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(2, 17, 4, 64)), IN(NHWC(2, 300, 4, 64)), IN(NHWC(2, 300, 4, 64)) }, .output_size = 1, .outputs = { NHWC(2, 17, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "causal, more keys than a block", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(1, 130, 4, 64)), IN(NHWC(1, 515, 4, 64)), IN(NHWC(1, 515, 4, 64)) }, .output_size = 1, .outputs = { NHWC(1, 130, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "causal, fewer keys", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(2, 300, 4, 64)), IN(NHWC(2, 17, 4, 64)), IN(NHWC(2, 17, 4, 64)) }, .output_size = 1, .outputs = { NHWC(2, 300, 4, 64) }, .kind = PARITY_ACCUM, .k = 4, .views = PARITY_VIEWS },
	{ .name = "causal, 3 dimensions", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(2, 200, 64)), IN(NHWC(2, 200, 64)), IN(NHWC(2, 200, 64)) }, .output_size = 1, .outputs = { NHWC(2, 200, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "causal, head dimension above 512", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0438529010, 1), .input_size = 3, .inputs = { IN(NHWC(1, 40, 2, 520)), IN(NHWC(1, 40, 2, 520)), IN(NHWC(1, 40, 2, 520)) }, .output_size = 1, .outputs = { NHWC(1, 40, 2, 520) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "causal, head dimension above 512, fewer keys", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0438529010, 1), .input_size = 3, .inputs = { IN(NHWC(2, 40, 2, 520)), IN(NHWC(2, 33, 2, 520)), IN(NHWC(2, 33, 2, 520)) }, .output_size = 1, .outputs = { NHWC(2, 40, 2, 520) }, .kind = PARITY_ACCUM, .k = 4, .views = PARITY_VIEWS },
	{ .name = "causal with a mask", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 4, .inputs = { IN(NHWC(2, 90, 4, 64)), IN(NHWC(2, 97, 4, 64)), IN(NHWC(2, 97, 4, 64)), IN(NHWC(2, 1, 90, 97)) }, .output_size = 1, .outputs = { NHWC(2, 90, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 190, 16, 64)), IN(NHWC(2, 190, 4, 64)), IN(NHWC(2, 190, 4, 64)) }, .output_size = 1, .outputs = { NHWC(2, 190, 16, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries, in place", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(2, 190, 6, 64)), IN(NHWC(2, 190, 2, 64)), IN(NHWC(2, 190, 2, 64)) }, .output_size = 1, .outputs = { NHWC(2, 190, 6, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "grouped queries, one key head", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 3, .inputs = { IN(NHWC(1, 190, 4, 64)), IN(NHWC(1, 77, 1, 64)), IN(NHWC(1, 77, 1, 64)) }, .output_size = 1, .outputs = { NHWC(1, 190, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries, wider values", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.176776695, 0), .input_size = 3, .inputs = { IN(NHWC(2, 100, 8, 32)), IN(NHWC(2, 90, 2, 32)), IN(NHWC(2, 90, 2, 48)) }, .output_size = 1, .outputs = { NHWC(2, 100, 8, 48) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries, one new query", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0883883476, 0), .input_size = 3, .inputs = { IN(NHWC(1, 1, 32, 128)), IN(NHWC(1, 165, 8, 128)), IN(NHWC(1, 165, 8, 128)) }, .output_size = 1, .outputs = { NHWC(1, 1, 32, 128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries, one new query of two batches", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(2, 1, 16, 64)), IN(NHWC(2, 300, 4, 64)), IN(NHWC(2, 300, 4, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 16, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries, causal", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 3, .inputs = { IN(NHWC(1, 384, 32, 64)), IN(NHWC(1, 384, 8, 64)), IN(NHWC(1, 384, 8, 64)) }, .output_size = 1, .outputs = { NHWC(1, 384, 32, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries, causal, more keys", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.117851130, 1), .input_size = 3, .inputs = { IN(NHWC(2, 33, 16, 72)), IN(NHWC(2, 290, 8, 72)), IN(NHWC(2, 290, 8, 72)) }, .output_size = 1, .outputs = { NHWC(2, 33, 16, 72) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grouped queries, head dimension above 512", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0435194140, 0), .input_size = 3, .inputs = { IN(NHWC(2, 50, 6, 528)), IN(NHWC(2, 60, 2, 528)), IN(NHWC(2, 60, 2, 528)) }, .output_size = 1, .outputs = { NHWC(2, 50, 6, 528) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity attention with a mask",
	{ .name = "with an additive mask", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.176776695, 0), .input_size = 4, .inputs = { IN(NHWC(1, 128, 4, 32)), IN(NHWC(1, 77, 4, 32)), IN(NHWC(1, 77, 4, 32)), IN(NHWC(1, 1, 128, 77)) }, .output_size = 1, .outputs = { NHWC(1, 128, 4, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask for each batch", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(3, 128, 4, 64)), IN(NHWC(3, 300, 4, 64)), IN(NHWC(3, 300, 4, 64)), IN(NHWC(3, 1, 128, 300)) }, .output_size = 1, .outputs = { NHWC(3, 128, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask for each head", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(2, 129, 4, 64)), IN(NHWC(2, 300, 4, 64)), IN(NHWC(2, 300, 4, 64)), IN(NHWC(1, 4, 129, 300)) }, .output_size = 1, .outputs = { NHWC(2, 129, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask for each batch and head", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(2, 129, 4, 64)), IN(NHWC(2, 131, 4, 64)), IN(NHWC(2, 131, 4, 64)), IN(NHWC(2, 4, 129, 131)) }, .output_size = 1, .outputs = { NHWC(2, 129, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask with 3 dimensions", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(1, 129, 4, 64)), IN(NHWC(1, 131, 4, 64)), IN(NHWC(1, 131, 4, 64)), IN(NHWC(1, 129, 131)) }, .output_size = 1, .outputs = { NHWC(1, 129, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask, attention with 3 dimensions", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(2, 129, 64)), IN(NHWC(2, 131, 64)), IN(NHWC(2, 131, 64)), IN(NHWC(2, 1, 129, 131)) }, .output_size = 1, .outputs = { NHWC(2, 129, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask, one query", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(2, 1, 4, 64)), IN(NHWC(2, 131, 4, 64)), IN(NHWC(2, 131, 4, 64)), IN(NHWC(2, 1, 1, 131)) }, .output_size = 1, .outputs = { NHWC(2, 1, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask, one key", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(2, 131, 4, 64)), IN(NHWC(2, 1, 4, 64)), IN(NHWC(2, 1, 4, 64)), IN(NHWC(2, 1, 131, 1)) }, .output_size = 1, .outputs = { NHWC(2, 131, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask, grouped queries", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(2, 129, 8, 64)), IN(NHWC(2, 131, 2, 64)), IN(NHWC(2, 131, 2, 64)), IN(NHWC(2, 1, 129, 131)) }, .output_size = 1, .outputs = { NHWC(2, 129, 8, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask for each head, grouped queries", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(2, 129, 8, 64)), IN(NHWC(2, 131, 2, 64)), IN(NHWC(2, 131, 2, 64)), IN(NHWC(1, 8, 129, 131)) }, .output_size = 1, .outputs = { NHWC(2, 129, 8, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "mask, head dimension above 512", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0435194140, 0), .input_size = 4, .inputs = { IN(NHWC(2, 50, 2, 528)), IN(NHWC(2, 60, 2, 528)), IN(NHWC(2, 60, 2, 528)), IN(NHWC(2, 2, 50, 60)) }, .output_size = 1, .outputs = { NHWC(2, 50, 2, 528) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "wide mask", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 4, .inputs = { IN(NHWC(1, 200, 4, 64)), IN(NHWC(1, 200, 4, 64)), IN(NHWC(1, 200, 4, 64)), IN(NHWC(1, 1, 200, 200), .std = 20) }, .output_size = 1, .outputs = { NHWC(1, 200, 4, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

// Two multiplications after each other, and the attention between them is rounded.
PARITY_CASE("parity attention with the output projection",
	{ .name = "projection", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 5, .inputs = { IN(NHWC(2, 256, 8, 64)), IN(NHWC(2, 256, 8, 64)), IN(NHWC(2, 256, 8, 64)), NONE, IN(NHWC(512, 512), .std = 0.05) }, .output_size = 3, .outputs = { NHWC(2, 256, 512), NHWC(2, 256, 8), NHWC(2, 256, 8, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection with bias", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 6, .inputs = { IN(NHWC(2, 256, 8, 64)), IN(NHWC(2, 77, 8, 64)), IN(NHWC(2, 77, 8, 64)), NONE, IN(NHWC(512, 512), .std = 0.05), IN(NHWC(512)) }, .output_size = 3, .outputs = { NHWC(2, 256, 512), NHWC(2, 256, 8), NHWC(2, 256, 8, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, odd", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.152498570, 0), .input_size = 6, .inputs = { IN(NHWC(3, 77, 3, 43)), IN(NHWC(3, 33, 3, 43)), IN(NHWC(3, 33, 3, 43)), NONE, IN(NHWC(129, 129), .std = 0.05), IN(NHWC(129)) }, .output_size = 3, .outputs = { NHWC(3, 77, 129), NHWC(3, 77, 3), NHWC(3, 77, 3, 43) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, wider values", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 6, .inputs = { IN(NHWC(2, 77, 4, 64)), IN(NHWC(2, 33, 4, 64)), IN(NHWC(2, 33, 4, 96)), NONE, IN(NHWC(384, 384), .std = 0.05), IN(NHWC(384)) }, .output_size = 3, .outputs = { NHWC(2, 77, 384), NHWC(2, 77, 4), NHWC(2, 77, 4, 96) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, 3 dimensions", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0883883476, 0), .input_size = 6, .inputs = { IN(NHWC(2, 77, 128)), IN(NHWC(2, 33, 128)), IN(NHWC(2, 33, 128)), NONE, IN(NHWC(128, 128), .std = 0.05), IN(NHWC(128)) }, .output_size = 3, .outputs = { NHWC(2, 77, 128), NHWC(2, 77, 1), NHWC(2, 77, 128) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, causal, grouped queries", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 1), .input_size = 5, .inputs = { IN(NHWC(2, 120, 8, 64)), IN(NHWC(2, 120, 2, 64)), IN(NHWC(2, 120, 2, 64)), NONE, IN(NHWC(512, 512), .std = 0.05) }, .output_size = 3, .outputs = { NHWC(2, 120, 512), NHWC(2, 120, 8), NHWC(2, 120, 8, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, with a mask", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 6, .inputs = { IN(NHWC(2, 120, 8, 64)), IN(NHWC(2, 130, 8, 64)), IN(NHWC(2, 130, 8, 64)), IN(NHWC(1, 1, 120, 130)), IN(NHWC(512, 512), .std = 0.05), IN(NHWC(512)) }, .output_size = 3, .outputs = { NHWC(2, 120, 512), NHWC(2, 120, 8), NHWC(2, 120, 8, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, head dimension above 512", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.0395284708, 0), .input_size = 6, .inputs = { IN(NHWC(1, 60, 2, 640)), IN(NHWC(1, 60, 2, 640)), IN(NHWC(1, 60, 2, 640)), NONE, IN(NHWC(1280, 1280), .std = 0.05), IN(NHWC(1280)) }, .output_size = 3, .outputs = { NHWC(1, 60, 1280), NHWC(1, 60, 2), NHWC(1, 60, 2, 640) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, 8 bits", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 6, .inputs = { IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), NONE, IN(NHWC(768, 768), .std = 0.05, .qx = 8), IN(NHWC(768)) }, .output_size = 3, .outputs = { NHWC(1, 256, 768), NHWC(1, 256, 12), NHWC(1, 256, 12, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, 6 bits", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 5, .inputs = { IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), NONE, IN(NHWC(768, 768), .std = 0.05, .qx = 6) }, .output_size = 3, .outputs = { NHWC(1, 256, 768), NHWC(1, 256, 12), NHWC(1, 256, 12, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, 4 bits", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 6, .inputs = { IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), NONE, IN(NHWC(768, 768), .std = 0.05, .qx = 4), IN(NHWC(768)) }, .output_size = 3, .outputs = { NHWC(1, 256, 768), NHWC(1, 256, 12), NHWC(1, 256, 12, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, 8 bits by row", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 6, .inputs = { IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), NONE, IN(NHWC(768, 768), .std = 0.05, .qx = PARITY_8I_ROWWISE), IN(NHWC(768)) }, .output_size = 3, .outputs = { NHWC(1, 256, 768), NHWC(1, 256, 12), NHWC(1, 256, 12, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "projection, 4 bits by row, rotated", .cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125000000, 0), .input_size = 6, .inputs = { IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), IN(NHWC(1, 256, 12, 64)), NONE, IN(NHWC(768, 768), .std = 0.05, .qx = PARITY_8I_ROWWISE_X | CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256), IN(NHWC(768)) }, .output_size = 3, .outputs = { NHWC(1, 256, 768), NHWC(1, 256, 12), NHWC(1, 256, 12, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS })

PARITY_CASE("parity attention with variable lengths",
	{ .name = "one length", .cmd = VARLEN(0.125000000, 0, 130, 140), .input_size = 8, .inputs = { IN(NHWC(1, 130, 3, 64)), IN(NHWC(1, 140, 3, 64)), IN(NHWC(1, 140, 3, 64)), NONE, NONE, NONE, OFFSETS(2, 0, 130), OFFSETS(2, 0, 140) }, .output_size = 1, .outputs = { NHWC(1, 130, 3, 64) }, .kind = PARITY_ACCUM },
	{ .name = "same lengths", .cmd = VARLEN(0.125000000, 0, 64, 77), .input_size = 8, .inputs = { IN(NHWC(1, 256, 3, 64)), IN(NHWC(1, 308, 3, 64)), IN(NHWC(1, 308, 3, 64)), NONE, NONE, NONE, OFFSETS(5, 0, 64, 128, 192, 256), OFFSETS(5, 0, 77, 154, 231, 308) }, .output_size = 1, .outputs = { NHWC(1, 256, 3, 64) }, .kind = PARITY_ACCUM },
	{ .name = "different lengths", .cmd = VARLEN(0.125000000, 0, 135, 137), .input_size = 8, .inputs = { IN(NHWC(1, 400, 3, 64)), IN(NHWC(1, 158, 3, 64)), IN(NHWC(1, 158, 3, 64)), NONE, NONE, NONE, OFFSETS(7, 0, 2, 5, 9, 137, 265, 400), OFFSETS(7, 0, 3, 7, 12, 20, 157, 158) }, .output_size = 1, .outputs = { NHWC(1, 400, 3, 64) }, .kind = PARITY_ACCUM },
	{ .name = "windows", .cmd = VARLEN(0.125000000, 0, 120, 197), .input_size = 8, .inputs = { IN(NHWC(1, 460, 3, 64)), IN(NHWC(1, 922, 3, 64)), IN(NHWC(1, 922, 3, 64)), NONE, NONE, NONE, OFFSETS(7, 0, 120, 240, 360, 400, 440, 460), OFFSETS(7, 0, 197, 394, 591, 708, 825, 922) }, .output_size = 1, .outputs = { NHWC(1, 460, 3, 64) }, .kind = PARITY_ACCUM },
	{ .name = "causal, different lengths", .cmd = VARLEN(0.125000000, 1, 200, 200), .input_size = 8, .inputs = { IN(NHWC(1, 300, 3, 64)), IN(NHWC(1, 300, 3, 64)), IN(NHWC(1, 300, 3, 64)), NONE, NONE, NONE, OFFSETS(4, 0, 7, 100, 300), OFFSETS(4, 0, 7, 100, 300) }, .output_size = 1, .outputs = { NHWC(1, 300, 3, 64) }, .kind = PARITY_ACCUM },
	{ .name = "causal, fewer keys", .cmd = VARLEN(0.125000000, 1, 130, 120), .input_size = 8, .inputs = { IN(NHWC(1, 190, 3, 64)), IN(NHWC(1, 150, 3, 64)), IN(NHWC(1, 150, 3, 64)), NONE, NONE, NONE, OFFSETS(5, 0, 20, 40, 60, 190), OFFSETS(5, 0, 4, 8, 30, 150) }, .output_size = 1, .outputs = { NHWC(1, 190, 3, 64) }, .kind = PARITY_ACCUM, .k = 4 },
	{ .name = "grouped queries", .cmd = VARLEN(0.125000000, 0, 64, 64), .input_size = 8, .inputs = { IN(NHWC(1, 150, 8, 64)), IN(NHWC(1, 149, 2, 64)), IN(NHWC(1, 149, 2, 64)), NONE, NONE, NONE, OFFSETS(4, 0, 64, 128, 150), OFFSETS(4, 0, 64, 128, 149) }, .output_size = 1, .outputs = { NHWC(1, 150, 8, 64) }, .kind = PARITY_ACCUM },
	{ .name = "grouped queries, causal", .cmd = VARLEN(0.125000000, 1, 64, 70), .input_size = 8, .inputs = { IN(NHWC(1, 150, 8, 64)), IN(NHWC(1, 165, 2, 64)), IN(NHWC(1, 165, 2, 64)), NONE, NONE, NONE, OFFSETS(4, 0, 64, 128, 150), OFFSETS(4, 0, 70, 140, 165) }, .output_size = 1, .outputs = { NHWC(1, 150, 8, 64) }, .kind = PARITY_ACCUM },
	{ .name = "head dimension above 512", .cmd = VARLEN(0.0438529010, 0, 20, 30), .input_size = 8, .inputs = { IN(NHWC(1, 51, 2, 520)), IN(NHWC(1, 64, 2, 520)), IN(NHWC(1, 64, 2, 520)), NONE, NONE, NONE, OFFSETS(4, 0, 20, 40, 51), OFFSETS(4, 0, 30, 60, 64) }, .output_size = 1, .outputs = { NHWC(1, 51, 2, 520) }, .kind = PARITY_ACCUM })

// Runs a command on GPU with FP32 tensors on CPU, in the given data type.
static int attention_exec(const ccv_nnc_cmd_t cmd, const int datatype, const int device_id, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size)
{
	ccv_nnc_tensor_t* tensors[2][PARITY_MAX_IO] = {};
	ccv_nnc_tensor_t* const* const all[2] = { inputs, outputs };
	const int sizes[2] = { input_size, output_size };
	int i, j;
	for (i = 0; i < 2; i++)
		for (j = 0; j < sizes[i]; j++)
			if (all[i][j])
			{
				ccv_nnc_tensor_param_t params = all[i][j]->info;
				if (params.datatype == CCV_32F)
					params.datatype = datatype;
				tensors[i][j] = ccv_nnc_tensor_new(0, parity_device_params(params, device_id), 0);
				ccv_nnc_tensor_t* const typed = ccv_nnc_tensor_new(0, params, 0);
				parity_from_float(all[i][j]->data.f32, typed->data.u8, ccv_nnc_tensor_count(params), params.datatype);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(typed), TENSOR_LIST(tensors[i][j]), 0);
				ccv_nnc_tensor_free(typed);
			}
	ccv_nnc_cmd_t gpu_cmd = cmd;
	gpu_cmd.backend = PARITY_BACKEND;
	const int status = ccv_nnc_cmd_exec(gpu_cmd, ccv_nnc_no_hint, 0, tensors[0], input_size, tensors[1], output_size, 0);
	for (j = 0; j < output_size; j++)
		if (outputs[j])
		{
			ccv_nnc_tensor_param_t params = outputs[j]->info;
			params.datatype = datatype;
			ccv_nnc_tensor_t* const typed = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensors[1][j]), TENSOR_LIST(typed), 0);
			parity_to_float(typed->data.u8, outputs[j]->data.f32, ccv_nnc_tensor_count(params), datatype);
			ccv_nnc_tensor_free(typed);
		}
	for (i = 0; i < 2; i++)
		for (j = 0; j < sizes[i]; j++)
			if (tensors[i][j])
				ccv_nnc_tensor_free(tensors[i][j]);
	return status;
}

static ccv_nnc_tensor_t* attention_random(const ccv_nnc_tensor_param_t params, const float std, dsfmt_t* const dsfmt)
{
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, params, 0);
	const size_t count = ccv_nnc_tensor_count(params);
	size_t i;
	for (i = 0; i < count; i++)
		tensor->data.f32[i] = parity_random(dsfmt, 0, 0, std);
	return tensor;
}

static const int attention_datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };

#define DEVICE_AND_DATATYPE(_device_id, _datatype) \
	const int __device_count__ = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); \
	int _device_id, __datatype__; \
	for (_device_id = 0; _device_id < __device_count__; _device_id++) \
		for (__datatype__ = 0; __datatype__ < 3; __datatype__++) \
			for (int _datatype = attention_datatypes[__datatype__], __once__ = 1; __once__; __once__ = 0)

TEST_CASE("attention with keys that are masked out")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	// Each query sees the keys in [begin, end). The softmax is computed over blocks of keys, a whole block of these can be masked out.
	static const int ranges[][2] = { { 0, 700 }, { 1, 700 }, { 127, 128 }, { 128, 129 }, { 129, 400 }, { 255, 700 }, { 256, 257 }, { 257, 700 }, { 383, 384 }, { 384, 640 }, { 511, 513 }, { 512, 700 }, { 640, 641 }, { 699, 700 }, { 0, 1 }, { 0, 128 }, { 0, 256 } };
	enum { R = sizeof(ranges) / sizeof(ranges[0]), C = 700 };
	int head_dim, algorithm;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 10);
	for (head_dim = 64; head_dim <= 576; head_dim += 512)
	{
		ccv_nnc_tensor_t* const q = attention_random(NHWC(1, R, 2, head_dim), 1, &dsfmt);
		ccv_nnc_tensor_t* const k = attention_random(NHWC(1, C, 2, head_dim), 1, &dsfmt);
		ccv_nnc_tensor_t* const v = attention_random(NHWC(1, C, 2, head_dim), 1, &dsfmt);
		ccv_nnc_tensor_t* const mask = ccv_nnc_tensor_new(0, NHWC(1, 1, R, C), 0);
		int i, j;
		for (i = 0; i < R; i++)
			for (j = 0; j < C; j++)
				mask->data.f32[i * C + j] = j >= ranges[i][0] && j < ranges[i][1] ? 0 : -INFINITY;
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, q->info, 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, q->info, 0);
		DEVICE_AND_DATATYPE(device_id, datatype)
		{
			for (algorithm = -1; algorithm <= 1; algorithm += 2)
			{
				ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(1 / sqrt(head_dim), 0);
				cmd.backend = CCV_NNC_BACKEND_CPU_REF;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(q, k, v, mask), TENSOR_LIST(b), 0), CCV_NNC_EXEC_SUCCESS, "reference");
				cmd.algorithm = algorithm;
				REQUIRE_EQ(attention_exec(cmd, datatype, device_id, TENSOR_LIST(q, k, v, mask), TENSOR_LIST(a)), CCV_NNC_EXEC_SUCCESS, "should support a mask");
				// The inputs are not rounded for the reference.
				const parity_stat_t stat = parity_compare(a->data.f32, b->data.f32, R * 2 * head_dim, PARITY_ACCUM, (datatype == CCV_32F ? 64 : 8) * parity_epsilon(datatype));
				REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s with a head dimension of %d, algorithm %d: %ld over, %ld not finite, max error %g", parity_datatype_name(datatype), head_dim, algorithm, stat.over, stat.nonfinite, stat.max_abs);
			}
		}
		ccv_nnc_tensor_free(q);
		ccv_nnc_tensor_free(k);
		ccv_nnc_tensor_free(v);
		ccv_nnc_tensor_free(mask);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
	}
}

// Integers in [begin, end], these are exact in every data type if they are not above 256.
static float attention_integer(dsfmt_t* const dsfmt, const int begin, const int end)
{
	return begin + (int)(dsfmt_genrand_uint32(dsfmt) % (end - begin + 1));
}

TEST_CASE("attention with equal, negative and large scores")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	enum { ZERO, MINUS_ONE, MINUS_THIRTY, NEGATIVE, LARGE, LARGE_VALUES, PATTERNS };
	static const char* const names[] = { "scores of 0", "equal negative scores", "equal scores far below 0", "negative scores", "dot products above 65504", "large values" };
	static const int sizes[][2] = { { 4096, 77 }, { 300, 4429 } }; // An image that looks at a prompt, and at itself with a prompt.
	int s, head_dim, pattern, algorithm;
	size_t i, j;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 15);
	for (s = 0; s < 2; s++)
		for (head_dim = 64; head_dim <= 128; head_dim += 64)
			for (pattern = 0; pattern < PATTERNS; pattern++)
			{
				const int R = sizes[s][0], C = sizes[s][1];
				ccv_nnc_tensor_t* const q = ccv_nnc_tensor_new(0, NHWC(1, R, 2, head_dim), 0);
				ccv_nnc_tensor_t* const k = ccv_nnc_tensor_new(0, NHWC(1, C, 2, head_dim), 0);
				ccv_nnc_tensor_t* const v = ccv_nnc_tensor_new(0, NHWC(1, C, 2, head_dim), 0);
				ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, q->info, 0);
				ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, q->info, 0);
				const size_t q_count = ccv_nnc_tensor_count(q->info);
				const size_t k_count = ccv_nnc_tensor_count(k->info);
				for (i = 0; i < q_count; i++)
					q->data.f32[i] = pattern == NEGATIVE ? attention_integer(&dsfmt, 1, 3) : (pattern == MINUS_ONE ? 1 : (pattern == MINUS_THIRTY ? 30 : 0));
				for (i = 0; i < k_count; i++)
				{
					k->data.f32[i] = pattern == NEGATIVE ? attention_integer(&dsfmt, -3, -1) : (pattern == LARGE ? attention_integer(&dsfmt, -60, 60) : (pattern == MINUS_THIRTY ? -30 : -1));
					// If every key has the same weight, only some of them have a value, thus, it shows if the sum doesn't have all of them.
					v->data.f32[i] = pattern == LARGE_VALUES ? 256 * attention_integer(&dsfmt, 116, 123) : (pattern > MINUS_THIRTY ? attention_integer(&dsfmt, -60, 60) : (i / (2 * head_dim) < 64 ? 64 : 0));
				}
				if (pattern == LARGE) // Query i looks at key i, and this dot product is above 65504.
					for (i = 0; i < R; i++)
						for (j = 0; j < 2 * head_dim; j++)
						{
							float* const key = k->data.f32 + (i % C) * 2 * head_dim + j;
							if (i < C)
								*key = *key < 0 ? -60 : 60;
							q->data.f32[i * 2 * head_dim + j] = *key;
						}
				ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(1 / sqrt(head_dim), 0);
				cmd.backend = CCV_NNC_BACKEND_CPU_REF;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(q, k, v), TENSOR_LIST(b), 0), CCV_NNC_EXEC_SUCCESS, "reference");
				if (pattern <= MINUS_THIRTY)
					REQUIRE_EQ_WITH_TOLERANCE(b->data.f32[0], 64. * 64 / C, 1e-3 * 64 * 64 / C, "every key has the same weight");
				DEVICE_AND_DATATYPE(device_id, datatype)
				{
					for (algorithm = -1; algorithm <= 1; algorithm += 2) // The fused kernel of oneDNN, and our own way.
					{
						cmd.algorithm = algorithm;
						REQUIRE_EQ(attention_exec(cmd, datatype, device_id, TENSOR_LIST(q, k, v), TENSOR_LIST(a)), CCV_NNC_EXEC_SUCCESS, "should run");
						// The reference is in FP32 too, and the rounding error of a large score makes a relative one.
						const parity_stat_t stat = parity_compare(a->data.f32, b->data.f32, q_count, PARITY_ACCUM, (datatype == CCV_32F ? 4 : 1) * parity_tolerance(PARITY_ACCUM, datatype) * parity_epsilon(datatype));
						if (getenv("PARITY_VERBOSE"))
							printf("\n\t%s, %s, %d keys, head dimension of %d, algorithm %d on GPU %d: %ld over, %ld not finite, max error %.3g epsilon", names[pattern], parity_datatype_name(datatype), C, head_dim, algorithm, device_id, stat.over, stat.nonfinite, stat.max_rel / parity_epsilon(datatype));
						REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s, %s, %d keys, head dimension of %d, algorithm %d on GPU %d: %ld over, %ld not finite, max error %g epsilon", names[pattern], parity_datatype_name(datatype), C, head_dim, algorithm, device_id, stat.over, stat.nonfinite, stat.max_rel / parity_epsilon(datatype));
					}
				}
				ccv_nnc_tensor_free(q);
				ccv_nnc_tensor_free(k);
				ccv_nnc_tensor_free(v);
				ccv_nnc_tensor_free(a);
				ccv_nnc_tensor_free(b);
			}
}

TEST_CASE("attention propagates NaN and infinity")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	enum { R = 150, C = 290, H = 2, D = 64 };
	const float values[] = { NAN, INFINITY, -INFINITY };
	int kind, input, l, algorithm, i, j;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 11);
	DEVICE_AND_DATATYPE(device_id, datatype)
	{
		for (algorithm = -1; algorithm <= 1; algorithm += 2)
			for (kind = 0; kind < 3; kind++) // No mask, causal, mask.
				for (input = 0; input < 3; input++)
					for (l = 0; l < 3; l++)
					{
						ccv_nnc_tensor_t* const q = attention_random(NHWC(1, R, H, D), 1, &dsfmt);
						ccv_nnc_tensor_t* const k = attention_random(NHWC(1, C, H, D), 1, &dsfmt);
						ccv_nnc_tensor_t* const v = attention_random(NHWC(1, C, H, D), 1, &dsfmt);
						ccv_nnc_tensor_t* const mask = kind == 2 ? attention_random(NHWC(1, 1, R, C), 1, &dsfmt) : 0;
						// In one head, for one query or one key that all queries can see.
						const int row = input == 0 ? 131 : 135;
						ccv_nnc_tensor_t* const x = input == 0 ? q : (input == 1 ? k : v);
						x->data.f32[(row * H + 1) * D + 7] = values[l];
						ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, NHWC(1, R, H, D), 0);
						ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, NHWC(1, R, H, D), 0);
						ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125, kind == 1);
						cmd.backend = CCV_NNC_BACKEND_CPU_REF;
						REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(q, k, v, mask), TENSOR_LIST(b), 0), CCV_NNC_EXEC_SUCCESS, "reference");
						cmd.algorithm = algorithm;
						REQUIRE_EQ(attention_exec(cmd, datatype, device_id, TENSOR_LIST(q, k, v, mask), TENSOR_LIST(a)), CCV_NNC_EXEC_SUCCESS, "should run");
						int count = 0, missed = 0, wrong = 0;
						for (i = 0; i < R; i++)
							for (j = 0; j < H * D; j++)
							{
								const float expected = b->data.f32[i * H * D + j];
								const float actual = a->data.f32[i * H * D + j];
								count += !isfinite(expected);
								missed += !isfinite(expected) && isfinite(actual);
								wrong += isfinite(expected) && !isfinite(actual);
							}
						REQUIRE(count > 0 && missed == 0 && wrong == 0, "%s, algorithm %d, kind %d, input %d has %f: %d are not finite, %d of them missed, %d more than expected", parity_datatype_name(datatype), algorithm, kind, input, values[l], count, missed, wrong);
						ccv_nnc_tensor_free(q);
						ccv_nnc_tensor_free(k);
						ccv_nnc_tensor_free(v);
						if (mask)
							ccv_nnc_tensor_free(mask);
						ccv_nnc_tensor_free(a);
						ccv_nnc_tensor_free(b);
					}
	}
}

TEST_CASE("attention with the output projection keeps the attention if there is a tensor for it")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	enum { B = 2, R = 70, H = 4, D = 64 };
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 12);
	ccv_nnc_tensor_t* const q = attention_random(NHWC(B, R, H, D), 1, &dsfmt);
	ccv_nnc_tensor_t* const k = attention_random(NHWC(B, R, H, D), 1, &dsfmt);
	ccv_nnc_tensor_t* const v = attention_random(NHWC(B, R, H, D), 1, &dsfmt);
	ccv_nnc_tensor_t* const w = attention_random(NHWC(H * D, H * D), 0.05, &dsfmt);
	ccv_nnc_tensor_t* const bias = attention_random(NHWC(H * D), 1, &dsfmt);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, NHWC(B, R, H * D), 0);
	ccv_nnc_tensor_t* const bc = ccv_nnc_tensor_new(0, NHWC(B, R, H, D), 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, NHWC(B, R, H * D), 0);
	ccv_nnc_tensor_t* const ac = ccv_nnc_tensor_new(0, NHWC(B, R, H, D), 0);
	ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125, 0);
	cmd.backend = CCV_NNC_BACKEND_CPU_REF;
	REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(q, k, v, 0, w, bias), TENSOR_LIST(b, 0, bc), 0), CCV_NNC_EXEC_SUCCESS, "reference");
	DEVICE_AND_DATATYPE(device_id, datatype)
	{
		const double tolerance = (datatype == CCV_32F ? 64 : 8) * parity_epsilon(datatype);
		parity_stat_t stat;
		REQUIRE_EQ(attention_exec(cmd, datatype, device_id, TENSOR_LIST(q, k, v, 0, w, bias), TENSOR_LIST(a, 0, ac)), CCV_NNC_EXEC_SUCCESS, "should run with the attention");
		stat = parity_compare(a->data.f32, b->data.f32, B * R * H * D, PARITY_ACCUM, tolerance);
		REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s: %ld of the projection over, max error %g", parity_datatype_name(datatype), stat.over, stat.max_abs);
		stat = parity_compare(ac->data.f32, bc->data.f32, B * R * H * D, PARITY_ACCUM, tolerance);
		REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s: %ld of the attention over, max error %g", parity_datatype_name(datatype), stat.over, stat.max_abs);
		memset(a->data.u8, 0, sizeof(float) * B * R * H * D);
		REQUIRE_EQ(attention_exec(cmd, datatype, device_id, TENSOR_LIST(q, k, v, 0, w, bias), TENSOR_LIST(a, 0, 0)), CCV_NNC_EXEC_SUCCESS, "should run without the attention");
		stat = parity_compare(a->data.f32, b->data.f32, B * R * H * D, PARITY_ACCUM, tolerance);
		REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s: %ld over without the attention, max error %g", parity_datatype_name(datatype), stat.over, stat.max_abs);
		memset(a->data.u8, 0, sizeof(float) * B * R * H * D);
		REQUIRE_EQ(attention_exec(cmd, datatype, device_id, TENSOR_LIST(q, k, v, 0, w, bias), TENSOR_LIST(a)), CCV_NNC_EXEC_SUCCESS, "should run with one output");
		stat = parity_compare(a->data.f32, b->data.f32, B * R * H * D, PARITY_ACCUM, tolerance);
		REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s: %ld over with one output, max error %g", parity_datatype_name(datatype), stat.over, stat.max_abs);
	}
	ccv_nnc_tensor_free(q);
	ccv_nnc_tensor_free(k);
	ccv_nnc_tensor_free(v);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(bias);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(bc);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(ac);
}

static ccv_nnc_tensor_view_t* attention_view(ccv_nnc_tensor_t* const tensor, const int axis, const int begin, const int length)
{
	ccv_nnc_tensor_param_t params = tensor->info;
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
	int stride[CCV_NNC_MAX_DIM_ALLOC];
	parity_get_stride(params.dim, stride);
	params.dim[axis] = length;
	ofs[axis] = begin;
	return ccv_nnc_tensor_view_new(tensor, params, ofs, stride);
}

TEST_CASE("attention with parts of larger tensors")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	// Unlike the views of the parity rows, the memory is aligned, and then oneDNN gets the strides.
	enum { B = 2, R = 160, C = 224, H = 6, D = 64 };
	int is_causal, key_heads, has_mask, algorithm, i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 15);
	DEVICE_AND_DATATYPE(device_id, datatype)
	{
		for (algorithm = -1; algorithm <= 1; algorithm += 2)
			for (is_causal = 0; is_causal < 2; is_causal++)
				for (key_heads = 2; key_heads <= H; key_heads += 4)
					for (has_mask = 0; has_mask < 2; has_mask++)
					{
						// Q with others after each query, K and V side by side, O after others, the mask with more keys than there are.
						ccv_nnc_tensor_t* tensors[] = {
							attention_random(NHWC(B, R, H + 2, D), 1, &dsfmt),
							attention_random(NHWC(B, C, key_heads * 2, D), 1, &dsfmt),
							attention_random(NHWC(B, 1, R, C + 32), 1, &dsfmt),
							attention_random(NHWC(B, R + 32, H, D), 1, &dsfmt),
						};
						ccv_nnc_tensor_t* gpu_tensors[4];
						ccv_nnc_tensor_t* typed[4];
						for (i = 0; i < 4; i++)
						{
							ccv_nnc_tensor_param_t params = tensors[i]->info;
							const size_t count = ccv_nnc_tensor_count(params);
							params.datatype = datatype;
							typed[i] = ccv_nnc_tensor_new(0, params, 0);
							parity_from_float(tensors[i]->data.f32, typed[i]->data.u8, count, datatype);
							parity_to_float(typed[i]->data.u8, tensors[i]->data.f32, count, datatype);
							gpu_tensors[i] = ccv_nnc_tensor_new(0, parity_device_params(params, device_id), 0);
							ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(typed[i]), TENSOR_LIST(gpu_tensors[i]), 0);
						}
						ccv_nnc_tensor_view_t* views[2][5];
						for (i = 0; i < 2; i++)
						{
							ccv_nnc_tensor_t* const* const x = i == 0 ? tensors : gpu_tensors;
							views[i][0] = attention_view(x[0], 2, 0, H);
							views[i][1] = attention_view(x[1], 2, 0, key_heads);
							views[i][2] = attention_view(x[1], 2, key_heads, key_heads);
							views[i][3] = attention_view(x[2], 3, 32, C);
							views[i][4] = attention_view(x[3], 1, 32, R);
						}
						ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125, is_causal);
						const int input_size = has_mask ? 4 : 3;
						cmd.backend = CCV_NNC_BACKEND_CPU_REF;
						REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, (ccv_nnc_tensor_t**)views[0], input_size, (ccv_nnc_tensor_t**)views[0] + 4, 1, 0), CCV_NNC_EXEC_SUCCESS, "reference");
						cmd.backend = PARITY_BACKEND;
						cmd.algorithm = algorithm;
						REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, (ccv_nnc_tensor_t**)views[1], input_size, (ccv_nnc_tensor_t**)views[1] + 4, 1, 0), CCV_NNC_EXEC_SUCCESS, "should support views");
						ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_tensors[3]), TENSOR_LIST(typed[3]), 0);
						const size_t count = ccv_nnc_tensor_count(tensors[3]->info);
						float* const a = (float*)ccmalloc(sizeof(float) * count);
						parity_to_float(typed[3]->data.u8, a, count, datatype);
						// This includes what is around the view, that should be the same as before.
						const parity_stat_t stat = parity_compare(a, tensors[3]->data.f32, count, PARITY_ACCUM, parity_tolerance(PARITY_ACCUM, datatype) * parity_epsilon(datatype));
						REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s, algorithm %d, causal %d, %d heads for the keys, mask %d: %ld over, max error %g", parity_datatype_name(datatype), algorithm, is_causal, key_heads, has_mask, stat.over, stat.max_abs);
						ccfree(a);
						for (i = 0; i < 5; i++)
						{
							ccv_nnc_tensor_view_free(views[0][i]);
							ccv_nnc_tensor_view_free(views[1][i]);
						}
						for (i = 0; i < 4; i++)
						{
							ccv_nnc_tensor_free(tensors[i]);
							ccv_nnc_tensor_free(typed[i]);
							ccv_nnc_tensor_free(gpu_tensors[i]);
						}
					}
	}
}

// Puts dense values at stride[] (in elements), into memory with enough around them for whatever goes wrong.
static ccv_nnc_tensor_view_t* attention_strided(const ccv_nnc_tensor_t* const x, const int stride[4], const size_t size, const int datatype, const int device_id, ccv_nnc_tensor_t** const gpu)
{
	enum { MARGIN = 4096 };
	ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, (int)size + 2 * MARGIN);
	ccv_nnc_tensor_t* const all = ccv_nnc_tensor_new(0, params, 0);
	size_t i;
	for (i = 0; i < size + 2 * MARGIN; i++)
		all->data.f32[i] = 5;
	const int* const dim = x->info.dim;
	int j[4];
	const float* value = x->data.f32;
	for (j[0] = 0; j[0] < dim[0]; j[0]++)
		for (j[1] = 0; j[1] < dim[1]; j[1]++)
			for (j[2] = 0; j[2] < dim[2]; j[2]++)
				for (j[3] = 0; j[3] < dim[3]; j[3]++)
					all->data.f32[MARGIN + j[0] * stride[0] + j[1] * stride[1] + j[2] * stride[2] + j[3] * stride[3]] = *(value++);
	params.datatype = datatype;
	ccv_nnc_tensor_t* const typed = ccv_nnc_tensor_new(0, params, 0);
	parity_from_float(all->data.f32, typed->data.u8, size + 2 * MARGIN, datatype);
	*gpu = ccv_nnc_tensor_new(0, parity_device_params(params, device_id), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(typed), TENSOR_LIST(*gpu), 0);
	ccv_nnc_tensor_free(all);
	ccv_nnc_tensor_free(typed);
	ccv_nnc_tensor_param_t view_params = parity_device_params(x->info, device_id);
	view_params.datatype = datatype;
	return ccv_nnc_tensor_view_new(*gpu, view_params, DIM_ALLOC(0, 0, 0, MARGIN), stride);
}

TEST_CASE("attention where heads and batches are an odd number of elements apart")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	static const struct {
		int B, R, C, H, D, Dv;
		int head, batch; // More elements after each of these.
		int apart; // 1 if the heads are further apart than the rows, that is for a head dimension of 1.
	} cases[] = {
		{ 2, 1, 13, 2, 16, 16, 1, 0, 0 },
		{ 2, 5, 13, 8, 16, 16, 3, 0, 0 },
		{ 3, 1, 13, 1, 16, 16, 0, 1, 0 },
		{ 3, 40, 13, 2, 16, 16, 0, 3, 0 },
		{ 3, 5, 13, 2, 64, 64, 0, 1, 0 },
		{ 3, 1, 81, 1, 65, 65, 0, 0, 0 },
		{ 3, 1, 81, 1, 257, 257, 0, 0, 0 },
		{ 2, 40, 81, 8, 1, 1, 0, 0, 0 },
		{ 2, 1, 70, 1, 1, 40, 0, 0, 0 },
		{ 1, 64, 70, 3, 40, 1, 0, 0, 1 },
	};
	int i, j, which, algorithm;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 16);
	DEVICE_AND_DATATYPE(device_id, datatype)
	{
		for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
		{
			const int B = cases[i].B, R = cases[i].R, C = cases[i].C, H = cases[i].H, D = cases[i].D, Dv = cases[i].Dv;
			ccv_nnc_tensor_t* const x[4] = {
				attention_random(NHWC(B, R, H, D), 1, &dsfmt),
				attention_random(NHWC(B, C, H, D), 1, &dsfmt),
				attention_random(NHWC(B, C, H, Dv), 1, &dsfmt),
				attention_random(NHWC(B, R, H, Dv), 1, &dsfmt),
			};
			const size_t count = ccv_nnc_tensor_count(x[3]->info);
			ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(1 / sqrtf(D), 0);
			cmd.backend = CCV_NNC_BACKEND_CPU_REF;
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, x, 3, x + 3, 1, 0), CCV_NNC_EXEC_SUCCESS, "reference");
			for (which = 0; which < 5; which++) // Only one of them, or all.
				for (algorithm = -1; algorithm <= 1; algorithm += 2)
				{
					ccv_nnc_tensor_t* memory[4];
					ccv_nnc_tensor_view_t* view[4];
					int stride[4][4];
					size_t size[4];
					for (j = 0; j < 4; j++)
					{
						const int* const dim = x[j]->info.dim;
						const int is_odd = which == j || which == 4;
						stride[j][3] = 1;
						stride[j][2] = dim[3] + (is_odd ? cases[i].head : 0);
						stride[j][1] = stride[j][2] * dim[2];
						if (cases[i].apart && is_odd && dim[3] == 1)
							stride[j][1] = 1, stride[j][2] = dim[1] + 6;
						stride[j][0] = (stride[j][1] == 1 && dim[2] > 1 ? stride[j][2] * dim[2] : stride[j][1] * dim[1]) + (is_odd ? cases[i].batch : 0);
						size[j] = (size_t)stride[j][0] * dim[0];
						view[j] = attention_strided(x[j], stride[j], size[j], datatype, device_id, memory + j);
					}
					cmd.backend = PARITY_BACKEND;
					cmd.algorithm = algorithm;
					REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, (ccv_nnc_tensor_t**)view, 3, (ccv_nnc_tensor_t**)view + 3, 1, 0), CCV_NNC_EXEC_SUCCESS, "should support views");
					// What it should be, and what is around it.
					ccv_nnc_tensor_param_t params = memory[3]->info;
					params.type = CCV_TENSOR_CPU_MEMORY;
					ccv_nnc_tensor_t* const typed = ccv_nnc_tensor_new(0, params, 0);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(memory[3]), TENSOR_LIST(typed), 0);
					ccv_nnc_tensor_t* expected_memory;
					ccv_nnc_tensor_view_t* const expected_view = attention_strided(x[3], stride[3], size[3], datatype, device_id, &expected_memory);
					ccv_nnc_tensor_t* const expected_typed = ccv_nnc_tensor_new(0, params, 0);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(expected_memory), TENSOR_LIST(expected_typed), 0);
					const size_t all = ccv_nnc_tensor_count(params);
					float* const a = (float*)ccmalloc(sizeof(float) * all * 2);
					float* const b = a + all;
					parity_to_float(typed->data.u8, a, all, datatype);
					parity_to_float(expected_typed->data.u8, b, all, datatype);
					// The reference has these in FP32, and the inputs are not rounded there.
					size_t k;
					double max_diff = 0;
					for (k = 0; k < all; k++)
						if (!(fabs(a[k] - b[k]) <= max_diff))
							max_diff = isnan(a[k]) ? HUGE_VAL : fabs(a[k] - b[k]);
					REQUIRE(max_diff <= (datatype == CCV_32F ? 1e-5 : (datatype == CCV_16F ? 5e-3 : 4e-2)), "%s on GPU %d, case %d with %ld values, tensor %d, algorithm %d: the largest difference is %g", parity_datatype_name(datatype), device_id, i, (long)count, which, algorithm, max_diff);
					ccfree(a);
					ccv_nnc_tensor_free(typed);
					ccv_nnc_tensor_free(expected_typed);
					ccv_nnc_tensor_view_free(expected_view);
					ccv_nnc_tensor_free(expected_memory);
					for (j = 0; j < 4; j++)
					{
						ccv_nnc_tensor_view_free(view[j]);
						ccv_nnc_tensor_free(memory[j]);
					}
				}
			for (j = 0; j < 4; j++)
				ccv_nnc_tensor_free(x[j]);
		}
	}
}

TEST_CASE("attention whose output is the memory of the mask")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	// Enough rows for more than one part with the matrix multiplications, the later ones still read the mask.
	enum { R = 1536, H = 2, D = 768 };
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 17);
	ccv_nnc_tensor_t* const x = attention_random(NHWC(1, R, H, D), 1, &dsfmt);
	ccv_nnc_tensor_t* const mask = attention_random(NHWC(1, 1, R, R), 1, &dsfmt);
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int device_id, algorithm;
	for (device_id = 0; device_id < device_count; device_id++)
		for (algorithm = -1; algorithm <= 1; algorithm += 2)
		{
			ccv_nnc_tensor_t* const gx = ccv_nnc_tensor_new(0, parity_device_params(x->info, device_id), 0);
			ccv_nnc_tensor_t* const gmask = ccv_nnc_tensor_new(0, parity_device_params(mask->info, device_id), 0);
			ccv_nnc_tensor_t* const go = ccv_nnc_tensor_new(0, gx->info, 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(x, mask), TENSOR_LIST(gx, gmask), 0);
			ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(1 / sqrtf(D), 0);
			cmd.backend = PARITY_BACKEND;
			cmd.algorithm = algorithm;
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gx, gx, gx, gmask), TENSOR_LIST(go), 0), CCV_NNC_EXEC_SUCCESS, "should run");
			ccv_nnc_tensor_t o = ccv_nnc_tensor(gmask->data.u8, go->info, 0); // This has as many elements.
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gx, gx, gx, gmask), TENSOR_LIST(&o), 0), CCV_NNC_EXEC_SUCCESS, "should run");
			ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, x->info, 0);
			ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, x->info, 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(go, &o), TENSOR_LIST(expected, actual), 0);
			REQUIRE_TENSOR_EQ(expected, actual, "should be the same as with other memory");
			ccv_nnc_tensor_free(gx);
			ccv_nnc_tensor_free(gmask);
			ccv_nnc_tensor_free(go);
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(actual);
		}
	ccv_nnc_tensor_free(x);
	ccv_nnc_tensor_free(mask);
}

TEST_CASE("attention with variable lengths in parts of larger tensors")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	enum { H = 3, D = 64, COUNT = 8 };
	// Same lengths after each other are computed as one batch, in particular these of 1.
	static const int q_offsets[COUNT] = { 0, 1, 2, 3, 20, 37, 54, 60 };
	static const int kv_offsets[COUNT] = { 0, 1, 2, 3, 12, 21, 30, 31 };
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 16);
	ccv_nnc_tensor_t* const offsets[] = { ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, COUNT), 0), ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, COUNT), 0) };
	memcpy(offsets[0]->data.i32, q_offsets, sizeof(q_offsets));
	memcpy(offsets[1]->data.i32, kv_offsets, sizeof(kv_offsets));
	const ccv_nnc_cmd_t cmd = VARLEN(0.125, 0, 17, 9);
	DEVICE_AND_DATATYPE(device_id, datatype)
	{
		ccv_nnc_tensor_t* gpu_offsets[2];
		ccv_nnc_tensor_t* tensors[4]; // Q, K, V, O.
		ccv_nnc_tensor_t* typed[4];
		ccv_nnc_tensor_t* gpu_tensors[4];
		ccv_nnc_tensor_view_t* views[2][4];
		for (i = 0; i < 2; i++)
		{
			gpu_offsets[i] = ccv_nnc_tensor_new(0, parity_device_params(offsets[i]->info, device_id), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(offsets[i]), TENSOR_LIST(gpu_offsets[i]), 0);
		}
		for (i = 0; i < 4; i++)
		{
			const int length = i == 0 || i == 3 ? q_offsets[COUNT - 1] : kv_offsets[COUNT - 1];
			tensors[i] = attention_random(NHWC(1, length, H * 2, D), 1, &dsfmt);
			ccv_nnc_tensor_param_t params = tensors[i]->info;
			const size_t count = ccv_nnc_tensor_count(params);
			params.datatype = datatype;
			typed[i] = ccv_nnc_tensor_new(0, params, 0);
			parity_from_float(tensors[i]->data.f32, typed[i]->data.u8, count, datatype);
			parity_to_float(typed[i]->data.u8, tensors[i]->data.f32, count, datatype);
			gpu_tensors[i] = ccv_nnc_tensor_new(0, parity_device_params(params, device_id), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(typed[i]), TENSOR_LIST(gpu_tensors[i]), 0);
			views[0][i] = attention_view(tensors[i], 2, H, H);
			views[1][i] = attention_view(gpu_tensors[i], 2, H, H);
		}
		ccv_nnc_cmd_t reference = cmd;
		reference.backend = CCV_NNC_BACKEND_CPU_REF;
		REQUIRE_EQ(ccv_nnc_cmd_exec(reference, ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)views[0][0], (ccv_nnc_tensor_t*)views[0][1], (ccv_nnc_tensor_t*)views[0][2], 0, 0, 0, offsets[0], offsets[1]), TENSOR_LIST((ccv_nnc_tensor_t*)views[0][3]), 0), CCV_NNC_EXEC_SUCCESS, "reference");
		ccv_nnc_cmd_t gpu_cmd = cmd;
		gpu_cmd.backend = PARITY_BACKEND;
		REQUIRE_EQ(ccv_nnc_cmd_exec(gpu_cmd, ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)views[1][0], (ccv_nnc_tensor_t*)views[1][1], (ccv_nnc_tensor_t*)views[1][2], 0, 0, 0, gpu_offsets[0], gpu_offsets[1]), TENSOR_LIST((ccv_nnc_tensor_t*)views[1][3]), 0), CCV_NNC_EXEC_SUCCESS, "should support views");
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_tensors[3]), TENSOR_LIST(typed[3]), 0);
		const size_t count = ccv_nnc_tensor_count(tensors[3]->info);
		float* const a = (float*)ccmalloc(sizeof(float) * count);
		parity_to_float(typed[3]->data.u8, a, count, datatype);
		const parity_stat_t stat = parity_compare(a, tensors[3]->data.f32, count, PARITY_ACCUM, parity_tolerance(PARITY_ACCUM, datatype) * parity_epsilon(datatype));
		REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s: %ld over, max error %g", parity_datatype_name(datatype), stat.over, stat.max_abs);
		ccfree(a);
		for (i = 0; i < 4; i++)
		{
			ccv_nnc_tensor_view_free(views[0][i]);
			ccv_nnc_tensor_view_free(views[1][i]);
			ccv_nnc_tensor_free(tensors[i]);
			ccv_nnc_tensor_free(typed[i]);
			ccv_nnc_tensor_free(gpu_tensors[i]);
		}
		for (i = 0; i < 2; i++)
			ccv_nnc_tensor_free(gpu_offsets[i]);
	}
	for (i = 0; i < 2; i++)
		ccv_nnc_tensor_free(offsets[i]);
}

TEST_CASE("attention of a model")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	enum { R = 40, C = 60, H = 4, D = 32, COUNT = 4 };
	static const int q_offsets[COUNT] = { 0, 10, 20, 40 };
	static const int kv_offsets[COUNT] = { 0, 25, 50, 60 };
	int kind, i, j; // Nothing else, with a mask, with variable lengths, with the output projection.
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 17);
	for (kind = 0; kind < 4; kind++)
	{
		const int is_varlen = kind == 2, is_fused = kind == 3;
		const int input_size = kind == 1 ? 4 : (is_varlen ? 5 : 3);
		ccv_nnc_tensor_t* inputs[2][5];
		ccv_nnc_tensor_param_t params[2][5];
		ccv_nnc_tensor_t* outputs[2];
		inputs[0][0] = attention_random(NHWC(1, R, H, D), 1, &dsfmt);
		inputs[0][1] = attention_random(NHWC(1, C, H, D), 1, &dsfmt);
		inputs[0][2] = attention_random(NHWC(1, C, H, D), 1, &dsfmt);
		if (kind == 1)
			inputs[0][3] = attention_random(NHWC(1, 1, R, C), 1, &dsfmt);
		else if (is_varlen)
			for (i = 0; i < 2; i++)
			{
				inputs[0][3 + i] = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, COUNT), 0);
				memcpy(inputs[0][3 + i]->data.i32, i == 0 ? q_offsets : kv_offsets, sizeof(q_offsets));
			}
		ccv_nnc_tensor_t* const w = attention_random(NHWC(H * D, H * D), 0.1, &dsfmt);
		ccv_nnc_tensor_t* const bias = attention_random(NHWC(H * D), 1, &dsfmt);
		const ccv_nnc_tensor_param_t output_params = is_fused ? NHWC(1, R, H * D) : NHWC(1, R, H, D);
		for (i = 0; i < input_size; i++)
		{
			params[0][i] = inputs[0][i]->info;
			params[1][i] = parity_device_params(params[0][i], 0);
			inputs[1][i] = ccv_nnc_tensor_new(0, params[1][i], 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(inputs[0][i]), TENSOR_LIST(inputs[1][i]), 0);
		}
		for (i = 0; i < 2; i++)
		{
			ccv_cnnp_model_t* const model = ccv_cnnp_scaled_dot_product_attention(0.176776695, 0, kind == 1, is_varlen, is_varlen ? 20 : 0, is_varlen ? 25 : 0, 0, 0, 0, 0, 0, is_fused, 0, 1, "attention");
			outputs[i] = ccv_nnc_tensor_new(0, i == 0 ? output_params : parity_device_params(output_params, 0), 0);
			ccv_cnnp_model_compile(model, params[i], input_size, CMD_NOOP(), CMD_NOOP());
			if (is_fused)
			{
				ccv_cnnp_model_set_parameter(model, ccv_cnnp_model_parameters(model, CCV_CNNP_PARAMETER_SELECT_WEIGHT, 0), w);
				ccv_cnnp_model_set_parameter(model, ccv_cnnp_model_parameters(model, CCV_CNNP_PARAMETER_SELECT_BIAS, 0), bias);
			}
			for (j = 0; j < 2; j++) // The second time, the model has its memory already.
				ccv_cnnp_model_evaluate(model, (ccv_cnnp_evaluate_param_t){}, inputs[i], input_size, outputs + i, 1, 0, 0);
			ccv_cnnp_model_free(model);
		}
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, output_params, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(outputs[1]), TENSOR_LIST(a), 0);
		const parity_stat_t stat = parity_compare(a->data.f32, outputs[0]->data.f32, R * H * D, PARITY_ACCUM, parity_tolerance(PARITY_ACCUM, CCV_32F) * parity_epsilon(CCV_32F));
		REQUIRE(stat.over == 0 && stat.nonfinite == 0, "kind %d: %ld over, %ld not finite, max error %g", kind, stat.over, stat.nonfinite, stat.max_abs);
		for (i = 0; i < 2; i++)
		{
			for (j = 0; j < input_size; j++)
				ccv_nnc_tensor_free(inputs[i][j]);
			ccv_nnc_tensor_free(outputs[i]);
		}
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(bias);
	}
}

TEST_CASE("attention refuses what it cannot compute")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 13);
	ccv_nnc_tensor_t* const q = attention_random(NHWC(1, 40, 4, 32), 1, &dsfmt);
	ccv_nnc_tensor_t* const k = attention_random(NHWC(1, 50, 4, 32), 1, &dsfmt);
	ccv_nnc_tensor_t* const v = attention_random(NHWC(1, 50, 4, 32), 1, &dsfmt);
	ccv_nnc_tensor_t* const k3 = attention_random(NHWC(1, 50, 3, 32), 1, &dsfmt);
	ccv_nnc_tensor_t* const w = attention_random(NHWC(128, 128), 1, &dsfmt);
	ccv_nnc_tensor_t* const mask = attention_random(NHWC(1, 1, 40, 49), 1, &dsfmt);
	ccv_nnc_tensor_t* const sinks = attention_random(NHWC(4), 1, &dsfmt);
	ccv_nnc_tensor_t* const o = ccv_nnc_tensor_new(0, NHWC(1, 40, 4, 32), 0);
	ccv_nnc_tensor_t* const p = ccv_nnc_tensor_new(0, NHWC(1, 40, 128), 0);
	ccv_nnc_tensor_t* const offsets = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
	ccv_nnc_tensor_t* const kv_offsets = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
	offsets->data.i32[0] = 0, offsets->data.i32[1] = 20, offsets->data.i32[2] = 40;
	kv_offsets->data.i32[0] = 0, kv_offsets->data.i32[1] = 20, kv_offsets->data.i32[2] = 60;
	ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(1, 0);
	REQUIRE_EQ(attention_exec(cmd, CCV_16F, 0, TENSOR_LIST(q, k, v), TENSOR_LIST(o)), CCV_NNC_EXEC_SUCCESS, "this one is fine");
	REQUIRE_EQ(attention_exec(cmd, CCV_16F, 0, TENSOR_LIST(q, k3, k3), TENSOR_LIST(o)), CCV_NNC_EXEC_INVALID, "the heads of the keys don't divide these of the queries");
	REQUIRE_EQ(attention_exec(cmd, CCV_16F, 0, TENSOR_LIST(q, k, v, mask), TENSOR_LIST(o)), CCV_NNC_EXEC_INVALID, "the mask is for fewer keys");
	REQUIRE_EQ(attention_exec(VARLEN(1, 0, 20, 40), CCV_16F, 0, TENSOR_LIST(q, k, v, 0, 0, 0, offsets, kv_offsets), TENSOR_LIST(o)), CCV_NNC_EXEC_INVALID, "the offsets are out of bounds");
	REQUIRE_EQ(attention_exec(VARLEN(1, 0, 20, 40), CCV_16F, 0, TENSOR_LIST(q, k, v, 0, w, 0, offsets, kv_offsets), TENSOR_LIST(p, 0, o)), CCV_NNC_EXEC_INVALID, "no output projection with variable lengths");
	REQUIRE_EQ(attention_exec(VARLEN(1, 0, 20, 40), CCV_16F, 0, TENSOR_LIST(q, k, v), TENSOR_LIST(o)), CCV_NNC_EXEC_INVALID, "no offsets");
	cmd.info.scaled_dot_product_attention.attention_sinks = 1;
	REQUIRE_EQ(attention_exec(cmd, CCV_16F, 0, TENSOR_LIST(q, k, v, 0, 0, 0, 0, 0, sinks), TENSOR_LIST(o)), CCV_NNC_EXEC_INVALID, "no attention sinks");
	cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(1, 1);
	cmd.info.scaled_dot_product_attention.sliding_window = 8;
	REQUIRE_EQ(attention_exec(cmd, CCV_16F, 0, TENSOR_LIST(q, k, v), TENSOR_LIST(o)), CCV_NNC_EXEC_INVALID, "no sliding window");
	ccv_nnc_tensor_free(q);
	ccv_nnc_tensor_free(k);
	ccv_nnc_tensor_free(v);
	ccv_nnc_tensor_free(k3);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(mask);
	ccv_nnc_tensor_free(sinks);
	ccv_nnc_tensor_free(o);
	ccv_nnc_tensor_free(p);
	ccv_nnc_tensor_free(offsets);
	ccv_nnc_tensor_free(kv_offsets);
}

TEST_CASE("attention over long sequences")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, PARITY_BACKEND));
	// These are split up in batches or queries, because one kernel for all of it would run for too long. The CPU backend would need
	// minutes, therefore, this only compares a few queries.
	static const struct {
		int datatype, batch, length, heads, key_heads, head_dim, is_causal;
	} cases[] = {
		{ CCV_32F, 1, 8192, 24, 24, 128, 0 },
		{ CCV_32F, 1, 8192, 32, 8, 128, 1 },
		{ CCV_32F, 5, 4096, 24, 24, 128, 0 },
		{ CCV_16F, 1, 8192, 24, 24, 128, 0 },
		{ CCV_16F, 1, 16384, 24, 24, 128, 0 },
		{ CCV_16F, 1, 16384, 32, 8, 128, 1 },
		{ CCV_16BF, 1, 16384, 30, 30, 128, 0 },
		{ CCV_16F, 1, 16384, 40, 40, 64, 0 },
	};
	static const int queries[] = { 0, 1, 127, 128, 1023, 2048, 4095 };
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int i, device_id;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 14);
	for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
	{
		const int B = cases[i].batch, T = cases[i].length, H = cases[i].heads, Hk = cases[i].key_heads, D = cases[i].head_dim;
		const double scale = 1 / sqrt(D);
		const ccv_nnc_tensor_param_t params[4] = { NHWC(B, T, H, D), NHWC(B, T, Hk, D), NHWC(B, T, Hk, D), NHWC(B, T, H, D) };
		ccv_nnc_tensor_t* tensors[4]; // Q, K, V, O.
		ccv_nnc_tensor_t* typed[4];
		int j;
		for (j = 0; j < 4; j++)
		{
			tensors[j] = ccv_nnc_tensor_new(0, params[j], 0);
			ccv_nnc_tensor_param_t typed_params = params[j];
			typed_params.datatype = cases[i].datatype;
			typed[j] = ccv_nnc_tensor_new(0, typed_params, 0);
			const size_t count = ccv_nnc_tensor_count(params[j]);
			if (j == 3)
				continue;
			size_t l;
			// The larger values are for an attention that is concentrated on a few keys.
			for (l = 0; l < count; l++)
				tensors[j]->data.f32[l] = (dsfmt_genrand_close_open(&dsfmt) - 0.5) * (i % 2 ? 8 : 4);
			parity_from_float(tensors[j]->data.f32, typed[j]->data.u8, count, cases[i].datatype);
			parity_to_float(typed[j]->data.u8, tensors[j]->data.f32, count, cases[i].datatype);
		}
		enum { ROWS = 2 * sizeof(queries) / sizeof(queries[0]) };
		// The first and the last queries, of the first and the last batch.
		float* const expected = (float*)ccmalloc(sizeof(float) * ROWS * H * D);
		float* const actual = (float*)ccmalloc(sizeof(float) * ROWS * H * D);
		size_t offsets[ROWS];
		int row;
		for (row = 0; row < ROWS; row++)
		{
			const int batch = row % 2 ? B - 1 : 0;
			const int query = row % 2 ? T - 1 - queries[row / 2] : queries[row / 2];
			offsets[row] = ((size_t)batch * T + query) * H * D;
			parallel_for(h, H) {
				const float* const q = tensors[0]->data.f32 + offsets[row] + h * D;
				const float* const k = tensors[1]->data.f32 + ((size_t)batch * T * Hk + h / (H / Hk)) * D;
				const float* const v = tensors[2]->data.f32 + ((size_t)batch * T * Hk + h / (H / Hk)) * D;
				const int keys = cases[i].is_causal ? query + 1 : T;
				double* const p = (double*)ccmalloc(sizeof(double) * (T + D));
				double* const o = p + T;
				double max = -INFINITY, sum = 0;
				int x, y;
				for (x = 0; x < keys; x++)
				{
					double s = 0;
					for (y = 0; y < D; y++)
						s += (double)q[y] * k[(size_t)x * Hk * D + y];
					p[x] = s * scale;
					max = ccv_max(max, p[x]);
				}
				memset(o, 0, sizeof(double) * D);
				for (x = 0; x < keys; x++)
				{
					p[x] = exp(p[x] - max);
					sum += p[x];
					for (y = 0; y < D; y++)
						o[y] += p[x] * v[(size_t)x * Hk * D + y];
				}
				for (y = 0; y < D; y++)
					expected[(row * H + h) * D + y] = o[y] / sum;
				ccfree(p);
			} parallel_endfor
		}
		for (device_id = 0; device_id < device_count; device_id++)
		{
			ccv_nnc_tensor_t* gpu_tensors[4];
			for (j = 0; j < 4; j++)
			{
				gpu_tensors[j] = ccv_nnc_tensor_new(0, parity_device_params(typed[j]->info, device_id), 0);
				if (j < 3)
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(typed[j]), TENSOR_LIST(gpu_tensors[j]), 0);
			}
			ccv_nnc_cmd_t cmd = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(scale, cases[i].is_causal);
			cmd.backend = PARITY_BACKEND;
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, gpu_tensors, 3, gpu_tensors + 3, 1, 0), CCV_NNC_EXEC_SUCCESS, "should run");
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_tensors[3]), TENSOR_LIST(typed[3]), 0);
			parity_to_float(typed[3]->data.u8, tensors[3]->data.f32, ccv_nnc_tensor_count(params[3]), cases[i].datatype);
			for (row = 0; row < ROWS; row++)
				memcpy(actual + (size_t)row * H * D, tensors[3]->data.f32 + offsets[row], sizeof(float) * H * D);
			const double epsilon = parity_epsilon(cases[i].datatype);
			// The rounding error of a large score is large too, and exp makes that a relative one. It only shows in FP32.
			const double k = cases[i].datatype == CCV_32F ? 4 : 1;
			const parity_stat_t stat = parity_compare(actual, expected, (size_t)ROWS * H * D, PARITY_ACCUM, k * parity_tolerance(PARITY_ACCUM, cases[i].datatype) * epsilon);
			if (getenv("PARITY_VERBOSE"))
				printf("\n\t%s %dx%dx%dx%d%s on GPU %d: %ld over, %ld not finite, max error %.3g epsilon, L2 %.3g epsilon", parity_datatype_name(cases[i].datatype), B, T, H, D, cases[i].is_causal ? " causal" : "", device_id, stat.over, stat.nonfinite, stat.max_rel / epsilon, stat.rel_l2 / epsilon);
			REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s %dx%dx%dx%d on GPU %d: %ld over, %ld not finite, max error %g epsilon", parity_datatype_name(cases[i].datatype), B, T, H, D, device_id, stat.over, stat.nonfinite, stat.max_rel / epsilon);
			for (j = 0; j < 4; j++)
				ccv_nnc_tensor_free(gpu_tensors[j]);
		}
		ccfree(expected);
		ccfree(actual);
		for (j = 0; j < 4; j++)
		{
			ccv_nnc_tensor_free(tensors[j]);
			ccv_nnc_tensor_free(typed[j]);
		}
	}
}

#include "case_main.h"
