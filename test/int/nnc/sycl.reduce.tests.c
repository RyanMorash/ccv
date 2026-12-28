#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// REDUCE_SUM, REDUCE_MEAN, REDUCE_MAX, REDUCE_MIN, REDUCE_NORM2, REDUCE_ISNAN, ARGMAX and ARGMIN.

TEST_SETUP()
{
	ccv_nnc_init();
}

PARITY_CASE("parity reduce sum and mean",
	{ .name = "reduce sum last", .cmd = CMD_REDUCE_SUM_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "reduce sum middle", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 33, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "reduce mean last", .cmd = CMD_REDUCE_MEAN_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "reduce mean middle", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 33, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "reduce mean of two axes", .cmd = CMD_REDUCE_MEAN_FORWARD(1, 2), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 1, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity reduce max and min",
	{ .name = "reduce max last", .cmd = CMD_REDUCE_MAX_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max middle", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 33, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min last", .cmd = CMD_REDUCE_MIN_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min middle", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 33, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

PARITY_CASE("parity reduce norm2",
	{ .name = "reduce norm2 last", .cmd = CMD_REDUCE_NORM2_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "reduce norm2 middle", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 1, 33, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity reduce isnan",
	{ .name = "reduce isnan last", .cmd = CMD_REDUCE_ISNAN_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 31, 33, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce isnan middle", .cmd = CMD_REDUCE_ISNAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 1, 33, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

PARITY_CASE("parity argmax and argmin",
	{ .name = "argmax last", .cmd = CMD_ARGMAX_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 31, 33, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax middle", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 1, 33, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin last", .cmd = CMD_ARGMIN_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 31, 33, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin middle", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 1, 33, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

// Every reduction, one element at a time, with NaN as the GPU does it. The sums are in double: the CPU backend adds up one after the
// other in float, that is off by hundreds of epsilon after a few 100000 elements. The shapes align at the last dimension.
static void reduce_reference(const uint32_t cmd, const float* const a, const ccv_nnc_tensor_param_t a_params, float* const b, const ccv_nnc_tensor_param_t b_params)
{
	const int a_nd = ccv_nnc_tensor_nd(a_params.dim);
	const int b_nd = ccv_nnc_tensor_nd(b_params.dim);
	const size_t a_count = ccv_nnc_tensor_count(a_params);
	const size_t b_count = ccv_nnc_tensor_count(b_params);
	double* const sum = (double*)cccalloc(b_count, sizeof(double));
	float* const best = (float*)cccalloc(b_count, sizeof(float));
	int* const seen = (int*)cccalloc(b_count, sizeof(int));
	size_t i;
	int j;
	for (i = 0; i < a_count; i++)
	{
		size_t rest = i, o = 0, stride = 1;
		for (j = 1; j <= b_nd; j++)
		{
			const int a_dim = j <= a_nd ? a_params.dim[a_nd - j] : 1;
			const int b_dim = b_params.dim[b_nd - j];
			if (b_dim > 1)
				o += rest % a_dim * stride;
			rest /= a_dim;
			stride *= b_dim;
		}
		const float x = a[i];
		const int is_first = !seen[o];
		switch (cmd)
		{
			case CCV_NNC_REDUCE_SUM_FORWARD:
			case CCV_NNC_REDUCE_MEAN_FORWARD:
				sum[o] += x;
				break;
			case CCV_NNC_REDUCE_NORM2_FORWARD:
				sum[o] += (double)x * x;
				break;
			case CCV_NNC_REDUCE_ISNAN_FORWARD:
				sum[o] = sum[o] || isnan(x);
				break;
			case CCV_NNC_REDUCE_MAX_FORWARD:
				if (is_first || isnan(x) || x > sum[o])
					sum[o] = x;
				break;
			case CCV_NNC_REDUCE_MIN_FORWARD:
				if (is_first || isnan(x) || x < sum[o])
					sum[o] = x;
				break;
			case CCV_NNC_ARGMAX_FORWARD:
				if (is_first || x > best[o])
					best[o] = x, sum[o] = seen[o];
				break;
			case CCV_NNC_ARGMIN_FORWARD:
				if (is_first || x < best[o])
					best[o] = x, sum[o] = seen[o];
				break;
		}
		++seen[o];
	}
	for (i = 0; i < b_count; i++)
		b[i] = cmd == CCV_NNC_REDUCE_MEAN_FORWARD ? sum[i] / seen[i] : (cmd == CCV_NNC_REDUCE_NORM2_FORWARD ? sqrt(sum[i]) : sum[i]);
	ccfree(sum);
	ccfree(best);
	ccfree(seen);
}

static int reduce_in_double(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	reduce_reference(op->cmd.cmd, inputs[0]->data.f32, inputs[0]->info, outputs[0]->data.f32, outputs[0]->info);
	return CCV_NNC_EXEC_SUCCESS;
}

// With a few outputs only, the values are in [-1, 1.2). The sum of many values around 0 can be next to nothing by chance, and the
// error relative to it says nothing. The largest sum has to fit into 16F, 528513 * 0.1 does.
PARITY_CASE("parity reduce sum over more shapes",
	{ .name = "reduce sum of the first axis", .cmd = CMD_REDUCE_SUM_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65)) }, .output_size = 1, .outputs = { NHWC(1, 33, 65) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of 3 axes", .cmd = CMD_REDUCE_SUM_FORWARD(1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(3, 31, 33, 17), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of all axes", .cmd = CMD_REDUCE_SUM_FORWARD(0, 1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(1, 1, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of all axes to a scalar", .cmd = CMD_REDUCE_SUM_FORWARD(0, 1, 2), .input_size = 1, .inputs = { IN(NHWC(1, 4097, 129), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of axes that are apart", .cmd = CMD_REDUCE_SUM_FORWARD(0, 2), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65, 4)) }, .output_size = 1, .outputs = { NHWC(1, 33, 1, 4) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of axes that are apart, with the last one", .cmd = CMD_REDUCE_SUM_FORWARD(1, 3), .input_size = 1, .inputs = { IN(NHWC(3, 33, 65, 20)) }, .output_size = 1, .outputs = { NHWC(3, 1, 65, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of 2 axes in NCHW", .cmd = CMD_REDUCE_SUM_FORWARD(2, 3), .input_size = 1, .inputs = { IN(NCHW(2, 64, 31, 33)) }, .output_size = 1, .outputs = { NCHW(2, 64, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of a long axis", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(1, 16384, 32)) }, .output_size = 1, .outputs = { NHWC(1, 1, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of a long axis with 1 more", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 4097, 5)) }, .output_size = 1, .outputs = { NHWC(2, 1, 5) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of long rows", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 70001), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of rows with 16384", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16384), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of rows with 16385", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16385), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of rows with 15", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 15)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of rows with 16", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 16)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of rows with 17", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 17)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of 64 rows", .cmd = CMD_REDUCE_SUM_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(64, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of 65 rows", .cmd = CMD_REDUCE_SUM_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(65, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of groups of 4 channels", .cmd = CMD_REDUCE_SUM_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(3, 5, 96, 4)) }, .output_size = 1, .outputs = { NHWC(3, 5, 96, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of groups of 2 channels in front", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(12, 2, 65, 64)) }, .output_size = 1, .outputs = { NCHW(12, 1, 65, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce sum of one element", .cmd = CMD_REDUCE_SUM_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(31, 1, 33)) }, .output_size = 1, .outputs = { NHWC(31, 1, 33) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double })

PARITY_CASE("parity reduce mean over more shapes",
	{ .name = "reduce mean of the first axis", .cmd = CMD_REDUCE_MEAN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65)) }, .output_size = 1, .outputs = { NHWC(1, 33, 65) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of 3 axes", .cmd = CMD_REDUCE_MEAN_FORWARD(1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(3, 31, 33, 17), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of all axes", .cmd = CMD_REDUCE_MEAN_FORWARD(0, 1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(1, 1, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of all axes to a scalar", .cmd = CMD_REDUCE_MEAN_FORWARD(0, 1, 2), .input_size = 1, .inputs = { IN(NHWC(1, 4097, 129), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of axes that are apart", .cmd = CMD_REDUCE_MEAN_FORWARD(0, 2), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65, 4)) }, .output_size = 1, .outputs = { NHWC(1, 33, 1, 4) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of axes that are apart, with the last one", .cmd = CMD_REDUCE_MEAN_FORWARD(1, 3), .input_size = 1, .inputs = { IN(NHWC(3, 33, 65, 20)) }, .output_size = 1, .outputs = { NHWC(3, 1, 65, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of 2 axes in NCHW", .cmd = CMD_REDUCE_MEAN_FORWARD(2, 3), .input_size = 1, .inputs = { IN(NCHW(2, 64, 31, 33)) }, .output_size = 1, .outputs = { NCHW(2, 64, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of a long axis", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(1, 16384, 32)) }, .output_size = 1, .outputs = { NHWC(1, 1, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of a long axis with 1 more", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 4097, 5)) }, .output_size = 1, .outputs = { NHWC(2, 1, 5) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of long rows", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 70001), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of rows with 16384", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16384), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of rows with 16385", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16385), -1, 1.2) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of rows with 15", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 15)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of rows with 16", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 16)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of rows with 17", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 17)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of 64 rows", .cmd = CMD_REDUCE_MEAN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(64, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of 65 rows", .cmd = CMD_REDUCE_MEAN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(65, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of groups of 4 channels", .cmd = CMD_REDUCE_MEAN_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(3, 5, 96, 4)) }, .output_size = 1, .outputs = { NHWC(3, 5, 96, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of groups of 2 channels in front", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(12, 2, 65, 64)) }, .output_size = 1, .outputs = { NCHW(12, 1, 65, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce mean of one element", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(31, 1, 33)) }, .output_size = 1, .outputs = { NHWC(31, 1, 33) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double })

PARITY_CASE("parity reduce mean in video VAEs",
	{ .name = "groups in front", .cmd = CMD_REDUCE_MEAN_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(48, 4, 3, 30, 52)) }, .output_size = 1, .outputs = { NCHW(48, 1, 3, 30, 52) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "groups at the end", .cmd = CMD_REDUCE_MEAN_FORWARD(4), .input_size = 1, .inputs = { IN(NHWC(3, 30, 52, 48, 8)) }, .output_size = 1, .outputs = { NHWC(3, 30, 52, 48, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "3 axes of 5", .cmd = CMD_REDUCE_MEAN_FORWARD(1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(2, 5, 30, 52, 48)) }, .output_size = 1, .outputs = { NHWC(2, 1, 1, 1, 48) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double })

PARITY_CASE("parity reduce norm2 over more shapes",
	{ .name = "reduce norm2 of the first axis", .cmd = CMD_REDUCE_NORM2_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65)) }, .output_size = 1, .outputs = { NHWC(1, 33, 65) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of 3 axes", .cmd = CMD_REDUCE_NORM2_FORWARD(1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(3, 31, 33, 17)) }, .output_size = 1, .outputs = { NHWC(3, 1, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of all axes", .cmd = CMD_REDUCE_NORM2_FORWARD(0, 1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(1, 1, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of all axes to a scalar", .cmd = CMD_REDUCE_NORM2_FORWARD(0, 1, 2), .input_size = 1, .inputs = { IN(NHWC(1, 4097, 129)) }, .output_size = 1, .outputs = { NHWC(1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of axes that are apart", .cmd = CMD_REDUCE_NORM2_FORWARD(0, 2), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65, 4)) }, .output_size = 1, .outputs = { NHWC(1, 33, 1, 4) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of axes that are apart, with the last one", .cmd = CMD_REDUCE_NORM2_FORWARD(1, 3), .input_size = 1, .inputs = { IN(NHWC(3, 33, 65, 20)) }, .output_size = 1, .outputs = { NHWC(3, 1, 65, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of 2 axes in NCHW", .cmd = CMD_REDUCE_NORM2_FORWARD(2, 3), .input_size = 1, .inputs = { IN(NCHW(2, 64, 31, 33)) }, .output_size = 1, .outputs = { NCHW(2, 64, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of a long axis", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(1, 16384, 32)) }, .output_size = 1, .outputs = { NHWC(1, 1, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of a long axis with 1 more", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 4097, 5)) }, .output_size = 1, .outputs = { NHWC(2, 1, 5) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of long rows", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 70001)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of rows with 16384", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16384)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of rows with 16385", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16385)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of rows with 15", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 15)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of rows with 16", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 16)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of rows with 17", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 17)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of 64 rows", .cmd = CMD_REDUCE_NORM2_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(64, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of 65 rows", .cmd = CMD_REDUCE_NORM2_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(65, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of groups of 4 channels", .cmd = CMD_REDUCE_NORM2_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(3, 5, 96, 4)) }, .output_size = 1, .outputs = { NHWC(3, 5, 96, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of groups of 2 channels in front", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(12, 2, 65, 64)) }, .output_size = 1, .outputs = { NCHW(12, 1, 65, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double },
	{ .name = "reduce norm2 of one element", .cmd = CMD_REDUCE_NORM2_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(31, 1, 33)) }, .output_size = 1, .outputs = { NHWC(31, 1, 33) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = reduce_in_double })

PARITY_CASE("parity reduce max over more shapes",
	{ .name = "reduce max of the first axis", .cmd = CMD_REDUCE_MAX_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65)) }, .output_size = 1, .outputs = { NHWC(1, 33, 65) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of 3 axes", .cmd = CMD_REDUCE_MAX_FORWARD(1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(3, 31, 33, 17)) }, .output_size = 1, .outputs = { NHWC(3, 1, 1, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of all axes", .cmd = CMD_REDUCE_MAX_FORWARD(0, 1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(1, 1, 1, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of all axes to a scalar", .cmd = CMD_REDUCE_MAX_FORWARD(0, 1, 2), .input_size = 1, .inputs = { IN(NHWC(1, 4097, 129)) }, .output_size = 1, .outputs = { NHWC(1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of axes that are apart", .cmd = CMD_REDUCE_MAX_FORWARD(0, 2), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65, 4)) }, .output_size = 1, .outputs = { NHWC(1, 33, 1, 4) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of axes that are apart, with the last one", .cmd = CMD_REDUCE_MAX_FORWARD(1, 3), .input_size = 1, .inputs = { IN(NHWC(3, 33, 65, 20)) }, .output_size = 1, .outputs = { NHWC(3, 1, 65, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of 2 axes in NCHW", .cmd = CMD_REDUCE_MAX_FORWARD(2, 3), .input_size = 1, .inputs = { IN(NCHW(2, 64, 31, 33)) }, .output_size = 1, .outputs = { NCHW(2, 64, 1, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of a long axis", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(1, 16384, 32)) }, .output_size = 1, .outputs = { NHWC(1, 1, 32) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of a long axis with 1 more", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 4097, 5)) }, .output_size = 1, .outputs = { NHWC(2, 1, 5) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of long rows", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 70001)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of rows with 16384", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16384)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of rows with 16385", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16385)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of rows with 15", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 15)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of rows with 16", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 16)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of rows with 17", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 17)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of 64 rows", .cmd = CMD_REDUCE_MAX_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(64, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of 65 rows", .cmd = CMD_REDUCE_MAX_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(65, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of groups of 4 channels", .cmd = CMD_REDUCE_MAX_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(3, 5, 96, 4)) }, .output_size = 1, .outputs = { NHWC(3, 5, 96, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of groups of 2 channels in front", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(12, 2, 65, 64)) }, .output_size = 1, .outputs = { NCHW(12, 1, 65, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce max of one element", .cmd = CMD_REDUCE_MAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(31, 1, 33)) }, .output_size = 1, .outputs = { NHWC(31, 1, 33) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

PARITY_CASE("parity reduce min over more shapes",
	{ .name = "reduce min of the first axis", .cmd = CMD_REDUCE_MIN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65)) }, .output_size = 1, .outputs = { NHWC(1, 33, 65) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of 3 axes", .cmd = CMD_REDUCE_MIN_FORWARD(1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(3, 31, 33, 17)) }, .output_size = 1, .outputs = { NHWC(3, 1, 1, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of all axes", .cmd = CMD_REDUCE_MIN_FORWARD(0, 1, 2, 3), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(1, 1, 1, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of all axes to a scalar", .cmd = CMD_REDUCE_MIN_FORWARD(0, 1, 2), .input_size = 1, .inputs = { IN(NHWC(1, 4097, 129)) }, .output_size = 1, .outputs = { NHWC(1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of axes that are apart", .cmd = CMD_REDUCE_MIN_FORWARD(0, 2), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65, 4)) }, .output_size = 1, .outputs = { NHWC(1, 33, 1, 4) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of axes that are apart, with the last one", .cmd = CMD_REDUCE_MIN_FORWARD(1, 3), .input_size = 1, .inputs = { IN(NHWC(3, 33, 65, 20)) }, .output_size = 1, .outputs = { NHWC(3, 1, 65, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of 2 axes in NCHW", .cmd = CMD_REDUCE_MIN_FORWARD(2, 3), .input_size = 1, .inputs = { IN(NCHW(2, 64, 31, 33)) }, .output_size = 1, .outputs = { NCHW(2, 64, 1, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of a long axis", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(1, 16384, 32)) }, .output_size = 1, .outputs = { NHWC(1, 1, 32) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of a long axis with 1 more", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 4097, 5)) }, .output_size = 1, .outputs = { NHWC(2, 1, 5) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of long rows", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 70001)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of rows with 16384", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16384)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of rows with 16385", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16385)) }, .output_size = 1, .outputs = { NHWC(3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of rows with 15", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 15)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of rows with 16", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 16)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of rows with 17", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 17)) }, .output_size = 1, .outputs = { NHWC(777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of 64 rows", .cmd = CMD_REDUCE_MIN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(64, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of 65 rows", .cmd = CMD_REDUCE_MIN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(65, 128)) }, .output_size = 1, .outputs = { NHWC(128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of groups of 4 channels", .cmd = CMD_REDUCE_MIN_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(3, 5, 96, 4)) }, .output_size = 1, .outputs = { NHWC(3, 5, 96, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of groups of 2 channels in front", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(12, 2, 65, 64)) }, .output_size = 1, .outputs = { NCHW(12, 1, 65, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "reduce min of one element", .cmd = CMD_REDUCE_MIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(31, 1, 33)) }, .output_size = 1, .outputs = { NHWC(31, 1, 33) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

PARITY_CASE("parity argmax over more shapes",
	{ .name = "argmax of the first axis", .cmd = CMD_ARGMAX_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 1, 33, 65) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of a long axis", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(1, 16384, 32)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 1, 1, 32) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of a long axis with 1 more", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 4097, 5)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 1, 5) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of long rows", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 70001)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of rows with 16384", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16384)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of rows with 16385", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16385)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of rows with 15", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 15)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of rows with 16", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 16)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of rows with 17", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 17)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of 64 rows", .cmd = CMD_ARGMAX_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(64, 128)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of 65 rows", .cmd = CMD_ARGMAX_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(65, 128)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of groups of 4 channels", .cmd = CMD_ARGMAX_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(3, 5, 96, 4)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 5, 96, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of groups of 2 channels in front", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(12, 2, 65, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NCHW(32S, 12, 1, 65, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmax of one element", .cmd = CMD_ARGMAX_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(31, 1, 33)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 31, 1, 33) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

PARITY_CASE("parity argmin over more shapes",
	{ .name = "argmin of the first axis", .cmd = CMD_ARGMIN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(31, 33, 65)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 1, 33, 65) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of a long axis", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(1, 16384, 32)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 1, 1, 32) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of a long axis with 1 more", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 4097, 5)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 2, 1, 5) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of long rows", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 70001)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of rows with 16384", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16384)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of rows with 16385", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(3, 16385)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of rows with 15", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 15)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of rows with 16", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 16)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of rows with 17", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(777, 17)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 777, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of 64 rows", .cmd = CMD_ARGMIN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(64, 128)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of 65 rows", .cmd = CMD_ARGMIN_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(65, 128)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 128) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of groups of 4 channels", .cmd = CMD_ARGMIN_FORWARD(3), .input_size = 1, .inputs = { IN(NHWC(3, 5, 96, 4)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 3, 5, 96, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of groups of 2 channels in front", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NCHW(12, 2, 65, 64)) }, .output_size = 1, .outputs = { CPU_TENSOR_NCHW(32S, 12, 1, 65, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "argmin of one element", .cmd = CMD_ARGMIN_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(31, 1, 33)) }, .output_size = 1, .outputs = { CPU_TENSOR_NHWC(32S, 31, 1, 33) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

TEST_CASE("reductions with NaN, infinity and equal values")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_REDUCE_SUM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	static const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };
	const ccv_nnc_cmd_t cmds[] = { CMD_REDUCE_SUM_FORWARD(0), CMD_REDUCE_MEAN_FORWARD(0), CMD_REDUCE_MAX_FORWARD(0), CMD_REDUCE_MIN_FORWARD(0), CMD_REDUCE_NORM2_FORWARD(0), CMD_REDUCE_ISNAN_FORWARD(0), CMD_ARGMAX_FORWARD(0), CMD_ARGMIN_FORWARD(0) };
	// With one item for each output, with vectors, in groups, and with partial results.
	const struct {
		int dim[3];
		int axis;
	} shapes[] = {
		{ { 5, 64, 4 }, 2 }, { { 5, 64, 7 }, 2 }, { { 5, 7, 130 }, 2 }, { { 2, 3, 40000 }, 2 },
		{ { 5, 64, 4 }, 1 }, { { 5, 63, 7 }, 1 }, { { 3, 300, 32 }, 1 }, { { 2, 5000, 5 }, 1 },
		{ { 70, 3, 32 }, 0 }, { { 9000, 1, 3 }, 0 }, { { 4, 1, 8 }, 1 },
	};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 3);
	int i, j, k, l;
	for (i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
	{
		const ccv_nnc_tensor_param_t shape = CPU_TENSOR_NHWC(32F, shapes[i].dim[0], shapes[i].dim[1], shapes[i].dim[2]);
		ccv_nnc_tensor_param_t b_shape = shape;
		b_shape.dim[shapes[i].axis] = 1;
		const int count = ccv_nnc_tensor_count(shape);
		const int b_count = ccv_nnc_tensor_count(b_shape);
		float* const values = (float*)ccmalloc(sizeof(float) * count);
		float* const b = (float*)ccmalloc(sizeof(float) * b_count);
		float* const c = (float*)ccmalloc(sizeof(float) * b_count);
		for (j = 0; j < count; j++)
			values[j] = (int)(dsfmt_genrand_close_open(&dsfmt) * 7) - 3; // Many are the same, and the sums are exact.
		// Some of the outputs have special values among what they reduce. The first element, thus, NaN at index 0 is covered too.
		const float specials[] = { NAN, INFINITY, -INFINITY, NAN };
		values[0] = NAN;
		for (j = 0; j < ccv_max(b_count / 4, 2); j++)
			values[(int)(dsfmt_genrand_close_open(&dsfmt) * count)] = specials[j % 4];
		for (j = 0; j < 3; j++)
			for (k = 0; k < sizeof(cmds) / sizeof(cmds[0]); k++)
			{
				ccv_nnc_tensor_param_t a_params = shape;
				ccv_nnc_tensor_param_t b_params = b_shape;
				a_params.datatype = datatypes[j];
				const int is_integer = cmds[k].cmd == CCV_NNC_REDUCE_ISNAN_FORWARD || cmds[k].cmd == CCV_NNC_ARGMAX_FORWARD || cmds[k].cmd == CCV_NNC_ARGMIN_FORWARD;
				b_params.datatype = is_integer ? CCV_32S : datatypes[j];
				const parity_tensor_t at = parity_tensor_new(a_params, 0, 0);
				const parity_tensor_t bt = parity_tensor_new(b_params, 0, 0);
				parity_from_float(values, at.host->data.u8, count, datatypes[j]);
				parity_tensor_upload(at);
				ccv_nnc_cmd_t cmd = cmds[k];
				cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
				cmd.info.reduce.axis[0] = shapes[i].axis;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(at.tensor), TENSOR_LIST(bt.tensor), 0), CCV_NNC_EXEC_SUCCESS, "command %d on shape %d should succeed", k, i);
				parity_tensor_download(bt);
				if (is_integer)
					for (l = 0; l < b_count; l++)
						b[l] = bt.host->data.i32[l];
				else
					parity_to_float(bt.host->data.u8, b, b_count, datatypes[j]);
				reduce_reference(cmd.cmd, values, shape, c, b_shape);
				for (l = 0; l < b_count; l++)
				{
					if (isfinite(c[l]))
						{ REQUIRE_EQ_WITH_TOLERANCE(b[l], c[l], is_integer ? 0 : parity_epsilon(datatypes[j]) * 2 * fabsf(c[l]), "command %d on shape %d in %s at %d", k, i, parity_datatype_name(datatypes[j]), l); }
					else
						{ REQUIRE(isnan(c[l]) ? isnan(b[l]) : b[l] == c[l], "command %d on shape %d in %s at %d is %f, should be %f", k, i, parity_datatype_name(datatypes[j]), l, b[l], c[l]); }
				}
				parity_tensor_free(at);
				parity_tensor_free(bt);
			}
		ccfree(values);
		ccfree(b);
		ccfree(c);
	}
}

TEST_CASE("reductions with views that are aligned to vectors")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_REDUCE_SUM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	static const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };
	const ccv_nnc_cmd_t cmds[] = { CMD_REDUCE_SUM_FORWARD(0), CMD_REDUCE_MAX_FORWARD(0), CMD_REDUCE_ISNAN_FORWARD(0), CMD_ARGMIN_FORWARD(0) };
	const ccv_nnc_tensor_param_t a_whole = CPU_TENSOR_NHWC(32F, 80, 72, 48);
	const ccv_nnc_tensor_param_t a_shape = CPU_TENSOR_NHWC(32F, 75, 67, 32);
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = { 1, 2, 8 };
	int stride[CCV_NNC_MAX_DIM_ALLOC] = { 72 * 48, 48, 1 };
	float* const values = (float*)ccmalloc(sizeof(float) * 75 * 67 * 32);
	float* const c = (float*)ccmalloc(sizeof(float) * 75 * 67 * 32);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 4);
	int i, j, k, l;
	for (i = 0; i < 3; i++)
		for (j = 0; j < sizeof(cmds) / sizeof(cmds[0]); j++)
			for (k = 0; k < 3; k++) // The axis.
			{
				const int is_integer = cmds[j].cmd == CCV_NNC_REDUCE_ISNAN_FORWARD || cmds[j].cmd == CCV_NNC_ARGMIN_FORWARD;
				ccv_nnc_tensor_param_t a_params = a_whole;
				a_params.datatype = datatypes[i];
				ccv_nnc_tensor_param_t b_params = a_whole;
				b_params.datatype = is_integer ? CCV_32S : datatypes[i];
				const parity_tensor_t a = parity_tensor_new(a_params, 0, 0);
				const parity_tensor_t b = parity_tensor_new(b_params, 0, 0);
				ccv_nnc_tensor_param_t a_view_params = a_shape;
				a_view_params.type = a.device->info.type;
				a_view_params.datatype = a_params.datatype;
				ccv_nnc_tensor_param_t b_shape = a_shape;
				b_shape.dim[k] = 1;
				ccv_nnc_tensor_param_t b_view_params = b_shape;
				b_view_params.type = b.device->info.type;
				b_view_params.datatype = b_params.datatype;
				ccv_nnc_tensor_view_t* const a_view = ccv_nnc_tensor_view_new(a.device, a_view_params, ofs, stride);
				ccv_nnc_tensor_view_t* const b_view = ccv_nnc_tensor_view_new(b.device, b_view_params, ofs, stride);
				float* const whole = (float*)ccmalloc(sizeof(float) * 80 * 72 * 48);
				for (l = 0; l < 80 * 72 * 48; l++)
					whole[l] = NAN; // Whatever is around the view must not count.
				for (l = 0; l < 75 * 67 * 32; l++)
				{
					values[l] = (int)(dsfmt_genrand_close_open(&dsfmt) * 15) - 7;
					if (cmds[j].cmd == CCV_NNC_REDUCE_ISNAN_FORWARD && l % 1111 == 0)
						values[l] = NAN;
					whole[((l / (67 * 32) + ofs[0]) * 72 + l / 32 % 67 + ofs[1]) * 48 + l % 32 + ofs[2]] = values[l];
				}
				parity_from_float(whole, a.host->data.u8, 80 * 72 * 48, datatypes[i]);
				parity_tensor_upload(a);
				parity_tensor_upload(b);
				ccv_nnc_cmd_t cmd = cmds[j];
				cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
				cmd.info.reduce.axis[0] = k;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)a_view), TENSOR_LIST((ccv_nnc_tensor_t*)b_view), 0), CCV_NNC_EXEC_SUCCESS, "command %d on axis %d should succeed", j, k);
				parity_tensor_download(b);
				if (is_integer)
					for (l = 0; l < 80 * 72 * 48; l++)
						whole[l] = b.host->data.i32[l];
				else
					parity_to_float(b.host->data.u8, whole, 80 * 72 * 48, datatypes[i]);
				reduce_reference(cmd.cmd, values, a_shape, c, b_shape);
				const int b_rows = b_shape.dim[1], b_cols = b_shape.dim[2];
				for (l = 0; l < ccv_nnc_tensor_count(b_shape); l++)
				{
					const size_t o = ((l / (b_rows * b_cols) + ofs[0]) * 72 + l / b_cols % b_rows + ofs[1]) * 48 + l % b_cols + ofs[2];
					REQUIRE_EQ_WITH_TOLERANCE(whole[o], c[l], is_integer ? 0 : parity_epsilon(datatypes[i]) * 2 * fabsf(c[l]), "command %d on axis %d in %s at %d", j, k, parity_datatype_name(datatypes[i]), l);
				}
				// The rest of the output still has the pattern.
				const size_t size = CCV_GET_DATA_TYPE_SIZE(b_params.datatype);
				size_t touched = 0;
				for (l = 0; l < 80 * 72 * 48; l++)
				{
					const int x = l / (72 * 48) - ofs[0], y = l / 48 % 72 - ofs[1], z = l % 48 - ofs[2];
					if (x >= 0 && x < b_shape.dim[0] && y >= 0 && y < b_shape.dim[1] && z >= 0 && z < b_shape.dim[2])
						continue;
					int m;
					for (m = 0; m < size; m++)
						touched += b.host->data.u8[l * size + m] != PARITY_PATTERN;
				}
				REQUIRE_EQ(touched, 0, "command %d on axis %d in %s should not write out of bounds", j, k, parity_datatype_name(datatypes[i]));
				ccfree(whole);
				ccv_nnc_tensor_view_free(a_view);
				ccv_nnc_tensor_view_free(b_view);
				parity_tensor_free(a);
				parity_tensor_free(b);
			}
	ccfree(values);
	ccfree(c);
}

TEST_CASE("argmax into other data types and other shapes")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_ARGMAX_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	static const int datatypes[] = { CCV_32S, CCV_32F, CCV_16F, CCV_16BF };
	const ccv_nnc_tensor_param_t shapes[] = { CPU_TENSOR_NHWC(32F, 6, 1, 7), CPU_TENSOR_NHWC(32F, 6, 7), CPU_TENSOR_NHWC(32F, 42) };
	const parity_tensor_t a = parity_tensor_new(CPU_TENSOR_NHWC(32F, 6, 50, 7), 0, 0);
	int i, j, k;
	for (i = 0; i < 6 * 50 * 7; i++)
		a.host->data.f32[i] = 0;
	for (i = 0; i < 42; i++)
		a.host->data.f32[(i / 7 * 50 + (i * 11 + 3) % 50) * 7 + i % 7] = 1;
	parity_tensor_upload(a);
	ccv_nnc_cmd_t cmd = CMD_ARGMAX_FORWARD(1);
	cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	for (i = 0; i < 3; i++)
		for (j = 0; j < 4; j++)
		{
			ccv_nnc_tensor_param_t params = shapes[i];
			params.datatype = datatypes[j];
			const parity_tensor_t b = parity_tensor_new(params, 0, 0);
			float values[42];
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor), TENSOR_LIST(b.tensor), 0), CCV_NNC_EXEC_SUCCESS, "argmax should succeed");
			parity_tensor_download(b);
			if (datatypes[j] == CCV_32S)
				for (k = 0; k < 42; k++)
					values[k] = b.host->data.i32[k];
			else
				parity_to_float(b.host->data.u8, values, 42, datatypes[j]);
			for (k = 0; k < 42; k++)
				REQUIRE_EQ((int)values[k], (k * 11 + 3) % 50, "argmax to %s, shape %d, at %d", parity_datatype_name(datatypes[j]), i, k);
			parity_tensor_free(b);
		}
	parity_tensor_free(a);
}

TEST_CASE("reductions refuse shapes and data types they cannot do")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_REDUCE_SUM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 6, 5, 7), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 6, 5, 2), 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 6, 5, 1), 0);
	ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 6, 5, 1), 0);
	ccv_nnc_cmd_t cmd = CMD_REDUCE_SUM_FORWARD(2);
	cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	REQUIRE(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0) != CCV_NNC_EXEC_SUCCESS, "the shape doesn't match");
	REQUIRE(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(c), 0) != CCV_NNC_EXEC_SUCCESS, "the data type doesn't match");
	REQUIRE(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(d), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "the output is larger than the input");
	cmd = CMD_ARGMAX_FORWARD(1);
	cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	REQUIRE(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(d), 0) != CCV_NNC_EXEC_SUCCESS, "the number of elements doesn't match");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(d);
}

#include "case_main.h"
