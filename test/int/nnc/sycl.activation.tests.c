#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// SWISH, SWISH_MUL, GELU, SIGMOID, TANH, RELU, LEAKY_RELU, SOFTMAX and GATED_DELTA.

TEST_SETUP()
{
	ccv_nnc_init();
}

PARITY_CASE("parity activations",
	{ .name = "swish", .cmd = CMD_SWISH_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "swish beta", .cmd = CMD_SWISH_FORWARD(1.7), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "gelu", .cmd = CMD_GELU_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "gelu tanh", .cmd = CMD_GELU_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sigmoid", .cmd = CMD_SIGMOID_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "tanh", .cmd = CMD_TANH_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "relu", .cmd = CMD_RELU_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "leaky relu", .cmd = CMD_LEAKY_RELU_FORWARD(0.2), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "soft cap tanh", .cmd = CMD_TANH_FORWARD(30), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), .std = 30) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "swish of large values", .cmd = CMD_SWISH_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(77, 333), -200, 200) }, .output_size = 1, .kind = PARITY_POINTWISE },
	{ .name = "sigmoid of large values", .cmd = CMD_SIGMOID_FORWARD(), .input_size = 1, .inputs = { IN(NCHW(77, 333), -200, 200) }, .output_size = 1, .kind = PARITY_POINTWISE },
	{ .name = "gelu of negative values", .cmd = CMD_GELU_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(77, 333), -4, -1) }, .output_size = 1, .kind = PARITY_POINTWISE },
	{ .name = "gelu tanh of negative values", .cmd = CMD_GELU_FORWARD(1), .input_size = 1, .inputs = { IN(NHWC(77, 333), -4, -1) }, .output_size = 1, .kind = PARITY_POINTWISE },
	{ .name = "gelu, 3 elements", .cmd = CMD_GELU_FORWARD(0), .input_size = 1, .inputs = { IN(NHWC(3)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE })

PARITY_CASE("parity swish mul",
	{ .name = "swish mul", .cmd = CMD_SWISH_MUL_FORWARD(1.7, 0.25), .input_size = 2, .inputs = { IN(NHWC(77, 333)), IN(NHWC(77, 333)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "weighted swish mul", .cmd = CMD_WEIGHTED_SWISH_MUL_FORWARD(1.7, 0.25, 0), .input_size = 3, .inputs = { IN(NHWC(77, 333)), IN(NHWC(77, 333)), IN(NHWC(77)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "weighted clamped swish mul", .cmd = CMD_WEIGHTED_SWISH_MUL_FORWARD(1.7, 0.25, 0.7), .input_size = 3, .inputs = { IN(NHWC(2, 5, 7, 64)), IN(NHWC(2, 5, 7, 64)), IN(NHWC(2, 5)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_OUT_VIEW | PARITY_INPLACE },
	{ .name = "weighted swish mul, a weight covers a part of the row", .cmd = CMD_WEIGHTED_SWISH_MUL_FORWARD(1.7, 0.25, 0.7), .input_size = 3, .inputs = { IN(NHWC(12, 36)), IN(NHWC(12, 36)), IN(NHWC(48)) }, .output_size = 1, .kind = PARITY_POINTWISE },
	{ .name = "weighted swish mul, one weight", .cmd = CMD_WEIGHTED_SWISH_MUL_FORWARD(1, 1, 0), .input_size = 3, .inputs = { IN(NHWC(12, 36)), IN(NHWC(12, 36)), IN(NHWC(1)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS })

// The CPU implementation normalizes over everything but the first dimension.
static int softmax_over_last_axis(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	const int cols = inputs[0]->info.dim[ccv_nnc_tensor_nd(inputs[0]->info.dim) - 1];
	const int rows = ccv_nnc_tensor_count(inputs[0]->info) / cols;
	ccv_nnc_tensor_t a = ccv_nnc_tensor(inputs[0]->data.f32, CPU_TENSOR_NHWC(32F, rows, cols), 0);
	ccv_nnc_tensor_t b = ccv_nnc_tensor(outputs[0]->data.f32, CPU_TENSOR_NHWC(32F, rows, cols), 0);
	ccv_nnc_cmd_t cmd = op->cmd;
	cmd.backend = CCV_NNC_BACKEND_CPU_REF;
	return ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(&a), TENSOR_LIST(&b), 0);
}

PARITY_CASE("parity softmax",
	{ .name = "softmax", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(128, 512), .std = 2) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "softmax 77", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(333, 77), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "softmax 4096", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NCHW(130, 4096), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "softmax 16384", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NCHW(50, 16384), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "softmax 70001", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NCHW(5, 70001), .std = 3) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "softmax 129", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(333, 129), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "softmax 4", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(1025, 4), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "softmax 3", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(1025, 3), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "softmax 1", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(65, 1), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "softmax, one dimension", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(1053), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "softmax, large values", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(65, 1024), 29000, 30000) }, .output_size = 1, .kind = PARITY_ACCUM },
	{ .name = "softmax, 3 dimensions", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(12, 65, 77), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE, .reference = softmax_over_last_axis },
	{ .name = "softmax, 4 dimensions", .cmd = CMD_SOFTMAX_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 5, 9, 64), .std = 5) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS | PARITY_INPLACE, .reference = softmax_over_last_axis })

// Exec on the first GPU, the values are in the given data types there.
static int exec_on_gpu(const ccv_nnc_cmd_t cmd, const float* const* const a, const int* const a_datatypes, const ccv_nnc_tensor_param_t* const a_params, const int input_size, float* const b, const int b_datatype, const ccv_nnc_tensor_param_t b_params)
{
	parity_tensor_t inputs[3];
	ccv_nnc_tensor_t* input_tensors[3];
	ccv_nnc_tensor_param_t params;
	int i;
	for (i = 0; i < input_size; i++)
	{
		params = a_params[i];
		params.datatype = a_datatypes[i];
		inputs[i] = parity_tensor_new(params, 0, 0);
		parity_from_float(a[i], inputs[i].host->data.u8, ccv_nnc_tensor_count(params), params.datatype);
		parity_tensor_upload(inputs[i]);
		input_tensors[i] = inputs[i].tensor;
	}
	params = b_params;
	params.datatype = b_datatype;
	const parity_tensor_t output = parity_tensor_new(params, 0, 0);
	ccv_nnc_cmd_t gpu_cmd = cmd;
	gpu_cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	const int status = ccv_nnc_cmd_exec(gpu_cmd, ccv_nnc_no_hint, 0, input_tensors, input_size, TENSOR_LIST(output.tensor), 0);
	parity_tensor_download(output);
	parity_to_float(output.host->data.u8, b, ccv_nnc_tensor_count(params), b_datatype);
	for (i = 0; i < input_size; i++)
		parity_tensor_free(inputs[i]);
	parity_tensor_free(output);
	return status;
}

static const int float_datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };

TEST_CASE("activations with different data types for the input and the output")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SWISH_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const ccv_nnc_cmd_t cmds[] = { CMD_SWISH_FORWARD(1), CMD_SWISH_FORWARD(1.7), CMD_GELU_FORWARD(0), CMD_GELU_FORWARD(1), CMD_TANH_FORWARD(0), CMD_TANH_FORWARD(3), CMD_LEAKY_RELU_FORWARD(0.2), CMD_SWISH_MUL_FORWARD(1.7, 0.25) };
	const ccv_nnc_tensor_param_t params[] = { CPU_TENSOR_NHWC(32F, 11, 125), CPU_TENSOR_NHWC(32F, 11, 125) };
	enum { COUNT = 11 * 125 };
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params[0], 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, params[0], 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, params[0], 0);
	float* const values = (float*)ccmalloc(sizeof(float) * COUNT);
	uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * COUNT);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 10);
	int i, j, k, l;
	for (i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++)
		for (j = 0; j < 3; j++)
			for (k = 0; k < 3; k++)
			{
				const int is_swish_mul = cmds[i].cmd == CCV_NNC_SWISH_MUL_FORWARD;
				// For SWISH_MUL, the second data type is the one of the gate, the output has the type of the value.
				const int datatypes[] = { float_datatypes[j], float_datatypes[k] };
				const int output_datatype = is_swish_mul ? datatypes[0] : datatypes[1];
				for (l = 0; l < COUNT; l++)
					a->data.f32[l] = parity_random(&dsfmt, 0, 0, 3), c->data.f32[l] = parity_random(&dsfmt, 0, 0, 3);
				parity_from_float(a->data.f32, typed, COUNT, datatypes[0]);
				parity_to_float(typed, a->data.f32, COUNT, datatypes[0]);
				parity_from_float(c->data.f32, typed, COUNT, datatypes[1]);
				parity_to_float(typed, c->data.f32, COUNT, datatypes[1]);
				ccv_nnc_cmd_t cmd = cmds[i];
				cmd.backend = CCV_NNC_BACKEND_CPU_REF;
				ccv_nnc_tensor_t* const inputs[] = { a, c };
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, inputs, is_swish_mul ? 2 : 1, TENSOR_LIST(b), 0), CCV_NNC_EXEC_SUCCESS, "the reference should succeed");
				const float* const data[] = { a->data.f32, c->data.f32 };
				REQUIRE_EQ(exec_on_gpu(cmd, data, datatypes, params, is_swish_mul ? 2 : 1, values, output_datatype, params[0]), CCV_NNC_EXEC_SUCCESS, "command %d from %s to %s should succeed", i, parity_datatype_name(datatypes[0]), parity_datatype_name(datatypes[1]));
				const parity_stat_t stat = parity_compare(values, b->data.f32, COUNT, PARITY_POINTWISE, 4 * parity_epsilon(output_datatype));
				REQUIRE(stat.over == 0 && stat.nonfinite == 0, "command %d from %s to %s is off by %g", i, parity_datatype_name(datatypes[0]), parity_datatype_name(datatypes[1]), stat.max_abs);
			}
	ccfree(values);
	ccfree(typed);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
}

TEST_CASE("activations propagate NaN and infinity")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SWISH_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	// What the function is at positive and negative infinity.
	const struct {
		ccv_nnc_cmd_t cmd;
		float positive;
		float negative;
	} ops[] = {
		{ CMD_SWISH_FORWARD(1), INFINITY, NAN },
		{ CMD_SWISH_FORWARD(1.7), INFINITY, NAN },
		{ CMD_GELU_FORWARD(0), INFINITY, NAN },
		{ CMD_GELU_FORWARD(1), INFINITY, NAN },
		{ CMD_SIGMOID_FORWARD(), 1, 0 },
		{ CMD_TANH_FORWARD(0), 1, -1 },
		{ CMD_TANH_FORWARD(3), 3, -3 },
		{ CMD_RELU_FORWARD(), INFINITY, 0 },
		{ CMD_LEAKY_RELU_FORWARD(0.2), INFINITY, -INFINITY },
		{ CMD_SWISH_MUL_FORWARD(1, 1), INFINITY, -INFINITY }, // The gate is 1.
		{ CMD_WEIGHTED_SWISH_MUL_FORWARD(1, 1, 2), 0, 0 }, // Clamped, only NaN has to come through.
	};
	enum { COUNT = 11 }; // 2 vectors and 3 more.
	const ccv_nnc_tensor_param_t params[] = { CPU_TENSOR_NHWC(32F, COUNT), CPU_TENSOR_NHWC(32F, COUNT), CPU_TENSOR_NHWC(32F, 1) };
	float a[COUNT], b[COUNT], ones[COUNT];
	const float* const inputs[] = { a, ones, ones };
	int i, j, k, l;
	for (i = 0; i < COUNT; i++)
		ones[i] = 1;
	for (i = 0; i < sizeof(ops) / sizeof(ops[0]); i++)
		for (j = 0; j < 3; j++)
			for (k = 0; k < COUNT; k++)
			{
				const int datatypes[] = { float_datatypes[j], float_datatypes[j], float_datatypes[j] };
				const int is_swish_mul = ops[i].cmd.cmd == CCV_NNC_SWISH_MUL_FORWARD;
				const int is_weighted = is_swish_mul && ops[i].cmd.info.swish_mul.weighted;
				for (l = 0; l < COUNT; l++)
					a[l] = 0.5;
				a[k] = NAN;
				a[(k + 1) % COUNT] = INFINITY;
				a[(k + 2) % COUNT] = -INFINITY;
				REQUIRE_EQ(exec_on_gpu(ops[i].cmd, inputs, datatypes, params, is_swish_mul ? 2 + is_weighted : 1, b, float_datatypes[j], params[0]), CCV_NNC_EXEC_SUCCESS, "command %d should succeed", i);
				REQUIRE(isnan(b[k]), "command %d in %s should propagate NaN at %d", i, parity_datatype_name(float_datatypes[j]), k);
				for (l = 3; l < COUNT; l++)
					REQUIRE(isfinite(b[(k + l) % COUNT]), "command %d in %s should not spread NaN from %d to %d", i, parity_datatype_name(float_datatypes[j]), k, (k + l) % COUNT);
				if (is_weighted)
					continue;
				const float positive = b[(k + 1) % COUNT];
				const float negative = b[(k + 2) % COUNT];
				REQUIRE(positive == ops[i].positive, "command %d in %s is %f at infinity", i, parity_datatype_name(float_datatypes[j]), positive);
				REQUIRE(isnan(ops[i].negative) ? isnan(negative) : negative == ops[i].negative, "command %d in %s is %f at negative infinity", i, parity_datatype_name(float_datatypes[j]), negative);
			}
}

TEST_CASE("softmax with NaN, infinity and masked values")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SOFTMAX_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	enum { ROWS = 6 };
	const int widths[] = { 5, 77, 512, 5000 };
	int i, j, k, l;
	for (i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
	{
		const int cols = widths[i];
		const ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, ROWS, cols);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, params, 0);
		float* const b = (float*)ccmalloc(sizeof(float) * ROWS * cols);
		for (j = 0; j < ROWS * cols; j++)
			a->data.f32[j] = (j * 7 % 16) * 0.25 - 2;
		a->data.f32[1 * cols + cols - 1] = NAN;
		a->data.f32[2 * cols + cols / 2] = INFINITY;
		for (j = 2; j < cols; j++) // As a causal mask does.
			a->data.f32[3 * cols + j] = -INFINITY;
		for (j = 0; j < cols; j++) // Nothing to normalize.
			a->data.f32[4 * cols + j] = -INFINITY;
		ccv_nnc_cmd_t cmd = CMD_SOFTMAX_FORWARD();
		cmd.backend = CCV_NNC_BACKEND_CPU_REF;
		ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(c), 0);
		for (j = 0; j < 3; j++)
		{
			const float* const inputs[] = { a->data.f32 };
			REQUIRE_EQ(exec_on_gpu(cmd, inputs, float_datatypes + j, &params, 1, b, float_datatypes[j], params), CCV_NNC_EXEC_SUCCESS, "softmax should succeed");
			for (k = 0; k < ROWS; k++)
				for (l = 0; l < cols; l++)
				{
					const float value = b[k * cols + l];
					if (k == 1 || k == 2 || k == 4)
						{ REQUIRE(isnan(value), "row %d of %d in %s should be NaN at %d", k, cols, parity_datatype_name(float_datatypes[j]), l); }
					else
						{ REQUIRE_EQ_WITH_TOLERANCE(value, c->data.f32[k * cols + l], 2 * parity_epsilon(float_datatypes[j]) * c->data.f32[k * cols + l] + 1e-7, "row %d of %d in %s should match at %d", k, cols, parity_datatype_name(float_datatypes[j]), l); }
				}
		}
		ccfree(b);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(c);
	}
}

PARITY_CASE("parity gated delta",
	{ .name = "gated delta", .cmd = CMD_GATED_DELTA_FORWARD(1, 0), .input_size = 6, .inputs = { IN(NHWC(2, 5, 3, 16), .std = 0.2), IN(NHWC(2, 5, 3, 16), .std = 0.2), IN(NHWC(2, 5, 3, 8)), IN(NHWC(2, 5, 3), -1, 0), IN(NHWC(2, 5, 3), 0.1, 0.9), IN(NHWC(2, 3, 8, 16)) }, .output_size = 2, .outputs = { NHWC(2, 5, 3, 8), NHWC(2, 3, 8, 16) }, .compare_size = 2, .kind = PARITY_ACCUM, .datatypes = PARITY_32F }) // The states are always 32F, sycl.norm.tests.c has the 16-bit types.

#include "case_main.h"
