#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// EWSUM, EWDIV, EWEXP, EWLOG, EWSQRT, EWABS, EWPOW, EWSIN, EWCOS, EWSOFTPLUS, CLAMP, MIN and MAX. The rows compare with the CPU
// implementations. These stop at 4 dimensions and only do FP32, hence, the cases after the rows compare with a loop.

TEST_SETUP()
{
	ccv_nnc_init();
}

PARITY_CASE("parity ewsum",
	{ .name = "sum of 2", .cmd = CMD_EWSUM_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sum of 3", .cmd = CMD_EWSUM_FORWARD(), .input_size = 3, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sum of 5", .cmd = CMD_EWSUM_FORWARD(), .input_size = 5, .inputs = { IN(NHWC(77, 333)), IN(NHWC(77, 333)), IN(NHWC(77, 333)), IN(NHWC(77, 333)), IN(NHWC(77, 333)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sum of 8", .cmd = CMD_EWSUM_FORWARD(), .input_size = 8, .inputs = { IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sum of 9", .cmd = CMD_EWSUM_FORWARD(), .input_size = 9, .inputs = { IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)), IN(NHWC(3, 33, 65)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sum of tokens", .cmd = CMD_EWSUM_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(1, 1024, 1536)), IN(NHWC(1, 1024, 1536)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE })

PARITY_CASE("parity ewdiv",
	{ .name = "div", .cmd = CMD_EWDIV_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64), 0.5, 4) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "reciprocal", .cmd = CMD_EWDIV_FORWARD(), .input_size = 2, .inputs = { {}, IN(NHWC(2, 31, 33, 64), 0.5, 4) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 64) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS })

PARITY_CASE("parity element-wise functions",
	{ .name = "exp", .cmd = CMD_EWEXP_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), -4, 4) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "log", .cmd = CMD_EWLOG_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), 0.01, 10) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sqrt", .cmd = CMD_EWSQRT_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), 0, 10) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "abs", .cmd = CMD_EWABS_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "pow 2", .cmd = CMD_EWPOW_FORWARD(2), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), 0, 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "pow 0.45", .cmd = CMD_EWPOW_FORWARD(0.45), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), 0.01, 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "sin", .cmd = CMD_EWSIN_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), -8, 8) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "cos", .cmd = CMD_EWCOS_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), -8, 8) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "exp NCHW", .cmd = CMD_EWEXP_FORWARD(), .input_size = 1, .inputs = { IN(NCHW(1, 16, 64, 64), -15, 10) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "exp odd", .cmd = CMD_EWEXP_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(3, 5, 7)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "abs one", .cmd = CMD_EWABS_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(1)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "pow -0.5", .cmd = CMD_EWPOW_FORWARD(-0.5), .input_size = 1, .inputs = { IN(NCHW(1, 31, 33, 5), 0.01, 3) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "softplus", .cmd = CMD_EWSOFTPLUS_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64), -8, 8) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE })

PARITY_CASE("parity clamp",
	{ .name = "clamp both", .cmd = CMD_CLAMP_FORWARD(-0.5, 1), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "clamp min", .cmd = CMD_CLAMP_FORWARD(0, NAN), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "clamp max", .cmd = CMD_CLAMP_FORWARD(NAN, 0.25), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE })

PARITY_CASE("parity min and max",
	{ .name = "min", .cmd = CMD_MIN_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "max", .cmd = CMD_MAX_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE })


#define DEVICE_COUNT ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU)

static const int float_datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };

static ccv_nnc_stream_context_t* _stream_new(const int device_id)
{
	int type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(type, device_id);
	return ccv_nnc_stream_context_new(type);
}

static ccv_nnc_tensor_param_t _params(const int datatype, const int nd, const int* const dim)
{
	ccv_nnc_tensor_param_t params = {
		.type = CCV_TENSOR_CPU_MEMORY,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = datatype,
	};
	memcpy(params.dim, dim, sizeof(int) * nd);
	return params;
}

static int _random_int(dsfmt_t* const dsfmt, const int lo, const int hi)
{
	return lo + (int)(dsfmt_genrand_close_open(dsfmt) * (hi - lo + 1));
}

// What the data type under test makes out of a value.
static float _round_to(const float x, const int datatype)
{
	uint32_t typed;
	float y;
	parity_from_float(&x, &typed, 1, datatype);
	parity_to_float(&typed, &y, 1, datatype);
	return y;
}

// The strides of a dense tensor over the dimensions of the output: aligned at the last one, 0 to repeat.
static void _broadcast_stride(const ccv_nnc_tensor_param_t params, const int nd, size_t stride[CCV_NNC_MAX_DIM_ALLOC])
{
	const int params_nd = ccv_nnc_tensor_nd(params.dim);
	size_t cstride = 1;
	int i;
	memset(stride, 0, sizeof(size_t) * CCV_NNC_MAX_DIM_ALLOC);
	for (i = params_nd - 1; i >= 0; i--)
	{
		stride[i + nd - params_nd] = params.dim[i] == 1 ? 0 : cstride;
		cstride *= params.dim[i];
	}
}

// Dense values to a tensor on GPU (that can be a view), and the values after rounding back to f.
static void _upload(const parity_tensor_t t, float* const f, const size_t count)
{
	const int datatype = t.tensor->info.datatype;
	uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * count);
	parity_from_float(f, typed, count, datatype);
	parity_to_float(typed, f, count, datatype);
	parity_tensor_copy(t, t.host->data.u8, typed, 1);
	parity_tensor_upload(t);
	ccfree(typed);
}

static void _download(const parity_tensor_t t, float* const f, const size_t count)
{
	uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * count);
	parity_tensor_download(t);
	parity_tensor_copy(t, t.host->data.u8, typed, 0);
	parity_to_float(typed, f, count, t.tensor->info.datatype);
	ccfree(typed);
}

// Both NaN, the same infinity, or close enough.
static int _is_same(const float a, const float b, const double tolerance)
{
	if (isnan(a) || isnan(b))
		return isnan(a) && isnan(b);
	if (isinf(a) || isinf(b))
		return a == b;
	return fabs((double)a - b) <= tolerance * (1 + fabs(b));
}

static double _tolerance(const int datatype)
{
	return parity_tolerance(PARITY_POINTWISE, datatype) * parity_epsilon(datatype);
}

// MARK - What Each Command Computes

enum {
	OP_EXP,
	OP_LOG,
	OP_SQRT,
	OP_ABS,
	OP_POW_2,
	OP_POW_45,
	OP_POW_NEGATIVE,
	OP_SIN,
	OP_COS,
	OP_SOFTPLUS,
	OP_CLAMP,
	OP_CLAMP_MIN,
	OP_CLAMP_MAX,
	OP_RECIPROCAL,
	OP_UNARY_COUNT,
	OP_DIV = OP_UNARY_COUNT,
	OP_MIN,
	OP_MAX,
	OP_COUNT
};

static const char* const op_names[] = { "exp", "log", "sqrt", "abs", "pow 2", "pow 0.45", "pow -0.5", "sin", "cos", "softplus", "clamp", "clamp min", "clamp max", "reciprocal", "div", "min", "max" };

static ccv_nnc_cmd_t _cmd(const int op)
{
	switch (op)
	{
		case OP_EXP:
			return CMD_EWEXP_FORWARD();
		case OP_LOG:
			return CMD_EWLOG_FORWARD();
		case OP_SQRT:
			return CMD_EWSQRT_FORWARD();
		case OP_ABS:
			return CMD_EWABS_FORWARD();
		case OP_POW_2:
			return CMD_EWPOW_FORWARD(2);
		case OP_POW_45:
			return CMD_EWPOW_FORWARD(0.45);
		case OP_POW_NEGATIVE:
			return CMD_EWPOW_FORWARD(-0.5);
		case OP_SIN:
			return CMD_EWSIN_FORWARD();
		case OP_COS:
			return CMD_EWCOS_FORWARD();
		case OP_SOFTPLUS:
			return CMD_EWSOFTPLUS_FORWARD();
		case OP_CLAMP:
			return CMD_CLAMP_FORWARD(-0.5, 1);
		case OP_CLAMP_MIN:
			return CMD_CLAMP_FORWARD(-0.5, NAN);
		case OP_CLAMP_MAX:
			return CMD_CLAMP_FORWARD(NAN, 1);
		case OP_MIN:
			return CMD_MIN_FORWARD();
		case OP_MAX:
			return CMD_MAX_FORWARD();
	}
	return CMD_EWDIV_FORWARD();
}

// NaN stays NaN in all of these, also where the CPU implementation returns the other operand.
static double _expected(const int op, const double a, const double b)
{
	if (isnan(a) || (op >= OP_UNARY_COUNT && isnan(b)))
		return NAN;
	switch (op)
	{
		case OP_EXP:
			return exp(a);
		case OP_LOG:
			return log(a);
		case OP_SQRT:
			return sqrt(a);
		case OP_ABS:
			return fabs(a);
		case OP_POW_2:
			return a * a;
		case OP_POW_45:
			return pow(a, 0.45f);
		case OP_POW_NEGATIVE:
			return pow(a, -0.5);
		case OP_SIN:
			return sin(a);
		case OP_COS:
			return cos(a);
		case OP_SOFTPLUS:
			return a > 0 ? a + log1p(exp(-a)) : log1p(exp(a));
		case OP_CLAMP:
			return a < -0.5 ? -0.5 : (a > 1 ? 1 : a);
		case OP_CLAMP_MIN:
			return a < -0.5 ? -0.5 : a;
		case OP_CLAMP_MAX:
			return a > 1 ? 1 : a;
		case OP_RECIPROCAL:
			return 1 / a;
		case OP_DIV:
			return a / b;
		case OP_MIN:
			return a < b ? a : b;
	}
	return a > b ? a : b;
}

static int _exec(const int op, ccv_nnc_tensor_t* const a, ccv_nnc_tensor_t* const b, ccv_nnc_tensor_t* const c, ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_cmd_t cmd = _cmd(op);
	cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	ccv_nnc_tensor_t* const unary[] = { a };
	ccv_nnc_tensor_t* const reciprocal[] = { 0, a };
	ccv_nnc_tensor_t* const binary[] = { a, b };
	const int status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, op == OP_RECIPROCAL ? reciprocal : (op >= OP_UNARY_COUNT ? binary : unary), op >= OP_RECIPROCAL ? 2 : 1, TENSOR_LIST(c), stream_context);
	if (stream_context)
		ccv_nnc_stream_context_wait(stream_context);
	return status;
}

// MARK - Random Shapes

// Up to 6 dimensions, with views, two data types, and the output in the memory of an input.
static int _random_failures(const int device_id, const int trials, const uint32_t seed)
{
	static const int sizes[] = { 1, 2, 3, 4, 5, 8, 12, 17 };
	ccv_nnc_stream_context_t* const stream_context = _stream_new(device_id);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	int trial, failures = 0;
	int i, j;
	for (trial = 0; trial < trials; trial++)
	{
		const int op = _random_int(&dsfmt, 0, OP_COUNT - 1);
		const int input_size = op >= OP_UNARY_COUNT ? 2 : 1;
		const int nd = _random_int(&dsfmt, 1, 6);
		int dim[CCV_NNC_MAX_DIM_ALLOC] = {};
		size_t k, count = 1;
		for (i = nd - 1; i >= 0; i--)
		{
			dim[i] = sizes[_random_int(&dsfmt, 0, 7)];
			if (count * dim[i] > 20000)
				dim[i] = 1;
			count *= dim[i];
		}
		// The inputs of MIN and MAX have the data type of the output.
		const int is_mixed = op != OP_MIN && op != OP_MAX && _random_int(&dsfmt, 0, 3) == 0;
		const int datatype = float_datatypes[_random_int(&dsfmt, 0, 2)];
		parity_tensor_t inputs[2] = {};
		float* values[2] = {};
		int inplace = -1;
		for (j = 0; j < input_size; j++)
		{
			const int input_datatype = is_mixed ? float_datatypes[_random_int(&dsfmt, 0, 2)] : datatype;
			inputs[j] = parity_tensor_new(_params(input_datatype, nd, dim), _random_int(&dsfmt, 0, 1), device_id);
			values[j] = (float*)ccmalloc(sizeof(float) * count);
			for (k = 0; k < count; k++)
				values[j][k] = parity_random(&dsfmt, 0.1, 4, 0) * (op == OP_LOG || op == OP_SQRT || (op >= OP_POW_2 && op <= OP_POW_NEGATIVE) || _random_int(&dsfmt, 0, 1) ? 1 : -1);
			_upload(inputs[j], values[j], count);
			if (input_datatype == datatype && _random_int(&dsfmt, 0, 3) == 0)
				inplace = j;
		}
		const parity_tensor_t output = inplace >= 0 ? inputs[inplace] : parity_tensor_new(_params(datatype, nd, dim), _random_int(&dsfmt, 0, 1), device_id);
		if (inplace < 0)
			parity_tensor_upload(output);
		ccv_nnc_stream_context_t* const stream = _random_int(&dsfmt, 0, 1) ? stream_context : 0;
		const int status = _exec(op, inputs[0].tensor, inputs[1].tensor, output.tensor, stream);
		float* const c = (float*)ccmalloc(sizeof(float) * count);
		_download(output, c, count);
		size_t wrong = 0;
		for (k = 0; k < count; k++)
			wrong += !_is_same(c[k], _round_to(_expected(op, values[0][k], input_size == 2 ? values[1][k] : 0), datatype), _tolerance(datatype));
		const long damage = parity_tensor_damage(output);
		if (status != CCV_NNC_EXEC_SUCCESS || wrong > 0 || damage > 0)
		{
			printf("\n\tfailed: trial %d, %s, status %d, %ld of %ld wrong, %ld bytes out of bounds, in place %d, on GPU %d%s, [", trial, op_names[op], status, (long)wrong, (long)count, damage, inplace, device_id, stream ? "" : ", no stream");
			for (i = 0; i < nd; i++)
				printf(i ? ", %d" : "%d", dim[i]);
			printf("]");
			for (j = 0; j < input_size; j++)
				printf(", input %d %s%s", j, parity_datatype_name(inputs[j].tensor->info.datatype), inputs[j].is_view ? " view" : "");
			printf(", output %s%s", parity_datatype_name(datatype), output.is_view ? " view" : "");
			++failures;
		}
		ccfree(c);
		if (inplace < 0)
			parity_tensor_free(output);
		for (j = 0; j < input_size; j++)
		{
			parity_tensor_free(inputs[j]);
			ccfree(values[j]);
		}
	}
	ccv_nnc_stream_context_free(stream_context);
	return failures;
}

TEST_CASE("random shapes, views and data types are the same as a loop")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const char* const seed = getenv("PARITY_SEED");
	int i;
	for (i = 0; i < DEVICE_COUNT; i++)
		REQUIRE_EQ(_random_failures(i, 600, (seed ? atoi(seed) : 1) + i), 0, "on GPU %d", i);
}

// MARK - EWSUM

#define MAX_SUM (20)

// Any number of inputs, some of them repeat along a dimension, and the output is the memory of any of them.
static int _random_sum_failures(const int device_id, const int trials, const uint32_t seed)
{
	static const int sizes[] = { 1, 2, 3, 4, 5, 8, 12, 17 };
	static const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF, CCV_32S };
	ccv_nnc_stream_context_t* const stream_context = _stream_new(device_id);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	int trial, failures = 0;
	int i, j;
	for (trial = 0; trial < trials; trial++)
	{
		const int input_size = _random_int(&dsfmt, 1, MAX_SUM);
		const int datatype = datatypes[_random_int(&dsfmt, 0, 3)];
		const int nd = _random_int(&dsfmt, 1, 5);
		int dim[CCV_NNC_MAX_DIM_ALLOC] = {};
		size_t k, count = 1;
		for (i = nd - 1; i >= 0; i--)
		{
			dim[i] = sizes[_random_int(&dsfmt, 0, 7)];
			if (count * dim[i] > 4000)
				dim[i] = 1;
			count *= dim[i];
		}
		parity_tensor_t inputs[MAX_SUM];
		ccv_nnc_tensor_t* input_tensors[MAX_SUM];
		double* const expected = (double*)cccalloc(count, sizeof(double));
		double* const magnitude = (double*)cccalloc(count, sizeof(double));
		int* const typed = (int*)ccmalloc(sizeof(int) * count);
		float* const f = (float*)ccmalloc(sizeof(float) * count);
		int inplace = -1;
		for (j = 0; j < input_size; j++)
		{
			ccv_nnc_tensor_param_t params = _params(datatype, nd, dim);
			const int is_broadcast = _random_int(&dsfmt, 0, 4) == 0;
			if (is_broadcast)
				params.dim[_random_int(&dsfmt, 0, nd - 1)] = 1;
			const size_t input_count = ccv_nnc_tensor_count(params);
			inputs[j] = parity_tensor_new(params, _random_int(&dsfmt, 0, 1), device_id);
			for (k = 0; k < input_count; k++)
			{
				typed[k] = _random_int(&dsfmt, -100000, 100000);
				f[k] = parity_random(&dsfmt, 0, 0, 1);
			}
			if (datatype == CCV_32S)
			{
				parity_tensor_copy(inputs[j], inputs[j].host->data.u8, (uint8_t*)typed, 1);
				parity_tensor_upload(inputs[j]);
			} else
				_upload(inputs[j], f, input_count);
			input_tensors[j] = inputs[j].tensor;
			if (input_count == count && _random_int(&dsfmt, 0, 7) == 0)
				inplace = j;
			size_t stride[CCV_NNC_MAX_DIM_ALLOC];
			int index[CCV_NNC_MAX_DIM_ALLOC] = {};
			_broadcast_stride(params, nd, stride);
			for (k = 0; k < count; k++)
			{
				size_t offset = 0;
				for (i = 0; i < nd; i++)
					offset += index[i] * stride[i];
				expected[k] += datatype == CCV_32S ? typed[offset] : f[offset];
				magnitude[k] += fabs(f[offset]);
				for (i = nd - 1; i >= 0 && ++index[i] == dim[i]; i--)
					index[i] = 0;
			}
		}
		const parity_tensor_t output = inplace >= 0 ? inputs[inplace] : parity_tensor_new(_params(datatype, nd, dim), _random_int(&dsfmt, 0, 1), device_id);
		if (inplace < 0)
			parity_tensor_upload(output);
		ccv_nnc_cmd_t cmd = CMD_EWSUM_FORWARD();
		cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
		ccv_nnc_stream_context_t* const stream = _random_int(&dsfmt, 0, 1) ? stream_context : 0;
		const int status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, input_tensors, input_size, TENSOR_LIST(output.tensor), stream);
		if (stream)
			ccv_nnc_stream_context_wait(stream);
		size_t wrong = 0;
		if (datatype == CCV_32S)
		{
			parity_tensor_download(output);
			parity_tensor_copy(output, output.host->data.u8, (uint8_t*)typed, 0);
			for (k = 0; k < count; k++)
				wrong += typed[k] != (int)expected[k];
		} else {
			_download(output, f, count);
			// Each addition in FP32 is off by up to half an epsilon of its result, which is never larger than the sum of the magnitudes.
			for (k = 0; k < count; k++)
			{
				const double bound = (input_size - 1) * 0.5 * parity_epsilon(CCV_32F) * magnitude[k] + parity_epsilon(datatype) * fabs(expected[k]);
				wrong += !(fabs(f[k] - expected[k]) <= bound);
			}
		}
		const long damage = parity_tensor_damage(output);
		if (status != CCV_NNC_EXEC_SUCCESS || wrong > 0 || damage > 0)
		{
			printf("\n\tfailed: trial %d, sum of %d, %s, status %d, %ld of %ld wrong, %ld bytes out of bounds, in place %d, on GPU %d%s", trial, input_size, parity_datatype_name(datatype), status, (long)wrong, (long)count, damage, inplace, device_id, stream ? "" : ", no stream");
			++failures;
		}
		if (inplace < 0)
			parity_tensor_free(output);
		for (j = 0; j < input_size; j++)
			parity_tensor_free(inputs[j]);
		ccfree(magnitude);
		ccfree(expected);
		ccfree(typed);
		ccfree(f);
	}
	ccv_nnc_stream_context_free(stream_context);
	return failures;
}

TEST_CASE("sum of any number of inputs is the same as a loop")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const char* const seed = getenv("PARITY_SEED");
	int i;
	for (i = 0; i < DEVICE_COUNT; i++)
		REQUIRE_EQ(_random_sum_failures(i, 300, (seed ? atoi(seed) : 1) + i), 0, "on GPU %d", i);
}

// MARK - Special Values

TEST_CASE("NaN, Inf and other special values")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const float special[] = { NAN, INFINITY, -INFINITY, 0, -0.f, 1, -1, 2.5, -2.5, 1e-3, 100, -100, 12345.678, -60000, 1e10, 1e-30 };
	enum { special_count = 16, count = special_count * special_count + 3 }; // All pairs, and a tail for a vectorized kernel.
	int i, j, k, x;
	for (i = 0; i < DEVICE_COUNT; i++)
		for (j = 0; j < 3; j++)
		{
			const int datatype = float_datatypes[j];
			ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, count);
			params.datatype = datatype;
			const parity_tensor_t a = parity_tensor_new(params, 0, i);
			const parity_tensor_t b = parity_tensor_new(params, 0, i);
			const parity_tensor_t c = parity_tensor_new(params, 0, i);
			float av[count], bv[count], cv[count];
			for (x = 0; x < count; x++)
			{
				av[x] = special[x % special_count];
				bv[x] = special[(x / special_count) % special_count];
			}
			_upload(a, av, count);
			_upload(b, bv, count);
			for (k = 0; k < OP_COUNT; k++)
			{
				REQUIRE_EQ(_exec(k, a.tensor, b.tensor, c.tensor, 0), CCV_NNC_EXEC_SUCCESS, "%s", op_names[k]);
				_download(c, cv, count);
				for (x = 0; x < count; x++)
				{
					const float expected = _round_to(_expected(k, av[x], bv[x]), datatype);
					REQUIRE(_is_same(cv[x], expected, _tolerance(datatype)), "%s of %g and %g in %s on GPU %d is %g and not %g", op_names[k], av[x], bv[x], parity_datatype_name(datatype), i, cv[x], expected);
				}
			}
			ccv_nnc_tensor_t* sum[9];
			for (k = 1; k <= 9; k++)
			{
				sum[k - 1] = k == 1 ? a.tensor : b.tensor;
				if (k != 1 && k != 2 && k != 3 && k != 9)
					continue;
				REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_EWSUM_FORWARD(), ccv_nnc_no_hint, 0, sum, k, TENSOR_LIST(c.tensor), 0), CCV_NNC_EXEC_SUCCESS, "sum of %d", k);
				_download(c, cv, count);
				for (x = 0; x < count; x++)
				{
					float expected = av[x];
					int y;
					for (y = 1; y < k; y++)
						expected += bv[x];
					expected = _round_to(expected, datatype);
					REQUIRE(_is_same(cv[x], expected, 2 * _tolerance(datatype)), "sum of %d, %g and %g in %s on GPU %d is %g and not %g", k, av[x], bv[x], parity_datatype_name(datatype), i, cv[x], expected);
				}
			}
			parity_tensor_free(a);
			parity_tensor_free(b);
			parity_tensor_free(c);
		}
}

TEST_CASE("empty outputs are skipped, and what cannot be computed is refused")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 8), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 1), 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 4, 8), 0);
	ccv_nnc_tensor_t* const empty = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 0, 8), 0);
	// A skipped block has tensors without any dimension, and doesn't care about their data types.
	ccv_nnc_tensor_t none = { .info = GPU_TENSOR_NHWC(000, 16F, 0) };
	ccv_nnc_tensor_t none_output = { .info = GPU_TENSOR_NHWC(000, 32F, 0) };
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_EWSUM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(&none, &none), TENSOR_LIST(&none_output), 0), CCV_NNC_EXEC_SUCCESS, "nothing to sum");
	int i;
	for (i = 0; i < OP_COUNT; i++)
	{
		REQUIRE_EQ(_exec(i, &none, &none, &none_output, 0), CCV_NNC_EXEC_SUCCESS, "nothing to do for %s", op_names[i]);
		REQUIRE_EQ(_exec(i, empty, empty, empty, 0), CCV_NNC_EXEC_SUCCESS, "nothing to do for %s", op_names[i]);
		REQUIRE(_exec(i, a, a, b, 0) != CCV_NNC_EXEC_SUCCESS, "the output of %s is smaller", op_names[i]);
	}
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_EWSUM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(empty, empty, empty), TENSOR_LIST(empty), 0), CCV_NNC_EXEC_SUCCESS, "nothing to sum");
	REQUIRE(ccv_nnc_cmd_exec(CMD_EWSUM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a, a), TENSOR_LIST(b), 0) != CCV_NNC_EXEC_SUCCESS, "the output is smaller");
	REQUIRE(ccv_nnc_cmd_exec(CMD_EWSUM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a, c), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "two data types");
	REQUIRE(ccv_nnc_cmd_exec(CMD_MIN_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, c), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "two data types");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(empty);
}

#include "case_main.h"
