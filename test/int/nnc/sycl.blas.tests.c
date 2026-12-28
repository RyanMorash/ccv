#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// ADD, MUL, SCALAR_MUL, CMUL and ROTATE_HALF. The rows compare with the CPU implementations. These stop at 4 dimensions and only do
// FP32, hence, the cases after the rows compare with a loop.

TEST_SETUP()
{
	ccv_nnc_init();
}

// MUL without the second input. The CPU implementation needs both.
static int _scalar_mul_reference(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	return ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(op->cmd.info.blas.a[0]), ccv_nnc_no_hint, 0, inputs, 1, outputs, 1, 0);
}

PARITY_CASE("parity add",
	{ .name = "add p q", .cmd = CMD_ADD_FORWARD(0.5, 0.2), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "add broadcast channel", .cmd = CMD_ADD_FORWARD(1, 1), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(1, 1, 1, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "add broadcast both", .cmd = CMD_ADD_FORWARD(1, -1), .input_size = 2, .inputs = { IN(NHWC(2, 1, 33, 64)), IN(NHWC(1, 31, 33, 1)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 64) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "add one tensor", .cmd = CMD_ADD_FORWARD(0.3, 0), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), {} }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 64) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "add NCHW bias", .cmd = CMD_ADD_FORWARD(1, 1), .input_size = 2, .inputs = { IN(NCHW(2, 320, 32, 32)), IN(NCHW(2, 320, 1, 1)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "add NCHW odd", .cmd = CMD_ADD_FORWARD(1, 1), .input_size = 2, .inputs = { IN(NCHW(1, 31, 7, 9)), IN(NCHW(1, 31, 1, 1)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "add RGB", .cmd = CMD_ADD_FORWARD(1, -1), .input_size = 2, .inputs = { IN(NHWC(1, 65, 63, 3)), IN(NHWC(1, 1, 1, 3)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "add scalar", .cmd = CMD_ADD_FORWARD(1, 1), .input_size = 2, .inputs = { IN(NHWC(2, 77, 768)), IN(NHWC(1)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "add to scalar", .cmd = CMD_ADD_FORWARD(0.5, 3), .input_size = 2, .inputs = { IN(NHWC(1)), IN(NHWC(2, 77, 768)) }, .output_size = 1, .outputs = { NHWC(2, 77, 768) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "add fewer dimensions", .cmd = CMD_ADD_FORWARD(-1, 1), .input_size = 2, .inputs = { IN(NHWC(128)), IN(NHWC(2, 77, 128)) }, .output_size = 1, .outputs = { NHWC(2, 77, 128) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "add mask", .cmd = CMD_ADD_FORWARD(1, 1), .input_size = 2, .inputs = { IN(NHWC(2, 12, 77, 77)), IN(NHWC(1, 1, 77, 77)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "add odd count", .cmd = CMD_ADD_FORWARD(1, 1), .input_size = 2, .inputs = { IN(NHWC(1021)), IN(NHWC(1021)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "add one element", .cmd = CMD_ADD_FORWARD(1, 1), .input_size = 2, .inputs = { IN(NHWC(1)), IN(NHWC(1)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE })

PARITY_CASE("parity mul",
	{ .name = "mul", .cmd = CMD_MUL_FORWARD(0.7), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "mul broadcast token", .cmd = CMD_MUL_FORWARD(1), .input_size = 2, .inputs = { IN(NHWC(2, 77, 64)), IN(NHWC(2, 1, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "mul broadcast odd", .cmd = CMD_MUL_FORWARD(1), .input_size = 2, .inputs = { IN(NHWC(3, 5, 7)), IN(NHWC(3, 1, 1)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "mul adaLN", .cmd = CMD_MUL_FORWARD(1), .input_size = 2, .inputs = { IN(NHWC(1, 1024, 768)), IN(NHWC(1, 1, 768)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "mul broadcast both", .cmd = CMD_MUL_FORWARD(1.5), .input_size = 2, .inputs = { IN(NHWC(2, 1, 33, 64)), IN(NHWC(1, 31, 33, 1)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 64) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "mul broadcast innermost", .cmd = CMD_MUL_FORWARD(1), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 1)), IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 64) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "mul one tensor", .cmd = CMD_MUL_FORWARD(0.3), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 64)), {} }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 64) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE, .reference = _scalar_mul_reference })

PARITY_CASE("parity scalar mul",
	{ .name = "scalar mul", .cmd = CMD_SCALAR_MUL_FORWARD(0.18215), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "scalar mul odd", .cmd = CMD_SCALAR_MUL_FORWARD(-3), .input_size = 1, .inputs = { IN(NHWC(1021)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE })

PARITY_CASE("parity cmul",
	{ .name = "cmul", .cmd = CMD_CMUL_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(2, 128, 8, 64)), IN(NHWC(2, 128, 8, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "cmul broadcast head", .cmd = CMD_CMUL_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(2, 128, 8, 64)), IN(NHWC(1, 128, 1, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "cmul rotary", .cmd = CMD_CMUL_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(1, 333, 24, 128)), IN(NHWC(1, 333, 1, 128), -1, 1) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "cmul broadcast left", .cmd = CMD_CMUL_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(1, 31, 1, 56)), IN(NHWC(2, 31, 5, 56)) }, .output_size = 1, .outputs = { NHWC(2, 31, 5, 56) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "cmul one pair", .cmd = CMD_CMUL_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(3, 5, 7, 2)), IN(NHWC(3, 1, 7, 2)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "cmul odd pairs", .cmd = CMD_CMUL_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(3, 5, 9, 66)), IN(NHWC(1, 5, 1, 66)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "cmul odd pairs without broadcast", .cmd = CMD_CMUL_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(3, 5, 9, 66)), IN(NHWC(3, 5, 9, 66)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "cmul conjugate", .cmd = ccv_nnc_cmd(CCV_NNC_CMUL_FORWARD, 0, ((ccv_nnc_cmd_param_t){ .size = { .dim = { 1, 1, 1 } }, .cmul = { .conjugate = 1 } }), 0), .input_size = 2, .inputs = { IN(NHWC(2, 33, 8, 64)), IN(NHWC(1, 33, 1, 64)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "cmul conjugate odd pairs", .cmd = ccv_nnc_cmd(CCV_NNC_CMUL_FORWARD, 0, ((ccv_nnc_cmd_param_t){ .size = { .dim = { 1, 1, 1 } }, .cmul = { .conjugate = 1 } }), 0), .input_size = 2, .inputs = { IN(NHWC(2, 33, 8, 6)), IN(NHWC(1, 33, 1, 6)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS })

PARITY_CASE("parity rotate half",
	{ .name = "rotate half", .cmd = CMD_ROTATE_HALF_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(7, 5, 9, 128)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "rotate odd half", .cmd = CMD_ROTATE_HALF_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(7, 5, 9, 6)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "rotate half of one", .cmd = CMD_ROTATE_HALF_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(33, 2)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "rotate half of one row", .cmd = CMD_ROTATE_HALF_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(1032)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE })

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

// MARK - Random Shapes

enum {
	OP_ADD,
	OP_MUL,
	OP_SCALAR_MUL,
	OP_CMUL,
	OP_CMUL_CONJUGATE,
	OP_ROTATE_HALF,
	OP_COUNT
};

static const char* const op_names[] = { "add", "mul", "scalar mul", "cmul", "cmul conjugate", "rotate half" };

// One element of the output. x is the last index, and a and b point to the first element of this row.
static float _expected(const int op, const float p, const float q, const float* const a, const size_t a_stride, const float* const b, const size_t b_stride, const int x, const int dim)
{
	const int pair = x & ~1;
	const float sign = op == OP_CMUL_CONJUGATE ? -1 : 1;
	switch (op)
	{
		case OP_ADD:
			return p * a[x * a_stride] + q * b[x * b_stride];
		case OP_MUL:
			return p * a[x * a_stride] * b[x * b_stride];
		case OP_SCALAR_MUL:
			return p * a[x * a_stride];
		case OP_CMUL:
		case OP_CMUL_CONJUGATE:
			return x == pair ? a[pair] * b[pair] - sign * a[pair + 1] * b[pair + 1] : sign * a[pair] * b[pair + 1] + a[pair + 1] * b[pair];
	}
	return a[x < dim / 2 ? x + dim / 2 : x - dim / 2];
}

// Up to 6 dimensions, each of them can broadcast on either side. Each tensor can be a view, have fewer dimensions, and another
// data type, and the output can be the memory of an input.
static int _random_failures(const int device_id, const int trials, const uint32_t seed)
{
	static const int sizes[] = { 1, 2, 3, 4, 5, 8, 12, 17 };
	static const int even_sizes[] = { 2, 4, 6, 8, 10, 16, 34, 64 };
	static const float scales[] = { 1, -1, 0.5, 0.3, 0 };
	ccv_nnc_stream_context_t* const stream_context = _stream_new(device_id);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	int trial, failures = 0;
	int i, j;
	for (trial = 0; trial < trials; trial++)
	{
		const int op = _random_int(&dsfmt, 0, OP_COUNT - 1);
		const int input_size = op == OP_SCALAR_MUL || op == OP_ROTATE_HALF ? 1 : 2;
		const int is_paired = op == OP_CMUL || op == OP_CMUL_CONJUGATE || op == OP_ROTATE_HALF;
		const int nd = _random_int(&dsfmt, 1, 6);
		int dim[2][CCV_NNC_MAX_DIM_ALLOC] = {};
		int cdim[CCV_NNC_MAX_DIM_ALLOC] = {};
		size_t count = 1;
		for (i = nd - 1; i >= 0; i--)
		{
			int size = i == nd - 1 && is_paired ? even_sizes[_random_int(&dsfmt, 0, 7)] : sizes[_random_int(&dsfmt, 0, 7)];
			if (count * size > 20000)
				size = 1;
			cdim[i] = 1;
			for (j = 0; j < input_size; j++)
			{
				dim[j][i] = input_size == 2 && !(i == nd - 1 && is_paired) && _random_int(&dsfmt, 0, 3) == 0 ? 1 : size;
				cdim[i] = ccv_max(cdim[i], dim[j][i]);
			}
			count *= cdim[i];
		}
		const int datatype = float_datatypes[_random_int(&dsfmt, 0, 2)];
		const int is_mixed = op != OP_ROTATE_HALF && _random_int(&dsfmt, 0, 3) == 0;
		ccv_nnc_tensor_param_t params[2];
		parity_tensor_t inputs[2] = {};
		ccv_nnc_tensor_t* input_tensors[2] = {};
		float* values[2] = {};
		for (j = 0; j < input_size; j++)
		{
			int first = 0;
			while (input_size == 2 && first < nd - 1 && dim[j][first] == 1 && _random_int(&dsfmt, 0, 1))
				++first;
			params[j] = _params(is_mixed ? float_datatypes[_random_int(&dsfmt, 0, 2)] : datatype, nd - first, dim[j] + first);
			const size_t input_count = ccv_nnc_tensor_count(params[j]);
			inputs[j] = parity_tensor_new(params[j], _random_int(&dsfmt, 0, 1), device_id);
			values[j] = (float*)ccmalloc(sizeof(float) * input_count);
			size_t k;
			for (k = 0; k < input_count; k++)
				values[j][k] = parity_random(&dsfmt, 0, 0, 1);
			_upload(inputs[j], values[j], input_count);
			input_tensors[j] = inputs[j].tensor;
		}
		const ccv_nnc_tensor_param_t cparams = _params(datatype, nd, cdim);
		int inplace = -1;
		for (j = 0; j < input_size; j++)
			if (memcmp(params[j].dim, cparams.dim, sizeof(cparams.dim)) == 0 && params[j].datatype == datatype && _random_int(&dsfmt, 0, 3) == 0)
				inplace = j;
		const parity_tensor_t output = inplace >= 0 ? inputs[inplace] : parity_tensor_new(cparams, _random_int(&dsfmt, 0, 1), device_id);
		if (inplace < 0)
			parity_tensor_upload(output);
		const float p = scales[_random_int(&dsfmt, 0, 4)];
		const float q = scales[_random_int(&dsfmt, 0, 4)];
		ccv_nnc_cmd_t cmd = op == OP_ADD ? CMD_ADD_FORWARD(p, q) : (op == OP_MUL ? CMD_MUL_FORWARD(p) : (op == OP_SCALAR_MUL ? CMD_SCALAR_MUL_FORWARD(p) : (op == OP_ROTATE_HALF ? CMD_ROTATE_HALF_FORWARD() : CMD_CMUL_FORWARD())));
		if (op == OP_CMUL_CONJUGATE)
			cmd.info.cmul.conjugate = 1;
		cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
		ccv_nnc_stream_context_t* const stream = _random_int(&dsfmt, 0, 1) ? stream_context : 0;
		const int status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, input_tensors, input_size, TENSOR_LIST(output.tensor), stream);
		if (stream)
			ccv_nnc_stream_context_wait(stream);
		float* const c = (float*)ccmalloc(sizeof(float) * count);
		_download(output, c, count);
		size_t stride[2][CCV_NNC_MAX_DIM_ALLOC] = {};
		for (j = 0; j < input_size; j++)
			_broadcast_stride(params[j], nd, stride[j]);
		int index[CCV_NNC_MAX_DIM_ALLOC] = {};
		size_t k, wrong = 0;
		for (k = 0; k < count; k++)
		{
			size_t offset[2] = {};
			for (j = 0; j < input_size; j++)
				for (i = 0; i < nd - 1; i++)
					offset[j] += index[i] * stride[j][i];
			const float expected = _round_to(_expected(op, p, q, values[0] + offset[0], stride[0][nd - 1], input_size == 2 ? values[1] + offset[1] : 0, stride[1][nd - 1], index[nd - 1], cdim[nd - 1]), datatype);
			wrong += !_is_same(c[k], expected, op == OP_ROTATE_HALF ? 0 : _tolerance(datatype));
			for (i = nd - 1; i >= 0 && ++index[i] == cdim[i]; i--)
				index[i] = 0;
		}
		const long damage = parity_tensor_damage(output);
		if (status != CCV_NNC_EXEC_SUCCESS || wrong > 0 || damage > 0)
		{
			printf("\n\tfailed: trial %d, %s, status %d, %ld of %ld wrong, %ld bytes out of bounds, in place %d, on GPU %d%s", trial, op_names[op], status, (long)wrong, (long)count, damage, inplace, device_id, stream ? "" : ", no stream");
			for (j = 0; j < input_size; j++)
			{
				printf(", input %d %s%s [", j, parity_datatype_name(params[j].datatype), inputs[j].is_view ? " view" : "");
				for (i = 0; i < ccv_nnc_tensor_nd(params[j].dim); i++)
					printf(i ? ", %d" : "%d", params[j].dim[i]);
				printf("]");
			}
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

TEST_CASE("random shapes, broadcasts, views and data types are the same as a loop")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const char* const seed = getenv("PARITY_SEED");
	int i;
	for (i = 0; i < DEVICE_COUNT; i++)
		REQUIRE_EQ(_random_failures(i, 600, (seed ? atoi(seed) : 1) + i), 0, "on GPU %d", i);
}

// MARK - NaN and Inf

TEST_CASE("NaN and Inf propagate")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	// The first 64 are every pair of these, and then there are 3 more, which is a tail for a vectorized kernel.
	const float special[] = { NAN, INFINITY, -INFINITY, 0, -0.f, 1, -2.5, 60000 };
	enum { count = 67 };
	const ccv_nnc_tensor_param_t dense = CPU_TENSOR_NHWC(32F, count);
	int i, j, k, x;
	for (i = 0; i < DEVICE_COUNT; i++)
		for (j = 0; j < 3; j++)
			for (k = OP_ADD; k <= OP_CMUL_CONJUGATE; k++)
			{
				const int datatype = float_datatypes[j];
				const int is_paired = k == OP_CMUL || k == OP_CMUL_CONJUGATE;
				const int size = is_paired ? count - 1 : count;
				ccv_nnc_tensor_param_t params = dense;
				params.datatype = datatype;
				params.dim[0] = size;
				const parity_tensor_t a = parity_tensor_new(params, 0, i);
				const parity_tensor_t b = parity_tensor_new(params, 0, i);
				const parity_tensor_t c = parity_tensor_new(params, 0, i);
				float av[count], bv[count], cv[count];
				for (x = 0; x < size; x++)
				{
					av[x] = special[(x / 8) % 8];
					bv[x] = is_paired ? special[(x * 5 + x / 8) % 7] : special[x % 8];
				}
				_upload(a, av, size);
				_upload(b, bv, size);
				ccv_nnc_cmd_t cmd = k == OP_ADD ? CMD_ADD_FORWARD(1, 1) : (k == OP_MUL ? CMD_MUL_FORWARD(1) : (k == OP_SCALAR_MUL ? CMD_SCALAR_MUL_FORWARD(2) : CMD_CMUL_FORWARD()));
				if (k == OP_CMUL_CONJUGATE)
					cmd.info.cmul.conjugate = 1;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, (ccv_nnc_tensor_t*[]){ a.tensor, b.tensor }, k == OP_SCALAR_MUL ? 1 : 2, TENSOR_LIST(c.tensor), 0), CCV_NNC_EXEC_SUCCESS, "%s", op_names[k]);
				_download(c, cv, size);
				for (x = 0; x < size; x++)
				{
					const float expected = _round_to(_expected(k, k == OP_SCALAR_MUL ? 2 : 1, 1, av, 1, bv, 1, x, size), datatype);
					REQUIRE(_is_same(cv[x], expected, _tolerance(datatype)), "%s in %s on GPU %d, element %d is %g and not %g", op_names[k], parity_datatype_name(datatype), i, x, cv[x], expected);
				}
				parity_tensor_free(a);
				parity_tensor_free(b);
				parity_tensor_free(c);
			}
}

// MARK - Direction

// A kernel that finds its input in the L3 cache starts at the end of it, because that is where the last one stopped (ccv_nnc_sycl_walk_back). Only
// tensors from 1 MB on are worth that, all others here are smaller. The same command twice into two outputs goes in either direction once.
TEST_CASE("large tensors are the same from the first to the last element as the other way around")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const ccv_nnc_tensor_param_t whole = CPU_TENSOR_NHWC(32F, 3, 259, 1284), odd = CPU_TENSOR_NHWC(32F, 3, 259, 1285), heads = CPU_TENSOR_NHWC(32F, 3, 259, 10, 128);
	const struct {
		const char* name;
		ccv_nnc_cmd_t cmd;
		int input_size;
		ccv_nnc_tensor_param_t inputs[3];
	} ops[] = {
		{ "add", CMD_ADD_FORWARD(1, 0.5), 2, { whole, whole } },
		{ "add with a tail", CMD_ADD_FORWARD(1, 1), 2, { odd, odd } },
		{ "add bias", CMD_ADD_FORWARD(1, 1), 2, { whole, CPU_TENSOR_NHWC(32F, 1, 1, 1284) } },
		{ "add odd bias", CMD_ADD_FORWARD(1, 1), 2, { odd, CPU_TENSOR_NHWC(32F, 1, 1, 1285) } },
		{ "mul", CMD_MUL_FORWARD(1), 2, { odd, odd } },
		{ "mul by token", CMD_MUL_FORWARD(1), 2, { whole, CPU_TENSOR_NHWC(32F, 3, 259, 1) } },
		{ "scalar mul", CMD_SCALAR_MUL_FORWARD(0.3), 1, { odd } },
		{ "cmul", CMD_CMUL_FORWARD(), 2, { heads, CPU_TENSOR_NHWC(32F, 1, 259, 1, 128) } },
		{ "gelu", CMD_GELU_FORWARD(0), 1, { odd } },
		{ "swish", CMD_SWISH_FORWARD(1), 1, { odd } },
		{ "swish mul", CMD_SWISH_MUL_FORWARD(1, 1), 2, { odd, odd } },
		{ "layer norm", CMD_LAYER_NORM_FORWARD(1e-5, 1, 2), 3, { whole, CPU_TENSOR_NHWC(32F, 1, 1, 1284), CPU_TENSOR_NHWC(32F, 1, 1, 1284) } },
		{ "layer norm without scale and bias", CMD_LAYER_NORM_FORWARD(1e-5, 0, 2), 1, { whole } },
		{ "rmsnorm", CMD_RMSNORM_FORWARD(1e-6, 1, 2), 2, { whole, CPU_TENSOR_NHWC(32F, 1, 1, 1284) } },
		{ "rmsnorm of heads", CMD_RMSNORM_FORWARD(1e-6, 1, 3), 2, { heads, CPU_TENSOR_NHWC(32F, 1, 1, 1, 128) } },
	};
	const size_t most = ccv_nnc_tensor_count(odd);
	float* const values = (float*)ccmalloc(sizeof(float) * (most * 4 + 1));
	float* const random = values + most, * const results[] = { values + most * 2, values + most * 3 };
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	int i, j, k, n, views;
	size_t x;
	for (x = 0; x < most; x++)
		random[x] = dsfmt_genrand_open_close(&dsfmt) * 4 - 2;
	for (i = 0; i < DEVICE_COUNT; i++)
		for (j = 0; j < 3; j++)
			for (views = 0; views < 2; views++)
				for (k = 0; k < sizeof(ops) / sizeof(ops[0]); k++)
				{
					parity_tensor_t inputs[3] = {};
					ccv_nnc_tensor_t* input_tensors[3] = {};
					for (n = 0; n < ops[k].input_size; n++)
					{
						ccv_nnc_tensor_param_t params = ops[k].inputs[n];
						params.datatype = float_datatypes[j];
						inputs[n] = parity_tensor_new(params, views, i);
						input_tensors[n] = inputs[n].tensor;
						const size_t count = ccv_nnc_tensor_count(params);
						memcpy(values, random + (most - count) / (n + 1), sizeof(float) * count);
						_upload(inputs[n], values, count);
					}
					ccv_nnc_tensor_param_t params = ops[k].inputs[0];
					params.datatype = float_datatypes[j];
					const size_t count = ccv_nnc_tensor_count(params);
					for (n = 0; n < 2; n++)
					{
						const parity_tensor_t output = parity_tensor_new(params, views, i);
						for (x = 0; x < count; x++)
							values[x] = 100 + n; // An element that is left out has a different value in both.
						_upload(output, values, count);
						REQUIRE_EQ(ccv_nnc_cmd_exec(ops[k].cmd, ccv_nnc_no_hint, 0, input_tensors, ops[k].input_size, TENSOR_LIST(output.tensor), 0), CCV_NNC_EXEC_SUCCESS, "%s", ops[k].name);
						_download(output, results[n], count);
						parity_tensor_free(output);
					}
					for (x = 0; x < count && memcmp(results[0] + x, results[1] + x, sizeof(float)) == 0; x++)
						;
					REQUIRE(x == count, "%s in %s on GPU %d, views %d: element %d is %g and then %g", ops[k].name, parity_datatype_name(float_datatypes[j]), i, views, (int)x, results[0][x], results[1][x]);
					for (n = 0; n < ops[k].input_size; n++)
						parity_tensor_free(inputs[n]);
				}
	ccfree(values);
}

// MARK - The Rest of the Contract

TEST_CASE("scalar mul of 32S rounds towards zero")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	enum { rows = 7, cols = 13, count = rows * cols };
	int i, x, views;
	for (i = 0; i < DEVICE_COUNT; i++)
		for (views = 0; views < 2; views++)
		{
			const parity_tensor_t a = parity_tensor_new(CPU_TENSOR_NHWC(32S, rows, cols), views, i);
			const parity_tensor_t b = parity_tensor_new(CPU_TENSOR_NHWC(32S, rows, cols), views, i);
			int av[count], bv[count];
			for (x = 0; x < count; x++)
				av[x] = (x - count / 2) * 1237;
			parity_tensor_copy(a, a.host->data.u8, (uint8_t*)av, 1);
			parity_tensor_upload(a);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(0.3), ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor), TENSOR_LIST(b.tensor), 0), CCV_NNC_EXEC_SUCCESS, "on GPU %d", i);
			parity_tensor_download(b);
			parity_tensor_copy(b, b.host->data.u8, (uint8_t*)bv, 0);
			for (x = 0; x < count; x++)
				REQUIRE_EQ(bv[x], (int)(0.3f * (float)av[x]), "element %d on GPU %d", x, i);
			parity_tensor_free(a);
			parity_tensor_free(b);
		}
}

TEST_CASE("empty outputs are skipped, and what cannot be computed is refused")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 8), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 1), 0);
	ccv_nnc_tensor_t* const odd = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 7), 0);
	ccv_nnc_tensor_t* const odd_output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 7), 0);
	ccv_nnc_tensor_t* const empty = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 0, 8), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(empty, a), TENSOR_LIST(empty), 0), CCV_NNC_EXEC_SUCCESS, "nothing to add");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, empty), TENSOR_LIST(empty), 0), CCV_NNC_EXEC_SUCCESS, "nothing to multiply");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(empty), TENSOR_LIST(empty), 0), CCV_NNC_EXEC_SUCCESS, "nothing to scale");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_CMUL_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(empty, a), TENSOR_LIST(empty), 0), CCV_NNC_EXEC_SUCCESS, "nothing to multiply");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_ROTATE_HALF_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(empty), TENSOR_LIST(empty), 0), CCV_NNC_EXEC_SUCCESS, "nothing to rotate");
	// A skipped block has tensors without any dimension, and doesn't care about their data types.
	ccv_nnc_tensor_t none = { .info = GPU_TENSOR_NHWC(000, 16F, 0) };
	ccv_nnc_tensor_t none_output = { .info = GPU_TENSOR_NHWC(000, 32F, 0) };
	const ccv_nnc_cmd_t cmds[] = { CMD_ADD_FORWARD(1, 1), CMD_MUL_FORWARD(1), CMD_CMUL_FORWARD(), CMD_SCALAR_MUL_FORWARD(1), CMD_ROTATE_HALF_FORWARD() };
	int i;
	for (i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++)
		REQUIRE_EQ(ccv_nnc_cmd_exec(cmds[i], ccv_nnc_no_hint, 0, (ccv_nnc_tensor_t*[]){ &none, &none }, i < 3 ? 2 : 1, TENSOR_LIST(&none_output), 0), CCV_NNC_EXEC_SUCCESS, "nothing to do for command %d", i);
	REQUIRE(ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a), TENSOR_LIST(b), 0) != CCV_NNC_EXEC_SUCCESS, "the output is smaller");
	REQUIRE(ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, empty), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "one input is empty");
	REQUIRE(ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, odd), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "the shapes don't match");
	REQUIRE(ccv_nnc_cmd_exec(CMD_CMUL_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(odd, odd), TENSOR_LIST(odd_output), 0) != CCV_NNC_EXEC_SUCCESS, "half a complex number");
	REQUIRE(ccv_nnc_cmd_exec(CMD_CMUL_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, b), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "a real number is not a complex one");
	REQUIRE(ccv_nnc_cmd_exec(CMD_ROTATE_HALF_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(odd), TENSOR_LIST(odd_output), 0) != CCV_NNC_EXEC_SUCCESS, "half of an odd size");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(odd);
	ccv_nnc_tensor_free(odd_output);
	ccv_nnc_tensor_free(empty);
}

#include "case_main.h"
