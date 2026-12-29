#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/gpu/ccv_nnc_compat.h>
#include <pthread.h>
#include <unistd.h>
#include "nnc_parity.h"

// GEMM and SEGMENTED_GEMM.

TEST_SETUP()
{
	ccv_nnc_init();
}

PARITY_CASE("parity gemm",
	{ .name = "a * w^T + bias", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(256, 320)), IN(NHWC(640, 320), .std = 0.05), IN(NHWC(640)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "a * w", .cmd = CMD_GEMM_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(77, 768)), IN(NHWC(768, 320), .std = 0.03) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "a^T * w", .cmd = CMD_GEMM_FORWARD(TRANSPOSE(0, 1), NO_TRANSPOSE), .input_size = 2, .inputs = { IN(NHWC(96, 33)), IN(NHWC(96, 64), .std = 0.1) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "batched a * w^T + bias", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(2, 77, 128)), IN(NHWC(256, 128), .std = 0.1), IN(NHWC(256)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "batched a * b", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, NO_TRANSPOSE), .input_size = 2, .inputs = { IN(NHWC(4, 64, 96)), IN(NHWC(4, 96, 33), .std = 0.1) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "one row", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 1280)), IN(NHWC(320, 1280), .std = 0.03), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "a^T * w^T", .cmd = CMD_GEMM_FORWARD(TRANSPOSE(0, 1), TRANSPOSE(0, 1)), .input_size = 2, .inputs = { IN(NHWC(65, 31)), IN(NHWC(127, 65), .std = 0.1) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "one element", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 1)), IN(NHWC(1, 1)), IN(NHWC(1)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "one column", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(129, 48)), IN(NHWC(1, 48), .std = 0.1), IN(NHWC(1)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "k is 1", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), .input_size = 2, .inputs = { IN(NHWC(2, 63, 1)), IN(NHWC(2, 17, 1)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "diffusion transformer", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 333, 3072)), IN(NHWC(320, 3072), .std = 0.02), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM },
	{ .name = "attention score", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(2, 3)), .input_size = 2, .inputs = { IN(NHWC(2, 8, 77, 40)), IN(NHWC(2, 8, 77, 40), .std = 0.2) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "attention score with shared keys", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(2, 3)), .input_size = 2, .inputs = { IN(NHWC(3, 6, 33, 64)), IN(NHWC(3, 1, 45, 64), .std = 0.1) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "attention score of an image", .cmd = CMD_GEMM_FORWARD(TRANSPOSE(1, 2), NO_TRANSPOSE), .input_size = 2, .inputs = { IN(NHWC(1, 512, 400)), IN(NHWC(1, 512, 400), .std = 0.05) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "batched a^T * w^T + bias", .cmd = CMD_GEMM_FORWARD(TRANSPOSE(1, 2), TRANSPOSE(1, 2)), .input_size = 3, .inputs = { IN(NHWC(3, 64, 33)), IN(NHWC(3, 47, 64), .std = 0.1), IN(NHWC(47)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

// The CPU reference gets row-wise int8 weights from ccv_nnc_dequantize_8i_rowwise, which truncates to FP16 and BF16. All weights are
// too small by a third of an epsilon on average, hence .k = 2. What is not a reference problem is checked against the exact values,
// see "gemm with row-wise int8 weights doesn't round the weights".
PARITY_CASE("parity gemm with quantized weights",
	{ .name = "4-bit palette", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(77, 256)), IN(NHWC(320, 256), .std = 0.05, .qx = 4), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "5-bit palette", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(77, 256)), IN(NHWC(320, 256), .std = 0.05, .qx = 5), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "7-bit palette", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(77, 256)), IN(NHWC(320, 256), .std = 0.05, .qx = 7), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "6-bit palette, not transposed", .cmd = CMD_GEMM_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(33, 256)), IN(NHWC(256, 64), .std = 0.05, .qx = 6) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "row-wise int8, not transposed", .cmd = CMD_GEMM_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(33, 256)), IN(NHWC(256, 64), .std = 0.05, .qx = PARITY_8I_ROWWISE) }, .output_size = 1, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "row-wise int8, odd sizes", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 2, .inputs = { IN(NHWC(3, 5, 65)), IN(NHWC(33, 65), .std = 0.1, .qx = PARITY_8I_ROWWISE) }, .output_size = 1, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "6-bit palette", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(77, 256)), IN(NHWC(320, 256), .std = 0.05, .qx = 6), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "8-bit palette", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(77, 256)), IN(NHWC(320, 256), .std = 0.05, .qx = 8), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "row-wise int8", .cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), .input_size = 3, .inputs = { IN(NHWC(77, 256)), IN(NHWC(320, 256), .std = 0.05, .qx = PARITY_8I_ROWWISE), IN(NHWC(320)) }, .output_size = 1, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity segmented gemm",
	{ .name = "segmented gemm", .cmd = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), .input_size = 4, .inputs = { IN(NHWC(80, 128)), IN(CPU_TENSOR_NHWC(32S, 4), .values = (int[]){ 2, 0, 1, 0 }), IN(CPU_TENSOR_NHWC(32S, 4), .values = (int[]){ 11, 40, 1, 28 }), IN(NHWC(3, 64, 128), .std = 0.1) }, .output_size = 1, .outputs = { NHWC(80, 64) }, .kind = PARITY_ACCUM },
	{ .name = "segmented gemm with bias", .cmd = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), .input_size = 5, .inputs = { IN(NHWC(80, 128)), IN(CPU_TENSOR_NHWC(32S, 3), .values = (int[]){ 1, 2, 0 }), IN(CPU_TENSOR_NHWC(32S, 3), .values = (int[]){ 33, 0, 47 }), IN(NHWC(3, 64, 128), .std = 0.1), IN(NHWC(3, 64)) }, .output_size = 1, .outputs = { NHWC(80, 64) }, .kind = PARITY_ACCUM },
	{ .name = "segmented gemm with row-wise int8 weights", .cmd = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), .input_size = 4, .inputs = { IN(NHWC(80, 129)), IN(CPU_TENSOR_NHWC(32S, 3), .values = (int[]){ 2, 0, 1 }), IN(CPU_TENSOR_NHWC(32S, 3), .values = (int[]){ 33, 1, 46 }), IN(NHWC(3, 65, 129), .std = 0.1, .qx = PARITY_8I_ROWWISE) }, .output_size = 1, .outputs = { NHWC(80, 65) }, .kind = PARITY_ACCUM, .k = 2 },
	{ .name = "segmented gemm with 6-bit palette", .cmd = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), .input_size = 4, .inputs = { IN(NHWC(80, 128)), IN(CPU_TENSOR_NHWC(32S, 2), .values = (int[]){ 2, 0 }), IN(CPU_TENSOR_NHWC(32S, 2), .values = (int[]){ 17, 63 }), IN(NHWC(3, 64, 128), .std = 0.1, .qx = 6) }, .output_size = 1, .outputs = { NHWC(80, 64) }, .kind = PARITY_ACCUM })

// MARK - What the parity rows cannot express

static ccv_nnc_tensor_param_t _gpu_params(ccv_nnc_tensor_param_t params, const int device_id)
{
	params.type = CCV_TENSOR_GPU_MEMORY;
	CCV_TENSOR_SET_DEVICE_ID(params.type, device_id);
	return params;
}

static ccv_nnc_tensor_t* _to_gpu(ccv_nnc_tensor_t* const cpu, const int device_id)
{
	ccv_nnc_tensor_t* const gpu = ccv_nnc_tensor_new(0, _gpu_params(cpu->info, device_id), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(cpu), TENSOR_LIST(gpu), 0);
	return gpu;
}

static float* _values(const ccv_nnc_tensor_t* const cpu)
{
	const size_t count = ccv_nnc_tensor_count(cpu->info);
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	parity_to_float(cpu->data.u8, values, count, cpu->info.datatype);
	return values;
}

static float* _values_from_gpu(ccv_nnc_tensor_t* const gpu)
{
	ccv_nnc_tensor_param_t params = gpu->info;
	params.type = CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* const cpu = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu), TENSOR_LIST(cpu), 0);
	float* const values = _values(cpu);
	ccv_nnc_tensor_free(cpu);
	return values;
}

static ccv_nnc_tensor_t* _random_tensor(dsfmt_t* const dsfmt, ccv_nnc_tensor_param_t params, const int datatype, const float scale)
{
	params.datatype = datatype;
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, params, 0);
	const size_t count = ccv_nnc_tensor_count(params);
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	size_t i;
	for (i = 0; i < count; i++)
		values[i] = (dsfmt_genrand_open_close(dsfmt) * 2 - 1) * scale;
	parity_from_float(values, tensor->data.u8, count, datatype);
	ccfree(values);
	return tensor;
}

enum {
	DENSE = 0,
	ROWWISE = -1, // Everything above 0 is a format of row-wise-x.
};

// Quantizes a matrix row by row. values gets the codes times the scales, without rounding that to the data type.
static ccv_nnc_tensor_t* _quantize(const ccv_nnc_tensor_t* const w, const int format, float* const values)
{
	const int k = w->info.dim[ccv_nnc_tensor_nd(w->info.dim) - 1];
	const size_t count = ccv_nnc_tensor_count(w->info);
	const size_t n = count / k;
	const int datatype = w->info.datatype;
	ccv_nnc_tensor_t* const q = ccv_nnc_tensor_new(0, format == ROWWISE ? ccv_nnc_tensor_8i_rowwise(w->info) : ccv_nnc_tensor_8i_rowwise_x(w->info, format), 0);
	const size_t size = ccv_nnc_tensor_data_size_without_padding(q->info);
	const size_t scale_offset = size - n * CCV_GET_DATA_TYPE_SIZE(datatype);
	float* const scales = (float*)ccmalloc(sizeof(float) * n);
	size_t i, written;
	if (format == ROWWISE)
	{
		written = ccv_nnc_quantize_8i_rowwise(w->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, count, k, 0, 0, q->data.u8, size);
		for (i = 0; i < count; i++)
			values[i] = ((const int8_t*)q->data.u8)[i];
	} else {
		written = ccv_nnc_quantize_8i_rowwise_x(w->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, count, k, format, 0, 0, 0, 0, q->data.u8, size);
		// The packed bits don't depend on the data type, with scales of 1 this gives the codes.
		unsigned char* const codes = (unsigned char*)ccmalloc(scale_offset + sizeof(float) * n);
		memcpy(codes, q->data.u8, scale_offset);
		for (i = 0; i < n; i++)
			((float*)(codes + scale_offset))[i] = 1;
		ccv_nnc_dequantize_8i_rowwise_x(codes, CCV_32F, CCV_TENSOR_CPU_MEMORY, scale_offset + sizeof(float) * n, k, format, values, count);
		ccfree(codes);
	}
	assert(written == size);
	(void)written;
	parity_to_float(q->data.u8 + scale_offset, scales, n, datatype);
	for (i = 0; i < count; i++)
		values[i] *= scales[i / k];
	ccfree(scales);
	return q;
}

// Multiplies rows with the rotation of CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, by its definition: the Kronecker product of four 4x4 matrices,
// which are 1 except for -1 on the anti-diagonal, divided by 16.
static void _rotate(float* const row, const int k)
{
	int i, j, x, digit;
	for (i = 0; i < k; i += 256)
	{
		float rotated[256];
		for (j = 0; j < 256; j++)
		{
			double sum = 0;
			for (x = 0; x < 256; x++)
			{
				int is_negative = 0;
				for (digit = 0; digit < 8; digit += 2)
					is_negative ^= ((j >> digit) & 3) + ((x >> digit) & 3) == 3;
				sum += is_negative ? -row[i + x] : row[i + x];
			}
			rotated[j] = sum / 16;
		}
		memcpy(row + i, rotated, sizeof(rotated));
	}
}

// a * w^T + bias against double precision, for some of the rows: the largest difference relative to max(1, |expected|). With
// is_8i, the reference quantizes the activations like the CUDA backend does.
static double _max_rel_diff(const int device_id, const int datatypes[4], const int format, const int use_bias, const int m, const int n, const int k, const int is_8i)
{
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, m, k), datatypes[0], 2);
	ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, n, k), datatypes[1], 0.1);
	ccv_nnc_tensor_t* const bias = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, n), datatypes[2], 1);
	float* const a_values = _values(a);
	float* const w_values = _values(w);
	float* const bias_values = _values(bias);
	ccv_nnc_tensor_t* const q = format == DENSE ? w : _quantize(w, format, w_values);
	ccv_nnc_tensor_t* const ga = _to_gpu(a, device_id);
	ccv_nnc_tensor_t* const gw = _to_gpu(q, device_id);
	ccv_nnc_tensor_t* const gbias = _to_gpu(bias, device_id);
	ccv_nnc_tensor_param_t b_params = _gpu_params(CPU_TENSOR_NHWC(32F, m, n), device_id);
	b_params.datatype = datatypes[3];
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, b_params, 0);
	const int status = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw, use_bias ? gbias : 0), TENSOR_LIST(gb), 0);
	double max_rel = status == CCV_NNC_EXEC_SUCCESS ? 0 : HUGE_VAL;
	float* const b_values = _values_from_gpu(gb);
	const int step = m > 128 ? 97 : 1;
	int i, j, x;
	for (i = 0; i < m; i += step)
	{
		float* const row = a_values + (size_t)i * k;
		if (is_8i)
		{
			if (format > 0 && (format & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256))
				_rotate(row, k);
			float max_value = 0;
			for (x = 0; x < k; x++)
				max_value = ccv_max(max_value, fabsf(row[x]));
			for (x = 0; x < k; x++)
				row[x] = ccv_clamp(rintf(row[x] * (127.f / max_value)), -127, 127) * (max_value / 127.f);
			if (format > 0 && (format & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256))
				_rotate(row, k);
		}
		for (j = 0; j < n; j++)
		{
			double expected = use_bias ? bias_values[j] : 0;
			for (x = 0; x < k; x++)
				expected += (double)row[x] * w_values[(size_t)j * k + x];
			const double diff = fabs(b_values[(size_t)i * n + j] - expected) / ccv_max(1, fabs(expected));
			if (!(diff <= max_rel)) // NaN is the largest.
				max_rel = isnan(diff) ? HUGE_VAL : diff;
		}
	}
	ccfree(a_values);
	ccfree(w_values);
	ccfree(bias_values);
	ccfree(b_values);
	if (q != w)
		ccv_nnc_tensor_free(q);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(bias);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gw);
	ccv_nnc_tensor_free(gbias);
	ccv_nnc_tensor_free(gb);
	return max_rel;
}

// The same as the CUDA tests have for the row-wise int8 kernels.
static double _tolerance(const int datatype)
{
	return datatype == CCV_32F ? 1e-4 : (datatype == CCV_16F ? 1e-3 : 5e-3);
}

static const int _datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };

TEST_CASE("gemm with every mix of data types")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int i, d;
	for (d = 0; d < device_count; d++)
		for (i = 0; i < 81; i++)
		{
			const int datatypes[] = { _datatypes[i % 3], _datatypes[i / 3 % 3], _datatypes[i / 9 % 3], _datatypes[i / 27] };
			const double max_rel = _max_rel_diff(d, datatypes, DENSE, 1, 37, 65, 130, 0);
			REQUIRE(max_rel <= _tolerance(datatypes[3]), "GPU %d, mix %d: the largest difference is %g", d, i, max_rel);
		}
}

TEST_CASE("gemm with row-wise int8 weights doesn't round the weights")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	const int formats[] = { ROWWISE, CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_Q3_K, CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K };
	int d, f, i;
	for (d = 0; d < device_count; d++)
		for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
			for (i = 0; i < 9; i++)
			{
				// The scales and the bias have the data type of the weights, it doesn't have to be the one of the activations.
				const int datatypes[] = { _datatypes[i % 3], _datatypes[i / 3], _datatypes[i / 3], _datatypes[i % 3] };
				const double max_rel = _max_rel_diff(d, datatypes, formats[f], i & 1, 37, 130, 512, 0);
				REQUIRE(max_rel <= _tolerance(datatypes[3]), "GPU %d, format %d, mix %d: the largest difference is %g", d, formats[f], i, max_rel);
			}
	for (i = 0; i < 3; i++)
	{
		const int datatypes[] = { _datatypes[i], _datatypes[i], _datatypes[i], _datatypes[i] };
		const double max_rel = _max_rel_diff(0, datatypes, ROWWISE, 0, 37, 1024, 2048, 0);
		REQUIRE(max_rel <= _tolerance(datatypes[3]), "data type %d: the largest difference is %g", i, max_rel);
	}
}

TEST_CASE("large gemm with row-wise int8 weights quantizes the activations like CUDA")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int d, i;
	for (d = 0; d < device_count; d++)
		for (i = 0; i < 4; i++)
		{
			const int datatype = i & 1 ? CCV_16BF : CCV_16F;
			const int datatypes[] = { datatype, datatype, datatype, datatype };
			const double max_rel = _max_rel_diff(d, datatypes, i & 2 ? CCV_NNC_QX_8I_ROWWISE_Q6_K : ROWWISE, 1, 1025, 1537, 1536, 1);
			REQUIRE(max_rel <= _tolerance(datatype), "GPU %d, case %d: the largest difference is %g", d, i, max_rel);
			// One row less doesn't, and neither does FP32.
			const double exact = _max_rel_diff(d, datatypes, i & 2 ? CCV_NNC_QX_8I_ROWWISE_Q6_K : ROWWISE, 1, 1023, 1537, 1536, 0);
			REQUIRE(exact <= _tolerance(datatype), "GPU %d, case %d: the largest difference is %g", d, i, exact);
		}
	const int datatypes[] = { CCV_32F, CCV_32F, CCV_32F, CCV_32F };
	const double max_rel = _max_rel_diff(0, datatypes, ROWWISE, 1, 1025, 1537, 1536, 0);
	REQUIRE(max_rel <= _tolerance(CCV_32F), "the largest difference is %g", max_rel);
	if (getenv("CCV_SYCL_GEMM_INT8_ACTIVATIONS"))
		return;
	// Nor does a projection to fewer channels.
	const int half_datatypes[] = { CCV_16F, CCV_16F, CCV_16F, CCV_16F };
	const double fewer = _max_rel_diff(0, half_datatypes, ROWWISE, 1, 1025, 1536, 1552, 0);
	REQUIRE(fewer <= _tolerance(CCV_16F), "the largest difference is %g", fewer);
}

// Either the rotated activations or the plain weights are rounded to 16 bits. This adds an error as large as the one from rounding the
// output (L2, BF16: 0.0017 for the output alone, 0.0024 with it), but it doesn't get smaller where the output is close to 0.
enum {
	ROTATED = 3
};

TEST_CASE("gemm with rotated weights")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	const int codecs[] = { CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_Q3_K, CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K };
	const int sizes[][3] = { { 37, 130, 512 }, { 1, 65, 256 }, { 3, 1, 1280 }, { 200, 33, 768 } }; // Rows, columns of the output, and of the input.
	int d, f, i, j;
	for (d = 0; d < device_count; d++)
		for (f = 0; f < 5; f++)
			for (i = 0; i < 9; i++)
				for (j = 0; j < 4; j++)
				{
					const int datatypes[] = { _datatypes[i % 3], _datatypes[i / 3], _datatypes[i / 3], _datatypes[i % 3] };
					const double max_rel = _max_rel_diff(d, datatypes, codecs[f] | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, i & 1, sizes[j][0], sizes[j][1], sizes[j][2], 0);
					REQUIRE(max_rel <= ROTATED * _tolerance(datatypes[3]), "GPU %d, codec %d, mix %d, size %d: the largest difference is %g", d, codecs[f], i, j, max_rel);
				}
	// Large ones quantize the activations after the rotation. More blocks than there are sub-groups, and fewer.
	// The last one has fewer columns in the output, that keeps the activations in 16 bits only without the rotation.
	const int large[][3] = { { 1025, 1537, 1536 }, { 1030, 2560, 2560 }, { 1027, 1536, 2048 } };
	const char* const setting = getenv("CCV_SYCL_GEMM_INT8_ACTIVATIONS");
	if (setting && atoi(setting) == 0) // Then, there is no difference to the ones above.
		return;
	for (d = 0; d < device_count; d++)
		for (f = 0; f < 5; f++)
			for (i = 0; i < 2; i++)
				for (j = f == 2 ? 0 : 1; j < 3; j++)
				{
					const int datatype = i ? CCV_16BF : CCV_16F;
					const int datatypes[] = { datatype, datatype, datatype, datatype };
					const double max_rel = _max_rel_diff(d, datatypes, codecs[f] | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, 1, large[j][0], large[j][1], large[j][2], 1);
					// Half of the largest value is exactly between two codes, and the last bit of the rotation decides. One code more or less
					// is as much as rounding a BF16 output is, with and without the rotation.
					REQUIRE(max_rel <= 2 * _tolerance(datatype), "GPU %d, codec %d, data type %d, size %d: the largest difference is %g", d, codecs[f], i, j, max_rel);
				}
}

TEST_CASE("large gemm with rotated weights doesn't depend on where the activations are")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	enum { M = 1030, N = 1536, K = 2048 }; // Fewer columns in the output, these take 8-bit activations too.
	// Contiguous, not aligned, rows with a stride that is not a multiple of 8, and transposed.
	static const struct {
		int offset, pad, transpose;
	} layouts[] = { { 0, 0, 0 }, { 1, 0, 0 }, { 8, 3, 0 }, { 3, 8, 0 }, { 0, 0, 1 }, { 5, 2, 1 } };
	enum { LAYOUTS = sizeof(layouts) / sizeof(layouts[0]) };
	const char* const setting = getenv("CCV_SYCL_GEMM_INT8_ACTIVATIONS");
	const int is_8i = !setting || atoi(setting) != 0;
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int d, i, j, t, x;
	// The first block of every other row, times the rotation, is a single value of 320000. That doesn't fit into FP16, but everything else
	// does: the activations, and the output. With 8-bit activations, the rotation is in FP32.
	float block[256] = { 320000 };
	_rotate(block, 256);
	for (d = 0; d < device_count; d++)
		for (t = 0; t < 2; t++)
		{
			const int datatype = t ? CCV_16BF : CCV_16F;
			dsfmt_t dsfmt;
			dsfmt_init_gen_rand(&dsfmt, 5);
			ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, N, K), datatype, 0.001);
			float* const values = (float*)ccmalloc(sizeof(float) * M * K);
			for (i = 0; i < M * K; i++)
				values[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
			if (is_8i)
				for (i = 0; i < M; i += 2)
					memcpy(values + i * K, block, sizeof(block));
			float* const w_values = _values(w);
			ccv_nnc_tensor_t* const q = _quantize(w, CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, w_values);
			ccfree(w_values);
			ccv_nnc_tensor_t* const gw = _to_gpu(q, d);
			float* first = 0;
			for (i = 0; i < LAYOUTS; i++)
			{
				const int rows = layouts[i].transpose ? K : M, cols = layouts[i].transpose ? M : K;
				const int stride = cols + layouts[i].pad;
				const size_t size = layouts[i].offset + (size_t)rows * stride;
				float* const a_values = (float*)ccmalloc(sizeof(float) * size);
				for (j = 0; j < size; j++)
					a_values[j] = 1e4; // Outside of the view, to be noticed.
				for (j = 0; j < M; j++)
					for (x = 0; x < K; x++)
						a_values[layouts[i].offset + (layouts[i].transpose ? (size_t)x * stride + j : (size_t)j * stride + x)] = values[j * K + x];
				ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, (int)size);
				params.datatype = datatype;
				ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params, 0);
				parity_from_float(a_values, a->data.u8, size, datatype);
				ccfree(a_values);
				ccv_nnc_tensor_t* const ga = _to_gpu(a, d);
				params = ga->info;
				params.dim[0] = rows, params.dim[1] = cols;
				ccv_nnc_tensor_view_t view = ccv_nnc_tensor_view(ga, params, DIM_ALLOC(0, layouts[i].offset), DIM_ALLOC(stride, 1));
				params.dim[0] = M, params.dim[1] = N;
				ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, params, 0);
				ccv_nnc_cmd_t cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1));
				if (layouts[i].transpose)
					cmd.info.blas.transpose_a[1] = 1;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)&view, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "GPU %d, %s, layout %d should succeed", d, parity_datatype_name(datatype), i);
				float* const b_values = _values_from_gpu(gb);
				int nonfinite = 0;
				for (j = 0; j < M * N; j++)
					nonfinite += !isfinite(b_values[j]);
				REQUIRE_EQ(nonfinite, 0, "GPU %d, %s, layout %d: %d values are not finite", d, parity_datatype_name(datatype), i, nonfinite);
				if (first)
					{ REQUIRE(memcmp(first, b_values, sizeof(float) * M * N) == 0, "GPU %d, %s, layout %d should have the same bits as without a view", d, parity_datatype_name(datatype), i); }
				else {
					// The row with the large block, and one without.
					for (j = 0; j < 2; j++)
						for (x = 0; x < 2; x++)
							{ REQUIRE(b_values[j * N + x] != 0, "there should be a result"); }
				}
				if (first)
					ccfree(b_values);
				else
					first = b_values;
				ccv_nnc_tensor_free(a);
				ccv_nnc_tensor_free(ga);
				ccv_nnc_tensor_free(gb);
			}
			ccfree(first);
			ccfree(values);
			ccv_nnc_tensor_free(w);
			ccv_nnc_tensor_free(q);
			ccv_nnc_tensor_free(gw);
		}
}

TEST_CASE("rotation and rotated weights for callers in C")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	enum { M = 9, N = 21, K = 768 };
	int i, t;
	for (t = 0; t < 3; t++)
	{
		const int datatype = _datatypes[t];
		const float tolerance = datatype == CCV_32F ? 1e-5 : (datatype == CCV_16F ? 2e-3 : 2e-2);
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 6);
		ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, M, K), datatype, 1);
		ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, N, K), datatype, 1);
		float* const a_values = _values(a);
		float* const w_values = _values(w);
		ccv_nnc_tensor_t* const q = _quantize(w, CCV_NNC_QX_8I_ROWWISE_Q5_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, w_values);
		// What is stored is W R.
		for (i = 0; i < M; i++)
			_rotate(a_values + i * K, K);
		for (i = 0; i < N; i++)
			_rotate(w_values + i * K, K);
		ccv_nnc_tensor_t* const ga = _to_gpu(a, 0);
		ccv_nnc_tensor_t* const gq = _to_gpu(q, 0);
		ccv_nnc_tensor_t* const ga_rotated = ccv_nnc_tensor_new(0, ga->info, 0);
		ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, _gpu_params(w->info, 0), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(q->info);
		ccv_nnc_compat_dequantize_8i_rowwise_x_fp_hadamard_256(gq->data.u8, datatype, size, K, q->info.reserved, gw->data.u8, N * K, ga->data.u8, M * K, ga_rotated->data.u8, 0);
		float* const rotated = _values_from_gpu(ga_rotated);
		float* const stored = _values_from_gpu(gw);
		for (i = 0; i < M * K; i++)
			REQUIRE_EQ_WITH_TOLERANCE(rotated[i], a_values[i], tolerance, "%s, activation %d", parity_datatype_name(datatype), i);
		for (i = 0; i < N * K; i++)
			REQUIRE_EQ_WITH_TOLERANCE(stored[i], w_values[i], tolerance, "%s, weight %d", parity_datatype_name(datatype), i);
		// Activations are optional, and the rotation works in place.
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(gw), 0);
		ccv_nnc_compat_dequantize_8i_rowwise_x_fp_hadamard_256(gq->data.u8, datatype, size, K, q->info.reserved, gw->data.u8, N * K, 0, 0, 0, 0);
		ccv_nnc_compat_hadamard_256(ga->data.u8, datatype, M * K, ga->data.u8, 0);
		float* const in_place = _values_from_gpu(ga);
		float* const without = _values_from_gpu(gw);
		REQUIRE(memcmp(in_place, rotated, sizeof(float) * M * K) == 0, "%s: in place should be the same", parity_datatype_name(datatype));
		REQUIRE(memcmp(without, stored, sizeof(float) * N * K) == 0, "%s: should be the same without activations", parity_datatype_name(datatype));
		ccfree(rotated);
		ccfree(stored);
		ccfree(in_place);
		ccfree(without);
		ccfree(a_values);
		ccfree(w_values);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(q);
		ccv_nnc_tensor_free(ga);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(ga_rotated);
		ccv_nnc_tensor_free(gw);
	}
}

typedef struct {
	const char* name;
	int transpose_a;
	int transpose_w;
	int batch; // 0 if a has 2 dimensions.
	int w_batch;
	int m, n, k;
	int is_view; // Every row of a has a stride, and it doesn't start at a multiple of 4 bytes.
	int bias;
} rotated_layout_t;

TEST_CASE("gemm with rotated weights in every layout")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	// The rows of 256 are along k, if the weights are transposed, otherwise along n. Then, only the plain weights can be multiplied.
	static const rotated_layout_t layouts[] = {
		{ .name = "batched", .transpose_w = 1, .batch = 3, .m = 21, .n = 40, .k = 512, .bias = 1 },
		{ .name = "one batch", .transpose_w = 1, .batch = 1, .m = 21, .n = 40, .k = 256 },
		{ .name = "a view", .transpose_w = 1, .m = 21, .n = 40, .k = 768, .is_view = 1, .bias = 1 },
		{ .name = "a batched view", .transpose_w = 1, .batch = 2, .m = 21, .n = 40, .k = 256, .is_view = 1 },
		{ .name = "a transposed", .transpose_a = 1, .transpose_w = 1, .m = 21, .n = 40, .k = 512, .bias = 1 },
		{ .name = "a batched, transposed view", .transpose_a = 1, .transpose_w = 1, .batch = 2, .m = 33, .n = 40, .k = 512, .is_view = 1 },
		{ .name = "w not transposed", .m = 21, .n = 512, .k = 40, .bias = 1 },
		{ .name = "none transposed, batched view", .batch = 2, .m = 21, .n = 256, .k = 256, .is_view = 1 },
		{ .name = "a transposed, w not", .transpose_a = 1, .batch = 2, .m = 21, .n = 256, .k = 65 },
		{ .name = "a matrix of weights for each batch", .transpose_w = 1, .batch = 2, .w_batch = 2, .m = 21, .n = 40, .k = 512 },
		{ .name = "one row of a large view", .transpose_w = 1, .m = 1, .n = 1, .k = 1024, .is_view = 1 },
	};
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int d, i, j, t, x, y;
	for (d = 0; d < device_count; d++)
		for (i = 0; i < sizeof(layouts) / sizeof(layouts[0]); i++)
			for (t = 0; t < 3; t++)
			{
				const rotated_layout_t l = layouts[i];
				const int datatype = _datatypes[t];
				const int batch = ccv_max(l.batch, 1);
				const int nd = l.batch ? 3 : 2;
				const int a_rows = l.transpose_a ? l.k : l.m, a_cols = l.transpose_a ? l.m : l.k;
				const int w_rows = l.transpose_w ? l.n : l.k, w_cols = l.transpose_w ? l.k : l.n;
				dsfmt_t dsfmt;
				dsfmt_init_gen_rand(&dsfmt, i);
				// A view is in a tensor that has more of everything.
				const int border = l.is_view ? 5 : 0;
				const int stride = a_cols + border * 3;
				ccv_nnc_tensor_param_t params = l.batch ? CPU_TENSOR_NHWC(32F, batch, a_rows + border, stride) : CPU_TENSOR_NHWC(32F, a_rows + border, stride);
				ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, params, datatype, 2);
				ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, l.w_batch ? CPU_TENSOR_NHWC(32F, l.w_batch, w_rows, w_cols) : CPU_TENSOR_NHWC(32F, w_rows, w_cols), datatype, 0.1);
				ccv_nnc_tensor_t* const bias = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, l.n), datatype, 1);
				float* const a_values = _values(a);
				float* const w_values = _values(w);
				float* const bias_values = _values(bias);
				ccv_nnc_tensor_t* const q = _quantize(w, (i % 2 ? CCV_NNC_QX_8I_ROWWISE_Q4_K : CCV_NNC_QX_8I_ROWWISE_Q6_K) | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, w_values);
				ccv_nnc_tensor_t* const ga = _to_gpu(a, d);
				ccv_nnc_tensor_t* const gw = _to_gpu(q, d);
				ccv_nnc_tensor_t* const gbias = _to_gpu(bias, d);
				params = ga->info;
				params.dim[nd - 2] = a_rows;
				params.dim[nd - 1] = a_cols;
				ccv_nnc_tensor_view_t view = l.batch ? ccv_nnc_tensor_view(ga, params, DIM_ALLOC(0, border, border), DIM_ALLOC((a_rows + border) * stride, stride, 1)) : ccv_nnc_tensor_view(ga, params, DIM_ALLOC(border, border), DIM_ALLOC(stride, 1));
				params.dim[nd - 2] = l.m;
				params.dim[nd - 1] = l.n;
				ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, params, 0);
				ccv_nnc_cmd_t cmd = CMD_GEMM_FORWARD();
				if (l.transpose_a)
					cmd.info.blas.transpose_a[0] = nd - 2, cmd.info.blas.transpose_a[1] = nd - 1;
				if (l.transpose_w)
					cmd.info.blas.transpose_b[0] = l.w_batch ? 1 : 0, cmd.info.blas.transpose_b[1] = l.w_batch ? 2 : 1;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(l.is_view ? (ccv_nnc_tensor_t*)&view : ga, gw, l.bias ? gbias : 0), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "GPU %d, %s, %s should succeed", d, l.name, parity_datatype_name(datatype));
				float* const b_values = _values_from_gpu(gb);
				double max_rel = 0;
				for (j = 0; j < batch * l.m; j++)
					for (y = 0; y < l.n; y++)
					{
						const float* const matrix = a_values + ((size_t)(j / l.m) * (a_rows + border) + border) * stride + border;
						const float* const weights = w_values + (l.w_batch ? (size_t)(j / l.m) * w_rows * w_cols : 0);
						double expected = l.bias ? bias_values[y] : 0;
						for (x = 0; x < l.k; x++)
							expected += (double)(l.transpose_a ? matrix[x * stride + j % l.m] : matrix[(j % l.m) * stride + x]) * (l.transpose_w ? weights[y * w_cols + x] : weights[x * w_cols + y]);
						const double diff = fabs(b_values[(size_t)j * l.n + y] - expected) / ccv_max(1, fabs(expected));
						if (!(diff <= max_rel))
							max_rel = isnan(diff) ? HUGE_VAL : diff;
					}
				REQUIRE(max_rel <= ROTATED * _tolerance(datatype), "GPU %d, %s, %s: the largest difference is %g", d, l.name, parity_datatype_name(datatype), max_rel);
				ccfree(a_values);
				ccfree(w_values);
				ccfree(bias_values);
				ccfree(b_values);
				ccv_nnc_tensor_free(a);
				ccv_nnc_tensor_free(w);
				ccv_nnc_tensor_free(bias);
				ccv_nnc_tensor_free(q);
				ccv_nnc_tensor_free(ga);
				ccv_nnc_tensor_free(gw);
				ccv_nnc_tensor_free(gbias);
				ccv_nnc_tensor_free(gb);
			}
}

TEST_CASE("gemm gives the same bits every time")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	// Rows, columns of the input, and of the output. For these, oneDNN has kernels that add up in any order, unless it is told not to.
	static const int sizes[][3] = { { 1, 1280, 1280 }, { 4, 1024, 1024 }, { 5, 2560, 768 }, { 77, 2048, 2048 }, { 64, 1536, 1536 }, { 4096, 3840, 64 }, { 512, 16384, 512 }, { 8192, 2560, 8 } };
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int i, j, d, r, transpose;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 7);
	for (i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
		for (j = 0; j < 3; j++)
			for (transpose = 0; transpose < 2; transpose++)
			{
				const int m = sizes[i][0], k = sizes[i][1], n = sizes[i][2];
				ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, m, k), _datatypes[j], 2);
				ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, transpose ? CPU_TENSOR_NHWC(32F, n, k) : CPU_TENSOR_NHWC(32F, k, n), _datatypes[j], 0.1);
				ccv_nnc_tensor_param_t b_params = CPU_TENSOR_NHWC(32F, m, n);
				b_params.datatype = _datatypes[j];
				ccv_nnc_tensor_t* const b[2] = { ccv_nnc_tensor_new(0, b_params, 0), ccv_nnc_tensor_new(0, b_params, 0) };
				const size_t size = (size_t)m * n * CCV_GET_DATA_TYPE_SIZE(_datatypes[j]);
				const ccv_nnc_cmd_t cmd = transpose ? CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)) : CMD_GEMM_FORWARD(NO_TRANSPOSE, NO_TRANSPOSE);
				for (d = 0; d < device_count; d++)
				{
					ccv_nnc_tensor_t* const ga = _to_gpu(a, d);
					ccv_nnc_tensor_t* const gw = _to_gpu(w, d);
					ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, _gpu_params(b_params, d), 0);
					int different = 0;
					for (r = 0; r < 8; r++)
					{
						REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "should succeed");
						ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(b[r > 0]), 0);
						different += r > 0 && memcmp(b[0]->data.u8, b[1]->data.u8, size) != 0;
					}
					REQUIRE_EQ(different, 0, "GPU %d, %s %dx%d * %dx%d, transpose %d: %d of 7 are different", d, parity_datatype_name(_datatypes[j]), m, k, k, n, transpose, different);
					ccv_nnc_tensor_free(ga);
					ccv_nnc_tensor_free(gw);
					ccv_nnc_tensor_free(gb);
				}
				ccv_nnc_tensor_free(a);
				ccv_nnc_tensor_free(w);
				ccv_nnc_tensor_free(b[0]);
				ccv_nnc_tensor_free(b[1]);
			}
}

TEST_CASE("gemm and attention after the ids of the GPUs changed")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 1);
	// The kernels are kept for each GPU, whatever its id is.
	static const int swapped[] = { 1, 0 };
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 8);
	ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, 1, 128, 64), CCV_32F, 1);
	ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, 64, 64), CCV_32F, 0.1);
	ccv_nnc_tensor_t* const b[2] = { ccv_nnc_tensor_new(0, a->info, 0), ccv_nnc_tensor_new(0, a->info, 0) };
	int i, d, wrong = 0;
	for (i = 0; i < 3; i++)
	{
		ccv_nnc_set_device_permutation(CCV_STREAM_CONTEXT_GPU, i == 1 ? swapped : 0, i == 1 ? 2 : 0);
		for (d = 0; d < 2; d++)
		{
			ccv_nnc_tensor_t* const ga = _to_gpu(a, d);
			ccv_nnc_tensor_t* const gw = _to_gpu(w, d);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, _gpu_params(a->info, d), 0);
			ccv_nnc_tensor_t* const gc = ccv_nnc_tensor_new(0, _gpu_params(a->info, d), 0);
			wrong += ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw), TENSOR_LIST(gb), 0) != CCV_NNC_EXEC_SUCCESS;
			wrong += ccv_nnc_cmd_exec(CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(0.125, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gb, ga, ga), TENSOR_LIST(gc), 0) != CCV_NNC_EXEC_SUCCESS;
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gc), TENSOR_LIST(b[i + d > 0]), 0);
			wrong += memcmp(b[0]->data.u8, b[i + d > 0]->data.u8, sizeof(float) * 128 * 64) != 0;
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(gw);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(gc);
		}
	}
	ccv_nnc_set_device_permutation(CCV_STREAM_CONTEXT_GPU, 0, 0);
	REQUIRE_EQ(wrong, 0, "all should succeed, with the same result");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(b[0]);
	ccv_nnc_tensor_free(b[1]);
}

TEST_CASE("large gemm quantizes the activations in parts")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	// More rows than it quantizes at a time. The result of a row doesn't depend on the others, thus, commands with fewer rows have to
	// give the same bits.
	enum { M = 34000, N = 4096, K = 4096 };
	static const int rows[] = { 0, 8000, 21000, M };
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int d, i, j;
	for (i = 0; i < 3; i++)
	{
		const int datatype = i == 1 ? CCV_16BF : CCV_16F;
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 4);
		ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, M, K), datatype, 2);
		ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, N, K), datatype, 0.1);
		ccv_nnc_tensor_t* const bias = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, N), datatype, 1);
		float* const w_values = _values(w);
		ccv_nnc_tensor_t* const q = _quantize(w, i == 2 ? (CCV_NNC_QX_8I_ROWWISE_Q6_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) : ROWWISE, w_values);
		ccfree(w_values);
		ccv_nnc_tensor_param_t b_params = CPU_TENSOR_NHWC(32F, M, N);
		b_params.datatype = datatype;
		for (d = 0; d < device_count; d++)
		{
			ccv_nnc_tensor_t* const ga = _to_gpu(a, d);
			ccv_nnc_tensor_t* const gw = _to_gpu(q, d);
			ccv_nnc_tensor_t* const gbias = _to_gpu(bias, d);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, _gpu_params(b_params, d), 0);
			ccv_nnc_tensor_t* const gc = ccv_nnc_tensor_new(0, _gpu_params(b_params, d), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw, gbias), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "should succeed");
			for (j = 0; j < 3; j++)
			{
				ccv_nnc_tensor_param_t a_params = ga->info, c_params = gc->info;
				a_params.dim[0] = c_params.dim[0] = rows[j + 1] - rows[j];
				const size_t size = CCV_GET_DATA_TYPE_SIZE(datatype);
				ccv_nnc_tensor_t a_rows = ccv_nnc_tensor(ga->data.u8 + size * rows[j] * K, a_params, 0);
				ccv_nnc_tensor_t c_rows = ccv_nnc_tensor(gc->data.u8 + size * rows[j] * N, c_params, 0);
				REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(&a_rows, gw, gbias), TENSOR_LIST(&c_rows), 0), CCV_NNC_EXEC_SUCCESS, "should succeed");
			}
			float* const b_values = _values_from_gpu(gb);
			float* const c_values = _values_from_gpu(gc);
			size_t different = 0, x;
			for (x = 0; x < (size_t)M * N; x++)
				different += !(b_values[x] == c_values[x]);
			REQUIRE_EQ(different, 0, "GPU %d, %s: values are different", d, parity_datatype_name(datatype));
			ccfree(b_values);
			ccfree(c_values);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(gw);
			ccv_nnc_tensor_free(gbias);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(gc);
		}
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(bias);
		ccv_nnc_tensor_free(q);
	}
}

TEST_CASE("gemm propagates NaN, Inf and overflow")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int d, i, j, t;
	for (d = 0; d < device_count; d++)
		for (t = 0; t < 5 * 3; t++)
		{
			const int datatype = _datatypes[t % 3];
			// Dense, row-wise int8 weights, large enough for int8 activations as well, and both of the latter with rotated weights.
			const int is_quantized = t >= 3;
			const int is_large = (t >= 6 && t < 9) || t >= 12;
			const int format = t >= 9 ? (CCV_NNC_QX_8I_ROWWISE_Q6_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) : ROWWISE;
			const int m = is_large ? 1024 : 40;
			const int n = is_large ? 1536 : 64;
			const int k = is_large ? 1536 : (t >= 9 ? 256 : 64);
			dsfmt_t dsfmt;
			dsfmt_init_gen_rand(&dsfmt, 2);
			ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, m, k), datatype, 1);
			ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, n, k), datatype, 1);
			float* const values = _values(a);
			values[3 * k + 5] = NAN;
			values[7 * k + k - 1] = INFINITY;
			values[8 * k] = -INFINITY;
			for (i = 0; i < k; i++)
				values[11 * k + i] = 0;
			parity_from_float(values, a->data.u8, m * k, datatype);
			ccfree(values);
			float* const w_values = _values(w);
			ccv_nnc_tensor_t* const q = is_quantized ? _quantize(w, format, w_values) : w;
			ccfree(w_values);
			ccv_nnc_tensor_t* const ga = _to_gpu(a, d);
			ccv_nnc_tensor_t* const gw = _to_gpu(q, d);
			ccv_nnc_tensor_param_t b_params = a->info;
			b_params.dim[1] = n;
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, _gpu_params(b_params, d), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "should succeed");
			float* const b_values = _values_from_gpu(gb);
			int nan = 0, nonfinite = 0, finite = 0, zero = 0;
			for (i = 0; i < m; i++)
				for (j = 0; j < n; j++)
				{
					const float value = b_values[i * n + j];
					nan += i == 3 && isnan(value);
					nonfinite += (i == 7 || i == 8) && !isfinite(value);
					finite += i != 3 && i != 7 && i != 8 && isfinite(value);
					zero += i == 11 && value == 0;
				}
			REQUIRE_EQ(nan, n, "GPU %d, case %d: the row with a NaN should be NaN", d, t);
			REQUIRE_EQ(nonfinite, n * 2, "GPU %d, case %d: the rows with an Inf should be Inf or NaN", d, t);
			REQUIRE_EQ(finite, n * (m - 3), "GPU %d, case %d: the other rows should be finite", d, t);
			REQUIRE_EQ(zero, n, "GPU %d, case %d: the row of zeros should be 0", d, t);
			ccfree(b_values);
			if (q != w)
				ccv_nnc_tensor_free(q);
			ccv_nnc_tensor_free(a);
			ccv_nnc_tensor_free(w);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(gw);
			ccv_nnc_tensor_free(gb);
		}
	// 64 * 40 * 40 doesn't fit in FP16.
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 2, 64), 0);
	float values[128];
	for (i = 0; i < 128; i++)
		values[i] = i < 64 ? 40 : 1;
	parity_from_float(values, a->data.u8, 128, CCV_16F);
	ccv_nnc_tensor_t* const ga = _to_gpu(a, 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 2, 2), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, ga), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "should succeed");
	float* const b_values = _values_from_gpu(gb);
	REQUIRE(isinf(b_values[0]) && b_values[0] > 0, "should overflow to Inf, but it is %g", b_values[0]);
	REQUIRE_EQ_WITH_TOLERANCE(b_values[1], 2560, 1e-3, "should be 64 * 40");
	REQUIRE_EQ_WITH_TOLERANCE(b_values[3], 64, 1e-3, "should be 64");
	ccfree(b_values);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gb);
}

TEST_CASE("gemm with a bias that has contiguous batches instead of rows")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	// oneDNN 3.16 reads the wrong elements for this layout, hence, it has to be copied before.
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 100, 5), 0);
	ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, 5), 0);
	ccv_nnc_tensor_t* const bias = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1600), 0);
	int i, j;
	for (i = 0; i < 1000; i++)
		a->data.f32[i] = 0;
	for (i = 0; i < 5; i++)
		w->data.f32[i] = 1;
	for (i = 0; i < 1600; i++)
		bias->data.f32[i] = i;
	ccv_nnc_tensor_t* const ga = _to_gpu(a, 0);
	ccv_nnc_tensor_t* const gw = _to_gpu(w, 0);
	ccv_nnc_tensor_t* const gbias = _to_gpu(bias, 0);
	ccv_nnc_tensor_view_t gbias_view = ccv_nnc_tensor_view(gbias, GPU_TENSOR_NHWC(000, 32F, 2, 100, 1), DIM_ALLOC(), DIM_ALLOC(1, 16, 1));
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 100, 1), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw, (ccv_nnc_tensor_t*)&gbias_view), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "should succeed");
	float* const b_values = _values_from_gpu(gb);
	for (i = 0; i < 2; i++)
		for (j = 0; j < 100; j++)
			REQUIRE_EQ(b_values[i * 100 + j], i + j * 16, "batch %d, row %d should be the bias", i, j);
	ccfree(b_values);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(bias);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gw);
	ccv_nnc_tensor_free(gbias);
	ccv_nnc_tensor_free(gb);
}

TEST_CASE("segmented gemm skips negative indices and leaves the remaining rows")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const int formats[] = { DENSE, ROWWISE, CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, CCV_NNC_QX_8I_ROWWISE_Q6_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 };
	int f, i, j, x;
	for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
	{
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 3);
		ccv_nnc_tensor_t* const a = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, 1, 20, 256), CCV_16F, 1);
		ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, 3, 33, 256), CCV_16F, 0.2);
		ccv_nnc_tensor_t* const bias = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, 3, 1, 33), CCV_16F, 1);
		ccv_nnc_tensor_t* const b = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, 1, 20, 33), CCV_16F, 1);
		ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4), 0);
		ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4), 0);
		memcpy(indices->data.i32, (int[]){ 2, -1, 0, 2 }, sizeof(int) * 4);
		memcpy(counts->data.i32, (int[]){ 7, 5, 9, 1 }, sizeof(int) * 4);
		float* const a_values = _values(a);
		float* const w_values = _values(w);
		float* const bias_values = _values(bias);
		float* const before = _values(b);
		ccv_nnc_tensor_t* const q = formats[f] == DENSE ? w : _quantize(w, formats[f], w_values);
		ccv_nnc_tensor_t* const ga = _to_gpu(a, 0);
		ccv_nnc_tensor_t* const gw = _to_gpu(q, 0);
		ccv_nnc_tensor_t* const gbias = _to_gpu(bias, 0);
		ccv_nnc_tensor_t* const gb = _to_gpu(b, 0);
		ccv_nnc_tensor_t* const gindices = _to_gpu(indices, 0);
		ccv_nnc_tensor_t* const gcounts = _to_gpu(counts, 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gindices, gcounts, gw, gbias), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "should succeed");
		float* const b_values = _values_from_gpu(gb);
		for (i = 0; i < 20; i++)
		{
			const int s = i < 7 ? 2 : (i < 16 ? 0 : (i < 17 ? 2 : -1));
			for (j = 0; j < 33; j++)
			{
				double expected = s < 0 ? before[i * 33 + j] : bias_values[s * 33 + j];
				if (s >= 0)
					for (x = 0; x < 256; x++)
						expected += (double)a_values[i * 256 + x] * w_values[(s * 33 + j) * 256 + x];
				REQUIRE_EQ_WITH_TOLERANCE(b_values[i * 33 + j], expected, s < 0 ? 0 : 1e-2, "format %d, row %d, column %d of segment %d", formats[f], i, j, s);
			}
		}
		// Refuses what is out of bounds, before it writes anything.
		memcpy(indices->data.i32, (int[]){ 0, 1, 3, 0 }, sizeof(int) * 4);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(indices), TENSOR_LIST(gindices), 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gindices, gcounts, gw, gbias), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "there is no segment 3");
		float* const after = _values_from_gpu(gb);
		REQUIRE(memcmp(after, b_values, sizeof(float) * 20 * 33) == 0, "should not write anything");
		ccfree(after);
		ccfree(a_values);
		ccfree(w_values);
		ccfree(bias_values);
		ccfree(before);
		ccfree(b_values);
		if (q != w)
			ccv_nnc_tensor_free(q);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(bias);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(indices);
		ccv_nnc_tensor_free(counts);
		ccv_nnc_tensor_free(ga);
		ccv_nnc_tensor_free(gw);
		ccv_nnc_tensor_free(gbias);
		ccv_nnc_tensor_free(gb);
		ccv_nnc_tensor_free(gindices);
		ccv_nnc_tensor_free(gcounts);
	}
}

TEST_CASE("gemm refuses shapes that don't match")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 8, 16), 0);
	ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 4, 17), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 8, 4), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), 0), CCV_NNC_EXEC_INVALID, "16 is not 17");
	w->info.dim[1] = 16;
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), 0), CCV_NNC_EXEC_INVALID, "there are only 2 dimensions");
	w->info.dim[1] = 17;
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("gemm refuses formats that it doesn't support")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_IQ2_S, CCV_NNC_QX_8I_ROWWISE_NVFP4, CCV_NNC_QX_8I_ROWWISE_TMCQ_N16, CCV_NNC_QX_8I_ROWWISE_IQ2_S | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, CCV_NNC_QX_8I_ROWWISE_NVFP4 | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 };
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 8, 512), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 8, 16), 0);
	int i;
	for (i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
	{
		ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 16F, 16, 512), formats[i]), 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), 0), CCV_NNC_EXEC_INVALID, "format %x is not supported", formats[i]);
		if (formats[i] == CCV_NNC_QX_8I_ROWWISE_TMCQ_N16)
		{
			// ccv_nnc_tensor_8i_rowwise_x would not make this one.
			w->info.reserved |= CCV_NNC_QX_8I_ROWWISE_HADAMARD_256;
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), 0), CCV_NNC_EXEC_INVALID, "a tile cannot be rotated");
			w->info.reserved = formats[i];
		}
		ccv_nnc_tensor_free(w);
	}
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
}

// MARK - Weights that are kept

// The backend keeps what it prepared of the weights (see "Weight Cache" in ccv_nnc_compat_sycl.cpp). If it is eager, it does so from the
// second command on that uses them, however long that takes. Nobody tells it when they change. Whatever was done to the weights, commands
// have to use what is there now.
void ccv_nnc_sycl_weight_cache_info(const int device_id, size_t* const size, size_t* const hit_count, size_t* const new_count);
void ccv_nnc_sycl_weight_cache_set_eager(const int is_eager);

static ccv_nnc_tensor_t* _quantized_weights(const int is_palette, const int format, const int n, const int k, const uint32_t seed)
{
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	ccv_nnc_tensor_t* const w = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, n, k), CCV_16F, 0.1);
	const size_t count = ccv_nnc_tensor_count(w->info);
	ccv_nnc_tensor_t* q;
	if (is_palette)
	{
		q = ccv_nnc_tensor_new(0, ccv_nnc_tensor_palettize(w->info, format, 1280), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(q->info);
		const size_t written = ccv_nnc_palettize(w->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, format, 1280, q->data.u8, size);
		assert(written == size);
		(void)written;
	} else {
		float* const values = (float*)ccmalloc(sizeof(float) * count);
		q = _quantize(w, format, values);
		ccfree(values);
	}
	ccv_nnc_tensor_free(w);
	return q;
}

enum {
	WRITE_CUMEMCPY,
	WRITE_CUMEMCPY_PART,
	WRITE_FROM_CPU,
	WRITE_FROM_GPU,
	WRITE_WITHOUT_STREAM,
	WRITE_ON_OTHER_STREAM,
	WRITE_FROM_OTHER_GPU,
	WRITE_FILE,
	WRITE_NEW_TENSOR,
	WRITE_COUNT
};

static void _run_gemm(ccv_nnc_tensor_t* const a, ccv_nnc_tensor_t* const w, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream, int* const failed)
{
	*failed += ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), stream) != CCV_NNC_EXEC_SUCCESS;
}

static int _is_different(const ccv_nnc_tensor_t* const b, const ccv_nnc_tensor_t* const expected)
{
	ccv_nnc_tensor_t* const h = ccv_nnc_tensor_new(0, expected->info, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)b), TENSOR_LIST(h), 0);
	const int is_different = memcmp(h->data.u8, expected->data.u8, ccv_nnc_tensor_data_size_without_padding(expected->info)) != 0;
	ccv_nnc_tensor_free(h);
	return is_different;
}

// What the weights give when nothing can be kept, because they are new and only used once.
static ccv_nnc_tensor_t* _expected_gemm(ccv_nnc_tensor_t* const a, ccv_nnc_tensor_t* const hw, const int device_id, int* const failed)
{
	ccv_nnc_tensor_t* const w = _to_gpu(hw, device_id);
	ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(16F, a->info.dim[0], hw->info.dim[0]);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, _gpu_params(params, device_id), 0);
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, params, 0);
	_run_gemm(a, w, b, 0, failed);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(expected), 0);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(b);
	return expected;
}

TEST_CASE("gemm with quantized weights that change")
{
	static const struct {
		int is_palette, format;
	} formats[] = { { 1, 4 }, { 1, 5 }, { 1, 6 }, { 1, 8 }, { 0, CCV_NNC_QX_8I_ROWWISE_Q4_K }, { 0, CCV_NNC_QX_8I_ROWWISE_Q6_K }, { 0, CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 } };
	enum { M = 300, N = 512, K = 1024, RUNS = 3 };
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	ccv_nnc_sycl_weight_cache_set_eager(1);
	int f, i, j, k, round;
	for (i = 0; i < device_count; i++)
	{
		int type = CCV_STREAM_CONTEXT_GPU;
		CCV_STREAM_SET_DEVICE_ID(type, i);
		ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(type);
		ccv_nnc_stream_context_t* const other_stream = ccv_nnc_stream_context_new(type);
		ccv_nnc_stream_signal_t* const signal = ccv_nnc_stream_signal_new(type);
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 1);
		ccv_nnc_tensor_t* const ha = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, M, K), CCV_16F, 2);
		ccv_nnc_tensor_t* const a = _to_gpu(ha, i);
		ccv_nnc_tensor_t* b[RUNS];
		for (k = 0; k < RUNS; k++)
			b[k] = ccv_nnc_tensor_new(0, _gpu_params(CPU_TENSOR_NHWC(16F, M, N), i), 0);
		size_t size, hit_count, new_count, last_hit_count;
		ccv_nnc_sycl_weight_cache_info(i, &size, &last_hit_count, &new_count);
		int reused = 0;
		for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
		{
			// The last one has the first half of 0, and the second half of 1.
			ccv_nnc_tensor_t* hw[3];
			for (j = 0; j < 3; j++)
				hw[j] = _quantized_weights(formats[f].is_palette, formats[f].format, N, K, 10 * f + j);
			const size_t w_size = ccv_nnc_tensor_data_size_without_padding(hw[0]->info);
			const size_t half = w_size / 2;
			memcpy(hw[2]->data.u8, hw[0]->data.u8, half);
			memcpy(hw[2]->data.u8 + half, hw[1]->data.u8 + half, w_size - half);
			int failed = 0, wrong = 0;
			ccv_nnc_tensor_t* expected[3];
			ccv_nnc_tensor_t* gw[3];
			ccv_nnc_tensor_t* other[3] = {};
			for (j = 0; j < 3; j++)
			{
				expected[j] = _expected_gemm(a, hw[j], i, &failed);
				gw[j] = _to_gpu(hw[j], i);
				if (device_count > 1)
					other[j] = _to_gpu(hw[j], (i + 1) % device_count);
			}
			REQUIRE_EQ(failed, 0, "format %d should run on GPU %d", formats[f].format, i);
			for (j = 0; j < 2; j++)
				REQUIRE(memcmp(expected[j]->data.u8, expected[2]->data.u8, ccv_nnc_tensor_data_size_without_padding(expected[j]->info)) != 0, "other weights should give another result");
			char path[] = "/tmp/sycl.gemm.tests.XXXXXX";
			const int fd = mkstemp(path);
			REQUIRE(fd >= 0, "should be able to create a file");
			unlink(path);
			for (j = 0; j < 3; j++)
				REQUIRE_EQ(pwrite(fd, hw[j]->data.u8, w_size, j * w_size), w_size, "should be able to write the file");
			ccv_nnc_tensor_t* w = _to_gpu(hw[0], i);
			for (k = 0; k < RUNS; k++)
				_run_gemm(a, w, b[k], stream, &failed);
			ccv_nnc_stream_context_wait(stream);
			for (k = 0; k < RUNS; k++)
				wrong += _is_different(b[k], expected[0]);
			REQUIRE(failed == 0 && wrong == 0, "%d of %d results of format %d should be right on GPU %d before the weights change", RUNS - wrong, RUNS, formats[f].format, i);
			int now = 0;
			for (round = 0; round < 3 * WRITE_COUNT; round++)
			{
				const int write = round % WRITE_COUNT;
				int next = (now + 1) % 2;
				switch (write)
				{
					case WRITE_CUMEMCPY:
						cumemcpy(w->data.u8, w->info.type, hw[next]->data.u8, CCV_TENSOR_CPU_MEMORY, w_size);
						break;
					case WRITE_CUMEMCPY_PART:
						cumemcpy(w->data.u8, w->info.type, hw[0]->data.u8, CCV_TENSOR_CPU_MEMORY, w_size);
						_run_gemm(a, w, b[0], stream, &failed);
						_run_gemm(a, w, b[0], stream, &failed);
						cumemcpy(w->data.u8 + half, w->info.type, hw[1]->data.u8 + half, CCV_TENSOR_CPU_MEMORY, w_size - half);
						next = 2;
						break;
					case WRITE_FROM_CPU:
						ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hw[next]), TENSOR_LIST(w), stream);
						break;
					case WRITE_FROM_GPU:
						ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gw[next]), TENSOR_LIST(w), stream);
						break;
					case WRITE_WITHOUT_STREAM:
						ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gw[next]), TENSOR_LIST(w), 0);
						break;
					case WRITE_ON_OTHER_STREAM:
						ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gw[next]), TENSOR_LIST(w), other_stream);
						ccv_nnc_stream_context_emit_signal(other_stream, signal);
						ccv_nnc_stream_context_wait_signal(stream, signal);
						break;
					case WRITE_FROM_OTHER_GPU:
						ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(other[next] ? other[next] : gw[next]), TENSOR_LIST(w), 0);
						break;
					case WRITE_FILE:
						cufileread(fd, next * w_size, w->data.u8, w_size);
						break;
					case WRITE_NEW_TENSOR: {
						const uint8_t* const old = w->data.u8;
						ccv_nnc_tensor_free(w);
						w = _to_gpu(hw[next], i);
						reused += w->data.u8 == old;
						break;
					}
				}
				for (k = 0; k < RUNS; k++)
					_run_gemm(a, w, b[k], stream, &failed); // The first time these are new, then they are kept, then used again.
				ccv_nnc_stream_context_wait(stream);
				for (k = 0; k < RUNS; k++)
					{ REQUIRE(!_is_different(b[k], expected[next]), "run %d after write %d in round %d should use the new weights, format %d on GPU %d", k, write, round, formats[f].format, i); }
				now = next == 2 ? 0 : next;
			}
			REQUIRE_EQ(failed, 0, "all commands should run");
			close(fd);
			ccv_nnc_tensor_free(w);
			for (j = 0; j < 3; j++)
			{
				ccv_nnc_tensor_free(hw[j]);
				ccv_nnc_tensor_free(gw[j]);
				ccv_nnc_tensor_free(expected[j]);
				if (other[j])
					ccv_nnc_tensor_free(other[j]);
			}
		}
		REQUIRE(reused > 0, "one of the new weights should have the address of the old ones, otherwise this doesn't test it");
		ccv_nnc_sycl_weight_cache_info(i, &size, &hit_count, &new_count);
		if (!getenv("CCV_SYCL_WEIGHT_CACHE_MEMORY_MB"))
			{ REQUIRE(hit_count - last_hit_count >= WRITE_COUNT, "weights should be kept, otherwise this doesn't test it, there were %d", (int)(hit_count - last_hit_count)); }
		ccv_nnc_stream_signal_free(signal);
		ccv_nnc_stream_context_free(other_stream);
		ccv_nnc_stream_context_free(stream);
		for (k = 0; k < RUNS; k++)
			ccv_nnc_tensor_free(b[k]);
		ccv_nnc_tensor_free(ha);
		ccv_nnc_tensor_free(a);
	}
	ccv_nnc_sycl_weight_cache_set_eager(0);
}

TEST_CASE("the same quantized weights, with and without rotation")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL));
	// The codes are at the same address each time. What is kept of them has to be another one if they are rotated or not, and if it is
	// the codes (transposed weights) or the values.
	enum { M = 300, N = 512, K = 1024, USES = 4, ROUNDS = 4 };
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_sycl_weight_cache_set_eager(1);
	int i, j, round;
	for (i = 0; i < device_count; i++)
	{
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 1);
		ccv_nnc_tensor_t* const hw = _quantized_weights(0, CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, N, K, 3);
		ccv_nnc_tensor_t* const w = _to_gpu(hw, i);
		ccv_nnc_tensor_t* a[2];
		ccv_nnc_tensor_t* b[2];
		for (j = 0; j < 2; j++)
		{
			ccv_nnc_tensor_t* const ha = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, M, j ? N : K), CCV_16F, 2);
			a[j] = _to_gpu(ha, i);
			b[j] = ccv_nnc_tensor_new(0, _gpu_params(CPU_TENSOR_NHWC(16F, M, j ? K : N), i), 0);
			ccv_nnc_tensor_free(ha);
		}
		const ccv_nnc_cmd_t cmds[2] = { CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), CMD_GEMM_FORWARD(NO_TRANSPOSE, NO_TRANSPOSE) };
		ccv_nnc_tensor_t* expected[USES];
		int failed = 0;
		for (j = 0; j < USES; j++) // From a copy that is new and only used once, nothing can be kept then.
		{
			ccv_nnc_tensor_param_t params = hw->info;
			if (!(j & 1))
				params.reserved &= ~CCV_NNC_QX_8I_ROWWISE_HADAMARD_256;
			ccv_nnc_tensor_t view = ccv_nnc_tensor(hw->data.u8, params, 0);
			ccv_nnc_tensor_t* const copy = _to_gpu(&view, i);
			failed += ccv_nnc_cmd_exec(cmds[j / 2], ccv_nnc_no_hint, 0, TENSOR_LIST(a[j / 2], copy), TENSOR_LIST(b[j / 2]), 0) != CCV_NNC_EXEC_SUCCESS;
			expected[j] = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, M, j / 2 ? K : N), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b[j / 2]), TENSOR_LIST(expected[j]), 0);
			ccv_nnc_tensor_free(copy);
		}
		REQUIRE_EQ(failed, 0, "all of them should run on GPU %d", i);
		for (j = 0; j < USES; j += 2)
			REQUIRE(memcmp(expected[j]->data.u8, expected[j + 1]->data.u8, ccv_nnc_tensor_data_size_without_padding(expected[j]->info)) != 0, "the rotation should make a difference");
		size_t size, hit_count, new_count, last_hit_count;
		ccv_nnc_sycl_weight_cache_info(i, &size, &last_hit_count, &new_count);
		for (round = 0; round < ROUNDS; round++)
			for (j = 0; j < USES; j++)
			{
				ccv_nnc_tensor_param_t params = w->info;
				if (!(j & 1))
					params.reserved &= ~CCV_NNC_QX_8I_ROWWISE_HADAMARD_256;
				ccv_nnc_tensor_t view = ccv_nnc_tensor(w->data.u8, params, 0);
				failed += ccv_nnc_cmd_exec(cmds[j / 2], ccv_nnc_no_hint, 0, TENSOR_LIST(a[j / 2], &view), TENSOR_LIST(b[j / 2]), 0) != CCV_NNC_EXEC_SUCCESS;
				REQUIRE(!_is_different(b[j / 2], expected[j]), "use %d in round %d should give the same bits as with new weights on GPU %d", j, round, i);
			}
		REQUIRE_EQ(failed, 0, "all of them should run on GPU %d", i);
		ccv_nnc_sycl_weight_cache_info(i, &size, &hit_count, &new_count);
		if (!getenv("CCV_SYCL_WEIGHT_CACHE_MEMORY_MB"))
			{ REQUIRE(hit_count - last_hit_count >= USES, "weights should be kept, otherwise this doesn't test it, there were %d", (int)(hit_count - last_hit_count)); }
		for (j = 0; j < USES; j++)
			ccv_nnc_tensor_free(expected[j]);
		for (j = 0; j < 2; j++)
		{
			ccv_nnc_tensor_free(a[j]);
			ccv_nnc_tensor_free(b[j]);
		}
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(hw);
	}
	ccv_nnc_sycl_weight_cache_set_eager(0);
}

TEST_CASE("gemm with quantized weights that are offloaded, and change")
{
	enum { M = 300, N = 2048, K = 1024, RUNS = 3 }; // Weights below 1 MiB are never offloaded.
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	ccv_nnc_sycl_weight_cache_set_eager(1);
	int i, j, k, round;
	for (i = 0; i < 2 * device_count; i++)
	{
		const int device_id = i / 2;
		const int is_palette = i % 2 == 0;
		const int format = is_palette ? 6 : CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256;
		int type = CCV_STREAM_CONTEXT_GPU;
		CCV_STREAM_SET_DEVICE_ID(type, device_id);
		ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(type);
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 1);
		ccv_nnc_tensor_t* const ha = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, M, K), CCV_16F, 2);
		ccv_nnc_tensor_t* const a = _to_gpu(ha, device_id);
		ccv_nnc_tensor_t* b[RUNS];
		for (k = 0; k < RUNS; k++)
			b[k] = ccv_nnc_tensor_new(0, _gpu_params(CPU_TENSOR_NHWC(16F, M, N), device_id), 0);
		int failed = 0;
		ccv_nnc_tensor_t* hw[3];
		ccv_nnc_tensor_t* expected[3];
		for (j = 0; j < 3; j++)
		{
			hw[j] = _quantized_weights(is_palette, format, N, K, j);
			expected[j] = _expected_gemm(a, hw[j], device_id, &failed);
		}
		const size_t w_size = ccv_nnc_tensor_data_size_without_padding(hw[0]->info);
		size_t size, hit_count, new_count, last_new_count;
		ccv_nnc_sycl_weight_cache_info(device_id, &size, &hit_count, &last_new_count);
		// These are in system memory. What commands read is a copy on the GPU, and its place is used again and again.
		for (round = 0; round < 6; round++)
		{
			char path[] = "/tmp/sycl.gemm.tests.XXXXXX";
			const int fd = mkstemp(path);
			REQUIRE(fd >= 0, "should be able to create a file");
			const ssize_t written = write(fd, hw[round % 3]->data.u8, w_size);
			close(fd);
			ccv_nnc_tensor_t* const w = written == w_size ? ccv_nnc_tensor_new_from_file(_gpu_params(hw[0]->info, device_id), path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND) : 0;
			unlink(path);
			REQUIRE(w && w->data.u8, "there should be system memory for this");
			for (j = 0; j < 3; j++)
			{
				const int now = (round + j) % 3;
				if (j == 1)
					cumemcpy(w->data.u8, w->info.type, hw[now]->data.u8, CCV_TENSOR_CPU_MEMORY, w_size);
				else if (j == 2)
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hw[now]), TENSOR_LIST(w), stream);
				for (k = 0; k < RUNS; k++)
					_run_gemm(a, w, b[k], stream, &failed);
				ccv_nnc_stream_context_wait(stream);
				for (k = 0; k < RUNS; k++)
					{ REQUIRE(!_is_different(b[k], expected[now]), "run %d after write %d in round %d should use the new weights, format %d on GPU %d", k, j, round, format, device_id); }
			}
			ccv_nnc_tensor_free(w);
		}
		REQUIRE_EQ(failed, 0, "all commands should run");
		ccv_nnc_sycl_weight_cache_info(device_id, &size, &hit_count, &new_count);
		REQUIRE_EQ((int)(new_count - last_new_count), 0, "should not keep a second copy of what is offloaded");
		ccv_nnc_stream_context_free(stream);
		for (j = 0; j < 3; j++)
		{
			ccv_nnc_tensor_free(hw[j]);
			ccv_nnc_tensor_free(expected[j]);
		}
		for (k = 0; k < RUNS; k++)
			ccv_nnc_tensor_free(b[k]);
		ccv_nnc_tensor_free(ha);
		ccv_nnc_tensor_free(a);
	}
	ccv_nnc_sycl_weight_cache_set_eager(0);
}

typedef struct {
	int device;
	ccv_nnc_tensor_t* a;
	ccv_nnc_tensor_t* w;
	ccv_nnc_tensor_t* own; // Weights that only this thread uses, it frees them all the time.
	const ccv_nnc_tensor_t* expected;
	const ccv_nnc_tensor_t* expected_own;
	int failed;
	int wrong;
} gemm_worker_t;

static void* _gemm_worker(void* const context)
{
	gemm_worker_t* const worker = (gemm_worker_t*)context;
	int type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(type, worker->device);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(type);
	const ccv_nnc_tensor_param_t params = _gpu_params(worker->expected->info, worker->device);
	int i, j;
	for (i = 0; i < 12; i++)
	{
		ccv_nnc_tensor_t* const own = _to_gpu(worker->own, worker->device);
		ccv_nnc_tensor_t* b[4];
		for (j = 0; j < 4; j++)
		{
			b[j] = ccv_nnc_tensor_new(0, params, 0);
			_run_gemm(worker->a, j < 2 ? worker->w : own, b[j], stream, &worker->failed);
		}
		if (i % 2)
			ccv_nnc_stream_context_wait(stream);
		ccv_nnc_tensor_free(own); // While the stream may still use it.
		ccv_nnc_stream_context_wait(stream);
		for (j = 0; j < 4; j++)
		{
			worker->wrong += _is_different(b[j], j < 2 ? worker->expected : worker->expected_own);
			ccv_nnc_tensor_free(b[j]);
		}
	}
	ccv_nnc_stream_context_free(stream);
	return 0;
}

TEST_CASE("threads that share quantized weights, and free their own")
{
	enum { THREADS = 4, M = 64, N = 1024, K = 1024 };
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	ccv_nnc_sycl_weight_cache_set_eager(1);
	int i, round, failed = 0;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	ccv_nnc_tensor_t* const ha = _random_tensor(&dsfmt, CPU_TENSOR_NHWC(32F, M, K), CCV_16F, 2);
	ccv_nnc_tensor_t* const a = _to_gpu(ha, 0);
	ccv_nnc_tensor_t* hw[2 + THREADS];
	ccv_nnc_tensor_t* expected[2 + THREADS];
	for (i = 0; i < 2 + THREADS; i++)
	{
		// Half of the threads have rotated weights of their own.
		hw[i] = i >= 2 && i % 2 ? _quantized_weights(0, CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, N, K, i) : _quantized_weights(1, 6, N, K, i);
		expected[i] = _expected_gemm(a, hw[i], 0, &failed);
	}
	ccv_nnc_tensor_t* const w = _to_gpu(hw[0], 0);
	for (round = 0; round < 4; round++)
	{
		if (round > 0)
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hw[round % 2]), TENSOR_LIST(w), 0);
		gemm_worker_t workers[THREADS] = {};
		pthread_t threads[THREADS];
		for (i = 0; i < THREADS; i++)
		{
			workers[i] = (gemm_worker_t){
				.a = a,
				.w = w,
				.own = hw[2 + i],
				.expected = expected[round % 2],
				.expected_own = expected[2 + i]
			};
			pthread_create(threads + i, 0, _gemm_worker, workers + i);
		}
		for (i = 0; i < THREADS; i++)
			pthread_join(threads[i], 0);
		for (i = 0; i < THREADS; i++)
			{ REQUIRE(workers[i].failed == 0 && workers[i].wrong == 0, "thread %d should have the right results in round %d, %d are wrong", i, round, workers[i].wrong); }
	}
	REQUIRE_EQ(failed, 0, "all commands should run");
	for (i = 0; i < 2 + THREADS; i++)
	{
		ccv_nnc_tensor_free(hw[i]);
		ccv_nnc_tensor_free(expected[i]);
	}
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(ha);
	ccv_nnc_tensor_free(a);
	ccv_nnc_sycl_weight_cache_set_eager(0);
}

#include "case_main.h"
