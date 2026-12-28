/**
 * Runs a command on every GPU and compares with the CPU reference, for each data type, with dense tensors and with strided views.
 *
 * PARITY_CASE("parity gemm",
 * 	{ .name = "a * w", .cmd = CMD_GEMM_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(77, 768)), IN(NHWC(768, 320), .std = 0.03) }, .output_size = 1, .kind = PARITY_ACCUM },
 * 	...)
 *
 * The CPU side is FP32 and sees the inputs after they are rounded to the data type under test. The margin around a view, and what
 * an output holds before the command, is a pattern, thus, what a command misses or writes out of bounds shows up.
 *
 * PARITY_FILTER=text   only the rows with this text in the name.
 * PARITY_DEVICE=n      only this GPU.
 * PARITY_SEED=n        other random values.
 * PARITY_VERBOSE=1     prints the errors of the rows that pass too.
 */
#ifndef GUARD_nnc_parity_h
#define GUARD_nnc_parity_h

#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PARITY_BACKEND
#define PARITY_BACKEND CCV_NNC_BACKEND_GPU_SYCL
#endif
#define PARITY_MAX_IO (10)
#define PARITY_PATTERN (0xA5)

enum {
	PARITY_EXACT, // Bit by bit (except for NaNs).
	PARITY_POINTWISE, // A function of one element of each input.
	PARITY_ACCUM, // Sums over many elements.
};

enum {
	PARITY_IN_VIEW = 1,
	PARITY_OUT_VIEW = 2,
	PARITY_VIEWS = PARITY_IN_VIEW | PARITY_OUT_VIEW,
	PARITY_INPLACE = 4, // The first output is the first input.
};

enum {
	PARITY_32F = 1,
	PARITY_16F = 2,
	PARITY_16BF = 4,
};

enum {
	PARITY_8I_ROWWISE = -1,
	PARITY_8I_ROWWISE_X = 0x1000, // OR the format, see CCV_NNC_QX_8I_ROWWISE_Q4_K.
};

typedef struct {
	ccv_nnc_tensor_param_t info; // On CPU. CCV_32F becomes the data type under test, CCV_32S stays.
	float lo, hi; // Uniform in [lo, hi) if lo < hi, otherwise normal.
	float std; // The standard deviation of the normal distribution, 0 means 1.
	const int* values; // For CCV_32S, these in place of random ones.
	int oihw; // The info is a kernel in OIHW, while the activations are NHWC. The CPU reference gets OHWI.
	int qx; // 4 to 8 for palettized, PARITY_8I_ROWWISE for row-wise int8, PARITY_8I_ROWWISE_X | format for the packed ones. The CPU reference gets the decoded values.
} parity_in_t;

typedef struct parity_op_s parity_op_t;
// In place of the CPU backend, when that doesn't support the parameters.
typedef int (*parity_reference_f)(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs);

struct parity_op_s {
	const char* name;
	ccv_nnc_cmd_t cmd;
	ccv_nnc_hint_t hint;
	int flags;
	int input_size;
	parity_in_t inputs[PARITY_MAX_IO]; // An input with no dimension is not there.
	int output_size;
	ccv_nnc_tensor_param_t outputs[PARITY_MAX_IO]; // No dimension: from ccv_nnc_hint_tensor_auto.
	int compare_size; // How many of the outputs to compare, 0 means 1.
	int kind; // PARITY_EXACT, PARITY_POINTWISE or PARITY_ACCUM.
	double k; // Scales the tolerance, 0 means 1.
	int views; // PARITY_IN_VIEW, PARITY_OUT_VIEW, PARITY_INPLACE: what to try on top of dense tensors.
	int datatypes; // PARITY_32F, PARITY_16F, PARITY_16BF, 0 means all.
	parity_reference_f reference;
};

typedef struct {
	double max_abs;
	double max_rel;
	double rel_l2;
	long over;
	long nonfinite;
} parity_stat_t;

// MARK - Data Types

// Round to the nearest even value, as a GPU does. ccv_float_to_half_precision and ccv_float_to_bfloat truncate.
static inline uint16_t parity_float_to_half(const float f)
{
	uint32_t u;
	memcpy(&u, &f, sizeof(u));
	const uint32_t sign = (u >> 16) & 0x8000;
	u &= 0x7fffffff;
	if (u > 0x7f800000)
		return sign | 0x7e00;
	if (u >= 0x477ff000)
		return sign | 0x7c00;
	if (u < 0x38800000)
		return sign | (uint16_t)lrintf(fabsf(f) * 0x1p24f);
	const uint32_t rest = u & 0x1fff;
	const uint32_t half = (u - 0x38000000) >> 13;
	return sign | (half + (rest > 0x1000 || (rest == 0x1000 && (half & 1))));
}

static inline uint16_t parity_float_to_bfloat(const float f)
{
	uint32_t u;
	memcpy(&u, &f, sizeof(u));
	if ((u & 0x7fffffff) > 0x7f800000)
		return (u >> 16) | 0x7fc0;
	const uint32_t rest = u & 0xffff;
	const uint32_t bfloat = u >> 16;
	return bfloat + (rest > 0x8000 || (rest == 0x8000 && (bfloat & 1)));
}

static inline void parity_from_float(const float* const f, void* const x, const size_t count, const int datatype)
{
	size_t i;
	if (datatype == CCV_16F)
		for (i = 0; i < count; i++)
			((uint16_t*)x)[i] = parity_float_to_half(f[i]);
	else if (datatype == CCV_16BF)
		for (i = 0; i < count; i++)
			((uint16_t*)x)[i] = parity_float_to_bfloat(f[i]);
	else
		memcpy(x, f, count * sizeof(float));
}

static inline void parity_to_float(const void* const x, float* const f, const size_t count, const int datatype)
{
	if (datatype == CCV_16F)
		ccv_half_precision_to_float((uint16_t*)x, f, count);
	else if (datatype == CCV_16BF)
		ccv_bfloat_to_float((uint16_t*)x, f, count);
	else
		memcpy(f, x, count * sizeof(float));
}

static inline double parity_epsilon(const int datatype)
{
	return datatype == CCV_16F ? 0x1p-10 : (datatype == CCV_16BF ? 0x1p-7 : 0x1p-23);
}

static inline const char* parity_datatype_name(const int datatype)
{
	switch (CCV_GET_DATA_TYPE(datatype))
	{
		case CCV_8U:
			return "8U";
		case CCV_32S:
			return "32S";
		case CCV_32F:
			return "32F";
		case CCV_64S:
			return "64S";
		case CCV_64F:
			return "64F";
		case CCV_16F:
			return "16F";
		case CCV_16BF:
			return "16BF";
		case CCV_QX:
			return "QX";
	}
	return "?";
}

// MARK - Tensors

static inline void parity_get_stride(const int dim[CCV_NNC_MAX_DIM_ALLOC], int stride[CCV_NNC_MAX_DIM_ALLOC])
{
	int i, cstride = 1;
	memset(stride, 0, sizeof(int) * CCV_NNC_MAX_DIM_ALLOC);
	for (i = ccv_nnc_tensor_nd(dim) - 1; i >= 0; i--)
	{
		stride[i] = cstride;
		cstride *= dim[i];
	}
}

static inline ccv_nnc_tensor_param_t parity_device_params(ccv_nnc_tensor_param_t params, const int device_id)
{
	if (device_id < 0)
		return params;
	params.type = CCV_TENSOR_GPU_MEMORY;
	CCV_TENSOR_SET_DEVICE_ID(params.type, device_id);
	return params;
}

// A tensor on GPU (or CPU if the device is -1) that is either dense, or a view with a margin on both ends of every dimension.
typedef struct {
	ccv_nnc_tensor_t* host; // The same memory on CPU, including the margin.
	ccv_nnc_tensor_t* device;
	ccv_nnc_tensor_t* tensor; // What the command gets. Either device, or a view of it.
	int is_view;
	int ofs[CCV_NNC_MAX_DIM_ALLOC];
	int stride[CCV_NNC_MAX_DIM_ALLOC];
} parity_tensor_t;

static inline parity_tensor_t parity_tensor_new(const ccv_nnc_tensor_param_t params, const int is_view, const int device_id)
{
	parity_tensor_t t = {
		.is_view = is_view,
	};
	const int nd = ccv_nnc_tensor_nd(params.dim);
	ccv_nnc_tensor_param_t info = params;
	int i;
	if (is_view)
		for (i = 0; i < nd; i++)
		{
			t.ofs[i] = 1 + (i & 1);
			info.dim[i] = t.ofs[i] + params.dim[i] + 1 + (i == nd - 1);
		}
	parity_get_stride(info.dim, t.stride);
	t.host = ccv_nnc_tensor_new(0, info, 0);
	memset(t.host->data.u8, PARITY_PATTERN, ccv_nnc_tensor_data_size_without_padding(info));
	t.device = ccv_nnc_tensor_new(0, parity_device_params(info, device_id), 0);
	t.tensor = is_view ? (ccv_nnc_tensor_t*)ccv_nnc_tensor_view_new(t.device, parity_device_params(params, device_id), t.ofs, t.stride) : t.device;
	return t;
}

static inline void parity_tensor_free(const parity_tensor_t t)
{
	if (t.is_view)
		ccv_nnc_tensor_view_free((ccv_nnc_tensor_view_t*)t.tensor);
	ccv_nnc_tensor_free(t.device);
	ccv_nnc_tensor_free(t.host);
}

// Copy the elements between t.host and dense memory.
static inline void parity_tensor_copy(const parity_tensor_t t, uint8_t* const host, uint8_t* const dense, const int from_dense)
{
	const int* const dim = t.tensor->info.dim;
	const int nd = ccv_nnc_tensor_nd(dim);
	const size_t size = CCV_GET_DATA_TYPE_SIZE(t.tensor->info.datatype);
	const size_t count = ccv_nnc_tensor_count(t.tensor->info);
	int index[CCV_NNC_MAX_DIM_ALLOC] = {};
	size_t i;
	int j;
	for (i = 0; i < count; i++)
	{
		size_t offset = 0;
		for (j = 0; j < nd; j++)
			offset += (size_t)(t.ofs[j] + index[j]) * t.stride[j];
		if (from_dense)
			memcpy(host + offset * size, dense + i * size, size);
		else
			memcpy(dense + i * size, host + offset * size, size);
		for (j = nd - 1; j >= 0 && ++index[j] == dim[j]; j--)
			index[j] = 0;
	}
}

static inline void parity_tensor_upload(const parity_tensor_t t)
{
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(t.host), TENSOR_LIST(t.device), 0);
}

static inline void parity_tensor_download(const parity_tensor_t t)
{
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(t.device), TENSOR_LIST(t.host), 0);
}

// How many bytes of the margin changed.
static inline long parity_tensor_damage(const parity_tensor_t t)
{
	if (!t.is_view)
		return 0;
	const size_t size = ccv_nnc_tensor_data_size_without_padding(t.host->info);
	const size_t dense_size = ccv_nnc_tensor_data_size_without_padding(t.tensor->info);
	uint8_t* const host = (uint8_t*)ccmalloc(size);
	uint8_t* const dense = (uint8_t*)ccmalloc(dense_size);
	long damage = 0;
	size_t i;
	memcpy(host, t.host->data.u8, size);
	memset(dense, PARITY_PATTERN, dense_size);
	parity_tensor_copy(t, host, dense, 1);
	for (i = 0; i < size; i++)
		damage += host[i] != PARITY_PATTERN;
	ccfree(host);
	ccfree(dense);
	return damage;
}

// How many elements of a dense tensor on CPU, with 32-bit elements, still hold the pattern.
static inline long parity_untouched(const ccv_nnc_tensor_t* const tensor)
{
	const size_t count = ccv_nnc_tensor_count(tensor->info);
	long untouched = 0;
	int pattern;
	size_t i;
	memset(&pattern, PARITY_PATTERN, sizeof(pattern));
	for (i = 0; i < count; i++)
		untouched += tensor->data.i32[i] == pattern;
	return untouched;
}

// MARK - Inputs

static inline ccv_nnc_tensor_param_t parity_reference_params(const parity_in_t* const in)
{
	ccv_nnc_tensor_param_t params = in->info;
	if (in->oihw)
	{
		params.format = CCV_TENSOR_FORMAT_NHWC;
		params.dim[1] = in->info.dim[2];
		params.dim[2] = in->info.dim[3];
		params.dim[3] = in->info.dim[1];
	}
	return params;
}

static inline void parity_oihw_to_ohwi(const int dim[CCV_NNC_MAX_DIM_ALLOC], const float* const a, float* const b)
{
	const int count = dim[2] * dim[3];
	int i, j, k;
	for (i = 0; i < dim[0]; i++)
		for (j = 0; j < dim[1]; j++)
			for (k = 0; k < count; k++)
				b[((size_t)i * count + k) * dim[1] + j] = a[((size_t)i * dim[1] + j) * count + k];
}

static inline ccv_nnc_tensor_param_t parity_input_params(const parity_in_t* const in, const int datatype)
{
	ccv_nnc_tensor_param_t params = in->info;
	if (params.datatype == CCV_32F)
		params.datatype = datatype;
	if (in->qx == PARITY_8I_ROWWISE)
		return ccv_nnc_tensor_8i_rowwise(params);
	if (in->qx & PARITY_8I_ROWWISE_X)
		return ccv_nnc_tensor_8i_rowwise_x(params, in->qx & ~PARITY_8I_ROWWISE_X);
	if (in->qx)
		return ccv_nnc_tensor_palettize(params, in->qx, 1280);
	return params;
}

static inline float parity_random(dsfmt_t* const dsfmt, const float lo, const float hi, const float std)
{
	if (lo < hi)
		return lo + dsfmt_genrand_close_open(dsfmt) * (hi - lo);
	return (std ? std : 1) * sqrt(-2 * log(dsfmt_genrand_open_close(dsfmt))) * cos(2 * M_PI * dsfmt_genrand_open_close(dsfmt));
}

// Fill in both the tensor for the CPU reference and the one on GPU, with the same values.
static inline void parity_input(const parity_in_t* const in, const int datatype, ccv_nnc_tensor_t* const reference, const parity_tensor_t t, dsfmt_t* const dsfmt)
{
	const size_t count = ccv_nnc_tensor_count(in->info);
	size_t i;
	if (in->info.datatype == CCV_32S)
	{
		for (i = 0; i < count; i++)
			reference->data.i32[i] = in->values ? in->values[i] : ccv_min((int)floorf(parity_random(dsfmt, in->lo, in->hi, in->std)), (int)in->hi - 1);
		parity_tensor_copy(t, t.host->data.u8, reference->data.u8, 1);
		parity_tensor_upload(t);
		return;
	}
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * count);
	for (i = 0; i < count; i++)
		values[i] = parity_random(dsfmt, in->lo, in->hi, in->std);
	parity_from_float(values, typed, count, datatype);
	if (in->qx)
	{
		const size_t size = ccv_nnc_tensor_data_size_without_padding(t.host->info);
		const int row_length = in->info.dim[ccv_nnc_tensor_nd(in->info.dim) - 1];
		size_t output_size;
		if (in->qx == PARITY_8I_ROWWISE)
		{
			output_size = ccv_nnc_quantize_8i_rowwise(typed, datatype, CCV_TENSOR_CPU_MEMORY, count, row_length, 0, 0, t.host->data.u8, size);
			ccv_nnc_dequantize_8i_rowwise(t.host->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, size, row_length, typed, count);
		} else if (in->qx & PARITY_8I_ROWWISE_X) {
			output_size = ccv_nnc_quantize_8i_rowwise_x(typed, datatype, CCV_TENSOR_CPU_MEMORY, count, row_length, t.host->info.reserved, 0, 0, 0, 0, t.host->data.u8, size);
			ccv_nnc_dequantize_8i_rowwise_x(t.host->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, size, row_length, t.host->info.reserved, typed, count);
		} else {
			output_size = ccv_nnc_palettize(typed, datatype, CCV_TENSOR_CPU_MEMORY, count, in->qx, t.host->info.reserved, t.host->data.u8, size);
			ccv_nnc_depalettize(t.host->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, size, in->qx, t.host->info.reserved, typed, count);
		}
		assert(output_size == size);
		(void)output_size;
	} else
		parity_tensor_copy(t, t.host->data.u8, typed, 1);
	parity_tensor_upload(t);
	parity_to_float(typed, values, count, datatype);
	if (in->oihw)
		parity_oihw_to_ohwi(in->info.dim, values, reference->data.f32);
	else
		memcpy(reference->data.f32, values, sizeof(float) * count);
	ccfree(values);
	ccfree(typed);
}

// MARK - Compare

// An element can be off by k * epsilon * (|b| + rms(b)), the relative L2 norm of the error by a quarter of k * epsilon.
//
// Measured on a B60 with oneDNN 3.16: matrix multiplications up to 1024x2048x256 in FP32 are at 21 epsilon (L2 at 4.1), in FP16 and
// BF16 at 0.4 (L2 at 0.21) because they accumulate in FP32. Pointwise functions are within 1.1. An accumulator in FP16 over 2048
// values is at 8 (L2 at 5), and should fail.
static inline double parity_tolerance(const int kind, const int datatype)
{
	if (datatype == CCV_32F)
		return kind == PARITY_ACCUM ? 64 : 4;
	return 2;
}

static inline parity_stat_t parity_compare(const float* const a, const float* const b, const size_t count, const int kind, const double tolerance)
{
	parity_stat_t stat = {};
	double error = 0, norm = 0;
	size_t i;
	for (i = 0; i < count; i++)
		if (isfinite(b[i]))
			norm += (double)b[i] * b[i];
	const double rms = sqrt(norm / ccv_max(count, 1));
	for (i = 0; i < count; i++)
	{
		if (!isfinite(a[i]) || !isfinite(b[i]))
		{
			stat.nonfinite += isnan(a[i]) ? !isnan(b[i]) : a[i] != b[i];
			continue;
		}
		const double diff = fabs((double)a[i] - b[i]);
		error += diff * diff;
		stat.max_abs = ccv_max(stat.max_abs, diff);
		stat.max_rel = ccv_max(stat.max_rel, diff / (fabs(b[i]) + rms + 1e-30));
		stat.over += kind == PARITY_EXACT ? diff != 0 : diff > tolerance * (fabs(b[i]) + rms);
	}
	stat.rel_l2 = sqrt(error) / (sqrt(norm) + 1e-30);
	return stat;
}

// MARK - Run

enum {
	PARITY_PASS,
	PARITY_FAIL,
	PARITY_UNSUPPORTED,
};

static inline int parity_run(const parity_op_t* const op, const int datatype, const int views, const int device_id, ccv_nnc_stream_context_t* const stream_context, const uint32_t seed)
{
	ccv_nnc_tensor_param_t input_params[PARITY_MAX_IO] = {};
	ccv_nnc_tensor_param_t output_params[PARITY_MAX_IO] = {};
	ccv_nnc_tensor_t* reference_inputs[PARITY_MAX_IO] = {};
	ccv_nnc_tensor_t* reference_outputs[PARITY_MAX_IO] = {};
	parity_tensor_t inputs[PARITY_MAX_IO] = {};
	parity_tensor_t outputs[PARITY_MAX_IO] = {};
	ccv_nnc_tensor_t* input_tensors[PARITY_MAX_IO] = {};
	ccv_nnc_tensor_t* output_tensors[PARITY_MAX_IO] = {};
	const int is_verbose = !!getenv("PARITY_VERBOSE");
	const int is_inplace = !!(views & PARITY_INPLACE);
	int i;
	char title[256];
	snprintf(title, sizeof(title), "%s, %s on GPU %d%s%s%s%s", op->name, parity_datatype_name(datatype), device_id, (views & PARITY_IN_VIEW) ? ", input views" : "", (views & PARITY_OUT_VIEW) ? ", output views" : "", is_inplace ? ", in place" : "", stream_context ? "" : ", no stream");
	int is_auto = 0;
	for (i = 0; i < op->input_size; i++)
		input_params[i] = parity_reference_params(op->inputs + i);
	for (i = 0; i < op->output_size; i++)
		is_auto = is_auto || !op->outputs[i].dim[0];
	if (is_auto)
		ccv_nnc_hint_tensor_auto(op->cmd, input_params, op->input_size, op->hint, output_params, op->output_size);
	int formats = 0, reference_formats = 0, datatypes = 0;
	for (i = 0; i < op->input_size; i++)
		if (op->inputs[i].info.dim[0])
		{
			formats |= op->inputs[i].info.format;
			reference_formats |= input_params[i].format;
			datatypes |= CCV_GET_DATA_TYPE(parity_input_params(op->inputs + i, datatype).datatype);
		}
	for (i = 0; i < op->output_size; i++)
	{
		if (op->outputs[i].dim[0])
			output_params[i] = op->outputs[i];
		formats |= output_params[i].format;
		reference_formats |= output_params[i].format;
		datatypes |= output_params[i].datatype == CCV_32F ? datatype : output_params[i].datatype;
	}
	if (ccv_nnc_cmd_find_backend(op->cmd, CCV_TENSOR_GPU_MEMORY, formats, datatypes) != PARITY_BACKEND)
	{
		printf("\n\tunsupported: %s", title);
		return PARITY_UNSUPPORTED;
	}
	// ccv_nnc_cmd_exec doesn't check when the backend is given, and pooling on CPU computes nonsense for NCHW.
	if (!op->reference && ccv_nnc_cmd_find_backend(op->cmd, CCV_TENSOR_CPU_MEMORY, reference_formats, CCV_32F) == CCV_NNC_NO_BACKEND)
	{
		printf("\n\tfailed: %s, the reference doesn't take these formats", title);
		return PARITY_FAIL;
	}
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	for (i = 0; i < op->input_size; i++)
	{
		if (!op->inputs[i].info.dim[0])
			continue;
		reference_inputs[i] = ccv_nnc_tensor_new(0, parity_reference_params(op->inputs + i), 0);
		inputs[i] = parity_tensor_new(parity_input_params(op->inputs + i, datatype), (views & PARITY_IN_VIEW) && !op->inputs[i].qx, device_id);
		parity_input(op->inputs + i, datatype, reference_inputs[i], inputs[i], &dsfmt);
		input_tensors[i] = inputs[i].tensor;
	}
	for (i = 0; i < op->output_size; i++)
	{
		reference_outputs[i] = ccv_nnc_tensor_new(0, output_params[i], 0);
		memset(reference_outputs[i]->data.u8, PARITY_PATTERN, ccv_nnc_tensor_data_size_without_padding(output_params[i]));
		if (output_params[i].datatype == CCV_32F)
			output_params[i].datatype = datatype;
		if (i == 0 && is_inplace)
			outputs[i] = inputs[i];
		else {
			outputs[i] = parity_tensor_new(output_params[i], !!(views & PARITY_OUT_VIEW), device_id);
			parity_tensor_upload(outputs[i]);
		}
		output_tensors[i] = outputs[i].tensor;
	}
	ccv_nnc_cmd_t cmd = op->cmd;
	cmd.backend = CCV_NNC_BACKEND_CPU_REF;
	const int reference_status = op->reference ? op->reference(op, reference_inputs, reference_outputs) : ccv_nnc_cmd_exec(cmd, op->hint, op->flags, reference_inputs, op->input_size, reference_outputs, op->output_size, 0);
	cmd.backend = PARITY_BACKEND;
	const int status = ccv_nnc_cmd_exec(cmd, op->hint, op->flags, input_tensors, op->input_size, output_tensors, op->output_size, stream_context);
	if (stream_context)
		ccv_nnc_stream_context_wait(stream_context);
	int is_failed = reference_status != CCV_NNC_EXEC_SUCCESS || status != CCV_NNC_EXEC_SUCCESS;
	if (is_failed)
		printf("\n\tfailed: %s, the command returned %d, the reference returned %d", title, status, reference_status);
	for (i = 0; !is_failed && i < ccv_max(op->compare_size, 1); i++)
	{
		// Some CPU implementations only do the first of a batch, there is nothing to compare with then.
		const long untouched = parity_untouched(reference_outputs[i]);
		if (untouched > 0)
			printf("\n\tfailed: %s, the reference didn't write %ld elements of output %d", title, untouched, i);
		is_failed = untouched > 0;
	}
	for (i = 0; !is_failed && i < ccv_max(op->compare_size, 1); i++)
	{
		const int output_datatype = output_params[i].datatype;
		const size_t count = ccv_nnc_tensor_count(output_params[i]);
		uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * count);
		parity_tensor_download(outputs[i]);
		parity_tensor_copy(outputs[i], outputs[i].host->data.u8, typed, 0);
		const long damage = parity_tensor_damage(outputs[i]);
		parity_stat_t stat = {};
		int is_bad;
		if (output_datatype == CCV_32S)
		{
			size_t j;
			for (j = 0; j < count; j++)
				stat.over += ((int*)typed)[j] != reference_outputs[i]->data.i32[j];
			is_bad = stat.over > 0;
		} else {
			float* const a = (float*)ccmalloc(sizeof(float) * count);
			float* const b = (float*)ccmalloc(sizeof(float) * count);
			const double tolerance = parity_tolerance(op->kind, output_datatype) * (op->k ? op->k : 1) * parity_epsilon(output_datatype);
			parity_to_float(typed, a, count, output_datatype);
			parity_from_float(reference_outputs[i]->data.f32, typed, count, output_datatype);
			parity_to_float(typed, b, count, output_datatype);
			stat = parity_compare(a, b, count, op->kind, tolerance);
			is_bad = stat.over > 0 || stat.nonfinite > 0 || (op->kind != PARITY_EXACT && stat.rel_l2 > tolerance / 4);
			ccfree(a);
			ccfree(b);
		}
		ccfree(typed);
		is_bad = is_bad || damage > 0;
		if (is_bad || is_verbose)
			printf("\n\t%s: %s, output %d: %ld of %ld elements over, %ld not finite, max error %.3g (%.3g epsilon), L2 %.3g epsilon, %ld bytes out of bounds, seed %u", is_bad ? "failed" : "ok", title, i, stat.over, (long)count, stat.nonfinite, stat.max_abs, stat.max_rel / parity_epsilon(output_datatype), stat.rel_l2 / parity_epsilon(output_datatype), damage, seed);
		is_failed = is_failed || is_bad;
	}
	for (i = is_inplace; !is_failed && i < op->input_size; i++)
	{
		if (!inputs[i].host)
			continue;
		const size_t size = ccv_nnc_tensor_data_size_without_padding(inputs[i].host->info);
		uint8_t* const before = (uint8_t*)ccmalloc(size);
		memcpy(before, inputs[i].host->data.u8, size);
		parity_tensor_download(inputs[i]);
		if (memcmp(before, inputs[i].host->data.u8, size) != 0)
		{
			printf("\n\tfailed: %s, the command changed input %d", title, i);
			is_failed = 1;
		}
		ccfree(before);
	}
	for (i = 0; i < op->output_size; i++)
	{
		ccv_nnc_tensor_free(reference_outputs[i]);
		if (i > 0 || !is_inplace)
			parity_tensor_free(outputs[i]);
	}
	for (i = 0; i < op->input_size; i++)
		if (reference_inputs[i])
		{
			ccv_nnc_tensor_free(reference_inputs[i]);
			parity_tensor_free(inputs[i]);
		}
	fflush(stdout); // Keep the order with what the library prints to stderr.
	return is_failed ? PARITY_FAIL : PARITY_PASS;
}

static inline void parity_sweep(const parity_op_t* const op, const uint32_t seed, int* const failed, int* const unsupported)
{
	static const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };
	const char* const filter = getenv("PARITY_FILTER");
	const char* const device = getenv("PARITY_DEVICE");
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	int i, j, views;
	if (filter && !strstr(op->name, filter))
		return;
	for (i = 0; i < device_count; i++)
	{
		if (device && atoi(device) != i)
			continue;
		int stream_type = CCV_STREAM_CONTEXT_GPU;
		CCV_STREAM_SET_DEVICE_ID(stream_type, i);
		ccv_nnc_stream_context_t* const stream_context = ccv_nnc_stream_context_new(stream_type);
		int results[3] = {};
		for (j = 0; j < 3; j++)
		{
			if (op->datatypes && !(op->datatypes & (1 << j)))
				continue;
			for (views = 0; views <= PARITY_VIEWS; views++)
				if (!(views & ~op->views))
					++results[parity_run(op, datatypes[j], views, i, stream_context, seed + views * 101 + j)];
			if (op->views & PARITY_INPLACE)
				++results[parity_run(op, datatypes[j], PARITY_INPLACE, i, stream_context, seed + j)];
			++results[parity_run(op, datatypes[j], 0, i, 0, seed + j)];
		}
		*failed += results[PARITY_FAIL];
		*unsupported += results[PARITY_UNSUPPORTED];
		ccv_nnc_stream_context_free(stream_context);
	}
}

#define NHWC(...) CPU_TENSOR_NHWC(32F, __VA_ARGS__)
#define NCHW(...) CPU_TENSOR_NCHW(32F, __VA_ARGS__)
#define IN(params, ...) { .info = params, ##__VA_ARGS__ }

// A combination that the backend doesn't register is a skip, never a pass.
#define PARITY_CASE(desc, ...) \
TEST_CASE(desc) \
{ \
	const parity_op_t __ops__[] = { __VA_ARGS__ }; \
	const char* const __seed__ = getenv("PARITY_SEED"); \
	int __i__, __failed__ = 0, __unsupported__ = 0; \
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0); \
	for (__i__ = 0; __i__ < sizeof(__ops__) / sizeof(__ops__[0]); __i__++) \
		parity_sweep(__ops__ + __i__, (__seed__ ? atoi(__seed__) : 20) + __i__ * 7919, &__failed__, &__unsupported__); \
	REQUIRE_EQ(__failed__, 0, "%d combinations differ from the reference", __failed__); \
	GUARD_ELSE_RETURN(__unsupported__ == 0); \
}

#endif
