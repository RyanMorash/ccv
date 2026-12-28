#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"
#include <limits.h>

// INDEX_SELECT, SORT, PARTITION, UNIQUE_CONSECUTIVE and SCATTER_ADD.

TEST_SETUP()
{
	ccv_nnc_init();
}

#define INT(...) CPU_TENSOR_NHWC(32S, __VA_ARGS__)

// MARK - INDEX_SELECT

#define INDEX_SELECT(_name, _rows, _cols, _count, ...) { .name = _name, .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(_rows, _cols)), IN(INT(_count), 0, _rows) }, .output_size = 1, .outputs = { NHWC(_count, _cols) }, .kind = PARITY_EXACT, ##__VA_ARGS__ }

PARITY_CASE("parity index select",
	INDEX_SELECT("index select", 512, 96, 77, .views = PARITY_VIEWS),
	INDEX_SELECT("index select 4096 columns", 1000, 4096, 256, .views = PARITY_VIEWS),
	INDEX_SELECT("index select an odd number of columns", 300, 131, 1001, .views = PARITY_VIEWS),
	INDEX_SELECT("index select half of a vector", 300, 132, 1001, .views = PARITY_VIEWS),
	INDEX_SELECT("index select one column", 5000, 1, 10007, .views = PARITY_VIEWS),
	INDEX_SELECT("index select one row", 1, 64, 5, .views = PARITY_VIEWS),
	{ .name = "index select in one dimension", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(8704)), IN(INT(8704), 0, 8704) }, .output_size = 1, .outputs = { NHWC(8704) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "index select with NCHW", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NCHW(512, 96)), IN(CPU_TENSOR_NCHW(32S, 77), 0, 512) }, .output_size = 1, .outputs = { NCHW(77, 96) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "index select integers", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(INT(512, 33), -1000, 1000), IN(INT(77), 0, 512) }, .output_size = 1, .outputs = { INT(77, 33) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .datatypes = PARITY_32F },
	{ .name = "index select with the output of tensor auto", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(512, 96)), IN(INT(77), 0, 512) }, .output_size = 1, .kind = PARITY_EXACT })

PARITY_CASE("parity index select between rows",
	{ .name = "index select with a floating point index", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(512, 96)), IN(NHWC(777), 0, 512) }, .output_size = 1, .outputs = { NHWC(777, 96) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .datatypes = PARITY_32F },
	{ .name = "index select with a floating point index in one dimension", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(3)), IN(NHWC(1001), 0, 3) }, .output_size = 1, .outputs = { NHWC(1001) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .datatypes = PARITY_32F })

// The CPU decoder truncates to 16-bit, the mean error of that is half of an epsilon.
PARITY_CASE("parity index select from quantized rows",
	{ .name = "index select with an 8-bit palette", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(512, 96), .qx = 8), IN(INT(77), 0, 512) }, .output_size = 1, .outputs = { NHWC(77, 96) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "index select with row-wise int8", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(300, 2048), .qx = PARITY_8I_ROWWISE), IN(INT(256), 0, 300) }, .output_size = 1, .outputs = { NHWC(256, 2048) }, .kind = PARITY_POINTWISE, .k = 2, .views = PARITY_VIEWS },
	{ .name = "index select with row-wise int8, an odd number of columns", .cmd = CMD_INDEX_SELECT_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(300, 131), .qx = PARITY_8I_ROWWISE), IN(INT(1001), 0, 300) }, .output_size = 1, .outputs = { NHWC(1001, 131) }, .kind = PARITY_POINTWISE, .k = 2, .views = PARITY_VIEWS })

enum {
	PACKED = 0x1000 // OR the format, see CCV_NNC_QX_8I_ROWWISE_Q4_K.
};

static ccv_nnc_stream_context_t* _stream_new(const int device_id)
{
	int type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(type, device_id);
	return ccv_nnc_stream_context_new(type);
}

// Select rows out of a table in any format, compare with what the CPU decodes. Rows for an index that is out of range have to be 0.
// Returns how many elements are wrong, -1 if the command failed.
static long _index_select(const int device_id, ccv_nnc_stream_context_t* const stream_context, const int datatype, const int qx, const int rows, const int cols, const int count, const int has_out_of_range, const int is_view)
{
	ccv_nnc_tensor_param_t table_params = cols > 0 ? CPU_TENSOR_NHWC(32F, rows, cols) : CPU_TENSOR_NHWC(32F, rows);
	table_params.datatype = datatype;
	ccv_nnc_tensor_param_t output_params = table_params;
	output_params.dim[0] = count;
	const int row_length = cols > 0 ? cols : rows;
	const int row_size = ccv_max(cols, 1);
	const size_t table_count = (size_t)rows * row_size;
	const size_t output_count = (size_t)count * row_size;
	const size_t size = CCV_GET_DATA_TYPE_SIZE(datatype);
	float* const values = (float*)ccmalloc(sizeof(float) * ccv_max(table_count, output_count) * 2);
	uint8_t* const dense = (uint8_t*)ccmalloc(size * table_count);
	uint8_t* const output = (uint8_t*)cccalloc(output_count, size);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 11);
	size_t i;
	for (i = 0; i < table_count; i++)
		values[i] = parity_random(&dsfmt, 0, 0, 1);
	if (datatype == CCV_32S)
		for (i = 0; i < table_count; i++)
			((int*)dense)[i] = (int)(values[i] * 1000);
	else
		parity_from_float(values, dense, table_count, datatype);
	const ccv_nnc_tensor_param_t qx_params = qx == 0 ? table_params : (qx == PARITY_8I_ROWWISE ? ccv_nnc_tensor_8i_rowwise(table_params) : ((qx & PACKED) ? ccv_nnc_tensor_8i_rowwise_x(table_params, qx & ~PACKED) : ccv_nnc_tensor_palettize(table_params, qx, 1280)));
	const parity_tensor_t a = parity_tensor_new(qx_params, is_view && !qx, device_id);
	const size_t qx_size = ccv_nnc_tensor_data_size_without_padding(qx_params);
	size_t written = qx_size;
	if (qx == 0)
		parity_tensor_copy(a, a.host->data.u8, dense, 1);
	else if (qx == PARITY_8I_ROWWISE) {
		written = ccv_nnc_quantize_8i_rowwise(dense, datatype, CCV_TENSOR_CPU_MEMORY, table_count, row_length, 0, 0, a.host->data.u8, qx_size);
		ccv_nnc_dequantize_8i_rowwise(a.host->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, qx_size, row_length, dense, table_count);
	} else if (qx & PACKED) {
		written = ccv_nnc_quantize_8i_rowwise_x(dense, datatype, CCV_TENSOR_CPU_MEMORY, table_count, row_length, qx & ~PACKED, 0, 0, 0, 0, a.host->data.u8, qx_size);
		ccv_nnc_dequantize_8i_rowwise_x(a.host->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, qx_size, row_length, qx & ~PACKED, dense, table_count);
	} else {
		// This writes codes for a multiple of 8 elements, the tensor only has space for as many as there are.
		uint8_t* const palettized = (uint8_t*)ccmalloc(qx_size + 8);
		(void)ccv_nnc_palettize(dense, datatype, CCV_TENSOR_CPU_MEMORY, table_count, qx, 1280, palettized, qx_size + 8);
		ccv_nnc_depalettize(palettized, datatype, CCV_TENSOR_CPU_MEMORY, qx_size, qx, 1280, dense, table_count);
		memcpy(a.host->data.u8, palettized, qx_size);
		ccfree(palettized);
	}
	const parity_tensor_t indices = parity_tensor_new(CPU_TENSOR_NHWC(32S, count), is_view, device_id);
	const parity_tensor_t b = parity_tensor_new(output_params, is_view, device_id);
	int* const index = (int*)ccmalloc(sizeof(int) * count);
	const int out_of_range[] = { -1, rows, INT_MIN, INT_MAX, rows + 1, -rows };
	for (i = 0; i < count; i++)
	{
		index[i] = has_out_of_range && i % 3 == 1 ? out_of_range[i / 3 % 6] : ccv_min((int)(dsfmt_genrand_close_open(&dsfmt) * rows), rows - 1);
		if (index[i] >= 0 && index[i] < rows)
			memcpy(output + i * row_size * size, dense + (size_t)index[i] * row_size * size, row_size * size);
	}
	if (count > 2 && !has_out_of_range)
	{
		index[count - 1] = rows - 1; // Certainly have the last one.
		memcpy(output + (size_t)(count - 1) * row_size * size, dense + (size_t)(rows - 1) * row_size * size, row_size * size);
	}
	parity_tensor_copy(indices, indices.host->data.u8, (uint8_t*)index, 1);
	parity_tensor_upload(a);
	parity_tensor_upload(indices);
	parity_tensor_upload(b);
	const int status = ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor, indices.tensor), TENSOR_LIST(b.tensor), stream_context);
	if (stream_context)
		ccv_nnc_stream_context_wait(stream_context);
	parity_tensor_download(b);
	uint8_t* const actual = (uint8_t*)ccmalloc(size * output_count);
	parity_tensor_copy(b, b.host->data.u8, actual, 0);
	long wrong = parity_tensor_damage(b);
	if (qx == 0 || (qx > 0 && !(qx & PACKED))) // Nothing is computed.
		for (i = 0; i < output_count; i++)
			wrong += memcmp(actual + i * size, output + i * size, size) != 0;
	else {
		// The CPU decoders truncate to 16-bit.
		parity_to_float(actual, values, output_count, datatype);
		parity_to_float(output, values + output_count, output_count, datatype);
		for (i = 0; i < output_count; i++)
			wrong += !(fabsf(values[i] - values[output_count + i]) <= 1.001 * parity_epsilon(datatype) * fabsf(values[output_count + i]));
	}
	parity_tensor_free(a);
	parity_tensor_free(indices);
	parity_tensor_free(b);
	ccfree(values);
	ccfree(dense);
	ccfree(output);
	ccfree(actual);
	ccfree(index);
	return status == CCV_NNC_EXEC_SUCCESS && written == qx_size ? wrong : -1;
}

TEST_CASE("index select from tables of every format, with indices that are out of range")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_INDEX_SELECT_FORWARD, PARITY_BACKEND));
	const int formats[] = { 0, PARITY_8I_ROWWISE, 4, 5, 6, 7, 8, PACKED | CCV_NNC_QX_8I_ROWWISE_Q2_K, PACKED | CCV_NNC_QX_8I_ROWWISE_Q3_K, PACKED | CCV_NNC_QX_8I_ROWWISE_Q4_K, PACKED | CCV_NNC_QX_8I_ROWWISE_Q5_K, PACKED | CCV_NNC_QX_8I_ROWWISE_Q6_K,
		PACKED | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 | CCV_NNC_QX_8I_ROWWISE_Q2_K, PACKED | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 | CCV_NNC_QX_8I_ROWWISE_Q3_K, PACKED | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 | CCV_NNC_QX_8I_ROWWISE_Q4_K, PACKED | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 | CCV_NNC_QX_8I_ROWWISE_Q5_K, PACKED | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 | CCV_NNC_QX_8I_ROWWISE_Q6_K };
	const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF, CCV_32S };
	const int shapes[][3] = { { 47, 256, 23 }, { 37, 131, 19 }, { 33, 7, 100 }, { 65, 1, 300 }, { 1500, 0, 700 }, { 1, 40, 4 }, { 200, 1032, 1 }, { 19, 1280, 37 } }; // Rows, columns, count.
	int device_id, i, j, k, l;
	for (device_id = 0; device_id < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); device_id++)
	{
		ccv_nnc_stream_context_t* const stream_context = _stream_new(device_id);
		for (i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
			for (j = 0; j < 4; j++)
				for (k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++)
				{
					if (formats[i] > 0 && (formats[i] & PACKED) && (formats[i] & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) && shapes[k][1] % 256 != 0)
						continue; // These always have rows of a multiple of 256.
					if ((formats[i] && datatypes[j] == CCV_32S) || (shapes[k][1] == 0 && (formats[i] < 0 || (formats[i] & PACKED)))) // One dimension has no rows.
						continue;
					for (l = 0; l < 8; l++)
						REQUIRE_EQ(_index_select(device_id, (l & 4) ? 0 : stream_context, datatypes[j], formats[i], shapes[k][0], shapes[k][1], shapes[k][2], l & 1, l & 2), 0, "GPU %d, format %d, data type %x, table %dx%d, %d rows, %s, %s", device_id, formats[i], datatypes[j], shapes[k][0], shapes[k][1], shapes[k][2], (l & 1) ? "some out of range" : "all in range", (l & 2) ? "views" : "dense");
				}
		// The token embedding of Qwen 3.5, with fewer tokens.
		REQUIRE_EQ(_index_select(device_id, stream_context, CCV_16F, PACKED | CCV_NNC_QX_8I_ROWWISE_Q5_K, 1024, 4096, 300, 1, 0), 0, "GPU %d, Q5_K 1024x4096", device_id);
		ccv_nnc_stream_context_free(stream_context);
	}
}

TEST_CASE("index select between rows in every data type, with indices that are out of range")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_INDEX_SELECT_FORWARD, PARITY_BACKEND));
	enum { rows = 9, cols = 5, count = 12 };
	const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };
	const float index[count] = { 0, 0.5, 7.25, 8, 8.75, -0.5, -1, 9, NAN, INFINITY, -1e30, 3e9 };
	int device_id, i, j, k;
	for (device_id = 0; device_id < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); device_id++)
		for (i = 0; i < 3; i++)
		{
			ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, rows, cols);
			params.datatype = datatypes[i];
			const parity_tensor_t a = parity_tensor_new(params, 0, device_id);
			params.dim[0] = count;
			const parity_tensor_t b = parity_tensor_new(params, 0, device_id);
			const parity_tensor_t indices = parity_tensor_new(CPU_TENSOR_NHWC(32F, count), 0, device_id);
			float values[rows * cols];
			for (j = 0; j < rows * cols; j++)
				values[j] = j;
			parity_from_float(values, a.host->data.u8, rows * cols, datatypes[i]);
			memcpy(indices.host->data.f32, index, sizeof(index));
			parity_tensor_upload(a);
			parity_tensor_upload(indices);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor, indices.tensor), TENSOR_LIST(b.tensor), 0), CCV_NNC_EXEC_SUCCESS, "the command should run");
			parity_tensor_download(b);
			float output[count * cols];
			parity_to_float(b.host->data.u8, output, count * cols, datatypes[i]);
			for (j = 0; j < count; j++)
				for (k = 0; k < cols; k++)
				{
					const int is_valid = index[j] > -1 && index[j] < rows;
					const float expected = is_valid ? ccv_min(index[j], rows - 1) * cols + k : 0;
					REQUIRE_EQ_WITH_TOLERANCE(output[j * cols + k], expected, 1e-5, "GPU %d, data type %x, index %g", device_id, datatypes[i], index[j]);
				}
			parity_tensor_free(a);
			parity_tensor_free(b);
			parity_tensor_free(indices);
		}
}

TEST_CASE("index select returns invalid for what it doesn't support")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_INDEX_SELECT_FORWARD, PARITY_BACKEND));
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 4), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 512), 0);
	ccv_nnc_tensor_t* const b_wrong = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 4, 512), 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 16, 512), 0);
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_IQ2_S, CCV_NNC_QX_8I_ROWWISE_NVFP4, CCV_NNC_QX_8I_ROWWISE_TMCQ_N16, CCV_NNC_QX_8I_ROWWISE_IQ2_S | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, CCV_NNC_QX_8I_ROWWISE_NVFP4 | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256 };
	int i;
	for (i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
	{
		ccv_nnc_tensor_t* const q = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 16F, 16, 512), formats[i]), 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(q, indices), TENSOR_LIST(b), 0), CCV_NNC_EXEC_INVALID, "format %x is not supported", formats[i]);
		ccv_nnc_tensor_free(q);
	}
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices), TENSOR_LIST(b_wrong), 0), CCV_NNC_EXEC_INVALID, "the output has to be of the same data type");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(b_wrong);
	ccv_nnc_tensor_free(indices);
}

// MARK - SORT and PARTITION

typedef struct {
	int datatype;
	int descending;
	float f32;
	int i32;
	int index;
} _element_t;

static int _compare_elements(const void* const x, const void* const y)
{
	const _element_t* const a = (const _element_t*)x;
	const _element_t* const b = (const _element_t*)y;
	int order;
	if (a->datatype == CCV_32S)
		order = (a->i32 > b->i32) - (a->i32 < b->i32);
	else if (isnan(a->f32) || isnan(b->f32))
		order = !!isnan(a->f32) - !!isnan(b->f32);
	else
		order = (a->f32 > b->f32) - (a->f32 < b->f32);
	if (order != 0)
		return a->descending ? -order : order;
	return a->index - b->index;
}

// A stable sort of any number of dimensions, the output has the first ones along the axis. The CPU implementations are not stable.
static int _stable_sort(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	const ccv_nnc_tensor_t* const a = inputs[0];
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	const int is_sort = op->cmd.cmd == CCV_NNC_SORT_FORWARD;
	const int axis = nd == 1 ? 0 : (is_sort ? op->cmd.info.sort.along_axis : op->cmd.info.partition.along_axis);
	const int descending = is_sort ? op->cmd.info.sort.descending : op->cmd.info.partition.descending;
	const int length = a->info.dim[axis];
	const int kth = outputs[0]->info.dim[axis];
	size_t runs = 1, stride = 1;
	int i;
	for (i = 0; i < nd; i++)
		if (i < axis)
			runs *= a->info.dim[i];
		else if (i > axis)
			stride *= a->info.dim[i];
	_element_t* const elements = (_element_t*)ccmalloc(sizeof(_element_t) * length);
	size_t j, k;
	for (j = 0; j < runs; j++)
		for (k = 0; k < stride; k++)
		{
			for (i = 0; i < length; i++)
			{
				const size_t offset = (j * length + i) * stride + k;
				elements[i] = (_element_t){ .datatype = a->info.datatype, .descending = descending, .f32 = a->data.f32[offset], .i32 = a->data.i32[offset], .index = i };
			}
			qsort(elements, length, sizeof(_element_t), _compare_elements);
			for (i = 0; i < kth; i++)
			{
				const size_t offset = (j * kth + i) * stride + k;
				outputs[0]->data.i32[offset] = elements[i].i32;
				outputs[1]->data.i32[offset] = elements[i].index;
			}
		}
	ccfree(elements);
	return CCV_NNC_EXEC_SUCCESS;
}

#define SORT(_name, _descending, _length, ...) { .name = _name, .cmd = CMD_SORT_FORWARD(0, _descending), .input_size = 1, .inputs = { IN(NHWC(_length)) }, .output_size = 2, .outputs = { NHWC(_length), INT(_length) }, .compare_size = 2, .kind = PARITY_EXACT, ##__VA_ARGS__ }

// Even in FP32, two of the random values can be the same, and the CPU backend puts these in any order. Hence, the reference is a stable sort.
PARITY_CASE("parity sort",
	SORT("sort 10007", 0, 10007, .datatypes = PARITY_32F, .reference = _stable_sort),
	SORT("sort 4096 descending", 1, 4096, .datatypes = PARITY_32F, .reference = _stable_sort))

PARITY_CASE("parity sort is stable",
	SORT("stable sort 1", 0, 1, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 2", 1, 2, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 16", 0, 16, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 17", 1, 17, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 1000", 0, 1000, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 4095", 0, 4095, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 4096", 1, 4096, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 4097", 0, 4097, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 8192", 0, 8192, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 8193", 1, 8193, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 100003", 0, 100003, .views = PARITY_VIEWS, .reference = _stable_sort),
	SORT("stable sort 1048577", 1, 1048577, .reference = _stable_sort),
	{ .name = "stable sort experts", .cmd = CMD_SORT_FORWARD(0, 0), .input_size = 1, .inputs = { IN(INT(8960), 0, 4) }, .output_size = 2, .outputs = { INT(8960), INT(8960) }, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .datatypes = PARITY_32F, .reference = _stable_sort },
	{ .name = "stable sort integers, descending", .cmd = CMD_SORT_FORWARD(0, 1), .input_size = 1, .inputs = { IN(INT(33333), -100, 100) }, .output_size = 2, .outputs = { INT(33333), INT(33333) }, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .datatypes = PARITY_32F, .reference = _stable_sort },
	{ .name = "stable sort the last axis", .cmd = CMD_SORT_FORWARD(1, 1), .input_size = 1, .inputs = { IN(NHWC(1000, 4)) }, .output_size = 2, .outputs = { NHWC(1000, 4), INT(1000, 4) }, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _stable_sort },
	{ .name = "stable sort the first axis", .cmd = CMD_SORT_FORWARD(0, 0), .input_size = 1, .inputs = { IN(NHWC(5000, 7)) }, .output_size = 2, .outputs = { NHWC(5000, 7), INT(5000, 7) }, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _stable_sort },
	{ .name = "stable sort the middle axis", .cmd = CMD_SORT_FORWARD(1, 0), .input_size = 1, .inputs = { IN(NHWC(9, 77, 13)) }, .output_size = 2, .outputs = { NHWC(9, 77, 13), INT(9, 77, 13) }, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _stable_sort })

TEST_CASE("sort and partition NaN, infinity and signed zeros")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SORT_FORWARD, PARITY_BACKEND) && ccv_nnc_cmd_ok(CCV_NNC_PARTITION_FORWARD, PARITY_BACKEND));
	enum { count = 13 };
	const float values[count] = { 0, -NAN, 1, -INFINITY, -0.f, NAN, 1e-40, INFINITY, -1e-40, 0, -1, -0.f, NAN };
	int device_id, i, j, descending;
	for (device_id = 0; device_id < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); device_id++)
		for (descending = 0; descending < 2; descending++)
			for (j = 0; j < 2; j++)
			{
				const int kth = j ? 4 : count;
				const parity_op_t op = { .cmd = j ? CMD_PARTITION_FORWARD(4, 0, descending) : CMD_SORT_FORWARD(0, descending) };
				const parity_tensor_t a = parity_tensor_new(NHWC(count), 0, device_id);
				const parity_tensor_t b = parity_tensor_new(NHWC(kth), 0, device_id);
				const parity_tensor_t indices = parity_tensor_new(INT(kth), 0, device_id);
				ccv_nnc_tensor_t* const bt = ccv_nnc_tensor_new(0, NHWC(kth), 0);
				ccv_nnc_tensor_t* const indicest = ccv_nnc_tensor_new(0, INT(kth), 0);
				memcpy(a.host->data.f32, values, sizeof(values));
				parity_tensor_upload(a);
				ccv_nnc_tensor_t* const expected[] = { bt, indicest };
				_stable_sort(&op, &a.host, expected);
				REQUIRE_EQ(ccv_nnc_cmd_exec(op.cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor), TENSOR_LIST(b.tensor, indices.tensor), 0), CCV_NNC_EXEC_SUCCESS, "the command should run");
				parity_tensor_download(b);
				parity_tensor_download(indices);
				for (i = 0; i < kth; i++)
				{
					REQUIRE_EQ(indices.host->data.i32[i], indicest->data.i32[i], "GPU %d, index %d, descending %d, kth %d", device_id, i, descending, kth);
					REQUIRE_EQ(b.host->data.i32[i], bt->data.i32[i], "GPU %d, the bits of %d, descending %d, kth %d", device_id, i, descending, kth);
				}
				parity_tensor_free(a);
				parity_tensor_free(b);
				parity_tensor_free(indices);
				ccv_nnc_tensor_free(bt);
				ccv_nnc_tensor_free(indicest);
			}
}

#define PARTITION(_name, _kth, _descending, _length, ...) { .name = _name, .cmd = CMD_PARTITION_FORWARD(_kth, 0, _descending), .input_size = 1, .inputs = { IN(NHWC(_length)) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, ##__VA_ARGS__ }

PARITY_CASE("parity partition",
	PARTITION("the smallest", 1, 0, 10000, .datatypes = PARITY_32F),
	PARTITION("the largest", 1, 1, 10000, .datatypes = PARITY_32F),
	PARTITION("the largest 100", 100, 1, 10000, .datatypes = PARITY_32F))

PARITY_CASE("parity partition is stable",
	{ .name = "route to 2 of 4 experts", .cmd = CMD_PARTITION_FORWARD(2, 1, 1), .input_size = 1, .inputs = { IN(NHWC(4480, 4), 0, 1) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _stable_sort },
	{ .name = "route to 1 of 4 experts", .cmd = CMD_PARTITION_FORWARD(1, 1, 1), .input_size = 1, .inputs = { IN(NCHW(4480, 4), 0, 1) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _stable_sort },
	{ .name = "the smallest 2 of the middle axis", .cmd = CMD_PARTITION_FORWARD(2, 1, 0), .input_size = 1, .inputs = { IN(NHWC(33, 21, 15)) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _stable_sort },
	{ .name = "the largest 5 of the first axis, integers", .cmd = CMD_PARTITION_FORWARD(5, 0, 1), .input_size = 1, .inputs = { IN(INT(6000, 9), 0, 100) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .datatypes = PARITY_32F, .reference = _stable_sort },
	{ .name = "more than there are", .cmd = CMD_PARTITION_FORWARD(9, 1, 1), .input_size = 1, .inputs = { IN(NHWC(100, 4)) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _stable_sort },
	PARTITION("the smallest 3 of 4097", 3, 0, 4097, .views = PARITY_VIEWS, .reference = _stable_sort),
	PARTITION("the largest 1024 of 20000", 1024, 1, 20000, .views = PARITY_VIEWS, .reference = _stable_sort),
	PARTITION("the largest 1025 of 20000", 1025, 1, 20000, .views = PARITY_VIEWS, .reference = _stable_sort),
	PARTITION("the smallest 7000 of 20000", 7000, 0, 20000, .views = PARITY_VIEWS, .reference = _stable_sort),
	PARTITION("the largest 40 of 1000000, in several steps", 40, 1, 1000000, .reference = _stable_sort))

// MARK - UNIQUE_CONSECUTIVE

#define UNIQUE(_name, _bincount, _params, _lo, _hi, ...) { .name = _name, .cmd = CMD_UNIQUE_CONSECUTIVE_FORWARD(_bincount), .input_size = 1, .inputs = { IN(_params, _lo, _hi) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, ##__VA_ARGS__ }

PARITY_CASE("parity unique consecutive",
	UNIQUE("unique consecutive, all distinct", 0, NHWC(1000), 0, 0, .views = PARITY_VIEWS),
	UNIQUE("unique consecutive, one element", 0, INT(1), 0, 9, .views = PARITY_VIEWS, .datatypes = PARITY_32F),
	UNIQUE("unique consecutive, 0 or 1", 0, INT(5000), 0, 2, .views = PARITY_VIEWS, .datatypes = PARITY_32F),
	UNIQUE("unique consecutive, more than what fits", 4, INT(8960), 0, 4, .views = PARITY_VIEWS, .datatypes = PARITY_32F),
	UNIQUE("unique consecutive, all the same", 4, INT(8960), 7, 7.5, .views = PARITY_VIEWS, .datatypes = PARITY_32F),
	UNIQUE("unique consecutive, 16384", 0, INT(16384), 0, 3, .views = PARITY_VIEWS, .datatypes = PARITY_32F),
	UNIQUE("unique consecutive, 16385", 0, INT(16385), 0, 3, .views = PARITY_VIEWS, .datatypes = PARITY_32F),
	UNIQUE("unique consecutive, 300007", 0, INT(300007), 0, 3, .views = PARITY_VIEWS, .datatypes = PARITY_32F),
	UNIQUE("unique consecutive, 300007 with 100 at most", 100, NHWC(300007), 0, 0, .views = PARITY_VIEWS),
	{ .name = "unique consecutive, more space than elements", .cmd = CMD_UNIQUE_CONSECUTIVE_FORWARD(0), .input_size = 1, .inputs = { IN(INT(10), 0, 2) }, .output_size = 2, .outputs = { INT(300), INT(300) }, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .datatypes = PARITY_32F })

// MARK - SCATTER_ADD

// The CPU implementation starts threads for each row, that takes minutes for many small ones.
static int _scatter_add(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	const int cols = ccv_max(inputs[0]->info.dim[1], 1);
	int i, j;
	memset(outputs[0]->data.f32, 0, sizeof(float) * ccv_nnc_tensor_count(outputs[0]->info));
	for (i = 0; i < inputs[0]->info.dim[0]; i++)
		for (j = 0; j < cols; j++)
			outputs[0]->data.f32[inputs[1]->data.i32[i] * cols + j] += inputs[0]->data.f32[(size_t)i * cols + j];
	return CCV_NNC_EXEC_SUCCESS;
}

#define SCATTER_ADD(_name, _rows, _cols, _output_rows, ...) { .name = _name, .cmd = CMD_SCATTER_ADD_FORWARD(_output_rows, 0), .input_size = 2, .inputs = { IN(NHWC(_rows, _cols)), IN(INT(_rows), 0, _output_rows) }, .output_size = 1, .outputs = { NHWC(_output_rows, _cols) }, .kind = PARITY_ACCUM, ##__VA_ARGS__ }

PARITY_CASE("parity scatter add",
	SCATTER_ADD("scatter add", 77, 64, 16, .views = PARITY_VIEWS),
	SCATTER_ADD("scatter add 2 experts for each token", 8960, 320, 4480, .views = PARITY_VIEWS, .reference = _scatter_add),
	SCATTER_ADD("scatter add an odd number of columns", 1001, 131, 300, .views = PARITY_VIEWS),
	SCATTER_ADD("scatter add to rows that are mostly empty", 5, 132, 300, .views = PARITY_VIEWS),
	SCATTER_ADD("scatter add everything to one row", 5000, 16, 1, .views = PARITY_VIEWS, .reference = _scatter_add),
	SCATTER_ADD("scatter add more rows than a kernel takes", 300007, 4, 2, .views = PARITY_VIEWS, .reference = _scatter_add),
	SCATTER_ADD("scatter add more rows than a kernel takes, 3 columns", 262145, 3, 1, .views = PARITY_VIEWS, .reference = _scatter_add),
	{ .name = "scatter add in one dimension", .cmd = CMD_SCATTER_ADD_FORWARD(100, 0), .input_size = 2, .inputs = { IN(NCHW(10007)), IN(CPU_TENSOR_NCHW(32S, 10007), 0, 100) }, .output_size = 1, .outputs = { NCHW(100) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _scatter_add },
	{ .name = "scatter add with an addend", .cmd = CMD_SCATTER_ADD_FORWARD(100, 0), .input_size = 3, .inputs = { IN(NHWC(333, 64)), IN(INT(333), 0, 100), IN(NHWC(100, 64)) }, .output_size = 1, .outputs = { NHWC(100, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "scatter add with a gated addend", .cmd = CMD_SCATTER_ADD_FORWARD(100, 0), .input_size = 4, .inputs = { IN(NHWC(333, 64)), IN(INT(333), 0, 100), IN(NHWC(100, 64)), IN(NHWC(100, 1)) }, .output_size = 1, .outputs = { NHWC(100, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "scatter add with a gated addend, 33 columns", .cmd = CMD_SCATTER_ADD_FORWARD(100, 0), .input_size = 4, .inputs = { IN(NHWC(333, 33)), IN(INT(333), 0, 100), IN(NHWC(100, 33)), IN(NHWC(100)) }, .output_size = 1, .outputs = { NHWC(100, 33) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

TEST_CASE("scatter add propagates NaN and infinity to the rows they are added to")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, PARITY_BACKEND));
	enum { rows = 4, cols = 8, output_rows = 3 };
	const int index[rows] = { 0, 0, 2, 2 };
	const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };
	int device_id, i, j;
	for (device_id = 0; device_id < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); device_id++)
		for (j = 0; j < 3; j++)
		{
			ccv_nnc_tensor_param_t params = NHWC(rows, cols);
			params.datatype = datatypes[j];
			const parity_tensor_t a = parity_tensor_new(params, 0, device_id);
			params.dim[0] = output_rows;
			const parity_tensor_t b = parity_tensor_new(params, 0, device_id);
			const parity_tensor_t indices = parity_tensor_new(INT(rows), 0, device_id);
			float values[rows * cols];
			for (i = 0; i < rows * cols; i++)
				values[i] = 1;
			values[0] = NAN;
			values[1] = INFINITY;
			values[2 * cols + 2] = INFINITY;
			values[3 * cols + 2] = -INFINITY;
			parity_from_float(values, a.host->data.u8, rows * cols, datatypes[j]);
			memcpy(indices.host->data.i32, index, sizeof(index));
			parity_tensor_upload(a);
			parity_tensor_upload(indices);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor, indices.tensor), TENSOR_LIST(b.tensor), 0), CCV_NNC_EXEC_SUCCESS, "the command should run");
			parity_tensor_download(b);
			float output[output_rows * cols];
			parity_to_float(b.host->data.u8, output, output_rows * cols, datatypes[j]);
			for (i = 0; i < output_rows * cols; i++)
				if (i == 0 || i == 2 * cols + 2)
					{ REQUIRE(isnan(output[i]), "GPU %d, data type %x, element %d should be NaN", device_id, datatypes[j], i); }
				else if (i == 1)
					{ REQUIRE(isinf(output[i]) && output[i] > 0, "GPU %d, data type %x, element %d should be infinity", device_id, datatypes[j], i); }
				else
					{ REQUIRE_EQ(output[i], i / cols == 1 ? 0 : 2, "GPU %d, data type %x, element %d", device_id, datatypes[j], i); }
			parity_tensor_free(a);
			parity_tensor_free(b);
			parity_tensor_free(indices);
		}
}

TEST_CASE("scatter add leaves out indices that are out of range, and can have the addend in place")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, PARITY_BACKEND));
	enum { rows = 6, cols = 8, output_rows = 3 };
	const int index[rows] = { 2, -1, 0, output_rows, INT_MIN, 2 };
	int device_id, i, j;
	for (device_id = 0; device_id < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); device_id++)
		for (j = 0; j < 2; j++)
		{
			const parity_tensor_t a = parity_tensor_new(NHWC(rows, cols), 0, device_id);
			const parity_tensor_t indices = parity_tensor_new(INT(rows), 0, device_id);
			const parity_tensor_t b = parity_tensor_new(NHWC(output_rows, cols), 0, device_id);
			for (i = 0; i < rows * cols; i++)
				a.host->data.f32[i] = i;
			for (i = 0; i < output_rows * cols; i++)
				b.host->data.f32[i] = 1000 * i;
			memcpy(indices.host->data.i32, index, sizeof(index));
			parity_tensor_upload(a);
			parity_tensor_upload(indices);
			parity_tensor_upload(b);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor, indices.tensor, j ? b.tensor : 0), TENSOR_LIST(b.tensor), 0), CCV_NNC_EXEC_SUCCESS, "the command should run");
			parity_tensor_download(b);
			for (i = 0; i < output_rows * cols; i++)
			{
				const int col = i % cols;
				const float sum = i / cols == 0 ? 2 * cols + col : (i / cols == 2 ? 5 * cols + 2 * col : 0);
				REQUIRE_EQ(b.host->data.f32[i], sum + (j ? 1000 * i : 0), "GPU %d, element %d, addend %d", device_id, i, j);
			}
			parity_tensor_free(a);
			parity_tensor_free(indices);
			parity_tensor_free(b);
		}
}

// MARK - Everything together

// The mixture of experts of HiDream, without the experts, all on one stream with nothing waiting in between.
TEST_CASE("route tokens to experts and back on one stream")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_PARTITION_FORWARD, PARITY_BACKEND) && ccv_nnc_cmd_ok(CCV_NNC_SORT_FORWARD, PARITY_BACKEND) && ccv_nnc_cmd_ok(CCV_NNC_UNIQUE_CONSECUTIVE_FORWARD, PARITY_BACKEND) && ccv_nnc_cmd_ok(CCV_NNC_INDEX_SELECT_FORWARD, PARITY_BACKEND) && ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, PARITY_BACKEND));
	enum { tokens = 4480, cols = 64, experts = 4 };
	int device_id, i, j, k;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 5);
	for (device_id = 0; device_id < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); device_id++)
	{
		const parity_tensor_t scores = parity_tensor_new(NHWC(tokens, experts), 0, device_id);
		const parity_tensor_t x = parity_tensor_new(NHWC(tokens, cols), 0, device_id);
		const parity_tensor_t token_of = parity_tensor_new(INT(tokens * 2), 0, device_id); // The token for each of the routes.
		const parity_tensor_t weights = parity_tensor_new(NHWC(tokens, 2), 0, device_id);
		const parity_tensor_t routes = parity_tensor_new(INT(tokens, 2), 0, device_id);
		const parity_tensor_t sorted = parity_tensor_new(INT(tokens * 2), 0, device_id);
		const parity_tensor_t order = parity_tensor_new(INT(tokens * 2), 0, device_id);
		const parity_tensor_t ids = parity_tensor_new(INT(experts), 0, device_id);
		const parity_tensor_t counts = parity_tensor_new(INT(experts), 0, device_id);
		const parity_tensor_t indices = parity_tensor_new(INT(tokens * 2), 0, device_id);
		const parity_tensor_t gathered = parity_tensor_new(NHWC(tokens * 2, cols), 0, device_id);
		const parity_tensor_t y = parity_tensor_new(NHWC(tokens, cols), 0, device_id);
		for (i = 0; i < tokens * experts; i++)
			scores.host->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
		for (i = 0; i < tokens * cols; i++)
			x.host->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
		for (i = 0; i < tokens * 2; i++)
			token_of.host->data.i32[i] = i / 2;
		parity_tensor_upload(scores);
		parity_tensor_upload(x);
		parity_tensor_upload(token_of);
		ccv_nnc_tensor_t flat = *routes.device;
		flat.info.dim[0] = tokens * 2;
		flat.info.dim[1] = 0;
		ccv_nnc_stream_context_t* const stream_context = _stream_new(device_id);
		int status = 0;
		for (k = 0; k < 20; k++)
		{
			status |= ccv_nnc_cmd_exec(CMD_PARTITION_FORWARD(2, 1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(scores.tensor), TENSOR_LIST(weights.tensor, routes.tensor), stream_context);
			status |= ccv_nnc_cmd_exec(CMD_SORT_FORWARD(0, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(&flat), TENSOR_LIST(sorted.tensor, order.tensor), stream_context);
			status |= ccv_nnc_cmd_exec(CMD_UNIQUE_CONSECUTIVE_FORWARD(experts), ccv_nnc_no_hint, 0, TENSOR_LIST(sorted.tensor), TENSOR_LIST(ids.tensor, counts.tensor), stream_context);
			status |= ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(token_of.tensor, order.tensor), TENSOR_LIST(indices.tensor), stream_context);
			status |= ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(x.tensor, indices.tensor), TENSOR_LIST(gathered.tensor), stream_context);
			status |= ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(tokens, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gathered.tensor, indices.tensor), TENSOR_LIST(y.tensor), stream_context);
		}
		ccv_nnc_stream_context_wait(stream_context);
		REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "every command should run");
		parity_tensor_download(y);
		parity_tensor_download(ids);
		parity_tensor_download(counts);
		int histogram[experts] = {};
		for (i = 0; i < tokens; i++)
		{
			const float* const score = scores.host->data.f32 + i * experts;
			for (j = 0; j < experts; j++)
			{
				int rank = 0;
				for (k = 0; k < experts; k++)
					rank += score[k] > score[j] || (score[k] == score[j] && k < j);
				histogram[j] += rank < 2;
			}
		}
		for (i = 0; i < experts; i++)
		{
			REQUIRE_EQ(ids.host->data.i32[i], i, "GPU %d, every expert should have tokens", device_id);
			REQUIRE_EQ(counts.host->data.i32[i], histogram[i], "GPU %d, the number of tokens for expert %d", device_id, i);
		}
		for (i = 0; i < tokens * cols; i++)
			REQUIRE_EQ(y.host->data.f32[i], x.host->data.f32[i] * 2, "GPU %d, each token should come back twice", device_id);
		ccv_nnc_stream_context_free(stream_context);
		parity_tensor_free(scores);
		parity_tensor_free(x);
		parity_tensor_free(token_of);
		parity_tensor_free(weights);
		parity_tensor_free(routes);
		parity_tensor_free(sorted);
		parity_tensor_free(order);
		parity_tensor_free(ids);
		parity_tensor_free(counts);
		parity_tensor_free(indices);
		parity_tensor_free(gathered);
		parity_tensor_free(y);
	}
}

#include "case_main.h"
