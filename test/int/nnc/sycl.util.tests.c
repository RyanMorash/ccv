#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <sys/mman.h>
#include "nnc_parity.h"

// DATA_TRANSFER, SET, MASKED_FILL, DATATYPE_CONVERSION, FORMAT_TRANSFORM and TRANSPOSE. The CPU implementations stop at 4 dimensions
// and don't have every data type, hence, most of these compare with a loop over bytes.

TEST_SETUP()
{
	ccv_nnc_init();
}

#define MB ((size_t)1 << 20)
#define DEVICE_COUNT ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU)

static const int all_datatypes[] = { CCV_8U, CCV_16F, CCV_16BF, CCV_32F, CCV_32S, CCV_64F, CCV_64S };
#define ALL_DATATYPE_COUNT (sizeof(all_datatypes) / sizeof(all_datatypes[0]))

static ccv_nnc_stream_context_t* _stream_new(const int device_id)
{
	int type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(type, device_id);
	return ccv_nnc_stream_context_new(type);
}

static ccv_nnc_tensor_param_t _params(const int format, const int datatype, const int nd, const int* const dim)
{
	ccv_nnc_tensor_param_t params = {
		.type = CCV_TENSOR_CPU_MEMORY,
		.format = format,
		.datatype = datatype,
	};
	memcpy(params.dim, dim, sizeof(int) * nd);
	return params;
}

static int _random_int(dsfmt_t* const dsfmt, const int lo, const int hi)
{
	return lo + (int)(dsfmt_genrand_close_open(dsfmt) * (hi - lo + 1));
}

// Any pattern, i.e. also NaNs. Moving data must keep all of the bits.
static void _random_bytes(dsfmt_t* const dsfmt, uint8_t* const data, const size_t size)
{
	size_t i;
	for (i = 0; i < size; i++)
		data[i] = _random_int(dsfmt, 0, 255);
}

static uint8_t* _random_tensor(dsfmt_t* const dsfmt, const parity_tensor_t t)
{
	const size_t size = ccv_nnc_tensor_data_size_without_padding(t.tensor->info);
	uint8_t* const dense = (uint8_t*)ccmalloc(ccv_max(size, 1));
	_random_bytes(dsfmt, dense, size);
	parity_tensor_copy(t, t.host->data.u8, dense, 1);
	parity_tensor_upload(t);
	return dense;
}

// Runs the command, and returns whether b has exactly these bytes, and nothing around it changed.
static int _exec_and_compare(const ccv_nnc_cmd_t cmd, const parity_tensor_t a, const parity_tensor_t b, const uint8_t* const expected, ccv_nnc_stream_context_t* const stream_context)
{
	const size_t size = ccv_nnc_tensor_data_size_without_padding(b.tensor->info);
	parity_tensor_upload(b);
	const int status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor), TENSOR_LIST(b.tensor), stream_context);
	if (stream_context)
		ccv_nnc_stream_context_wait(stream_context);
	if (status != CCV_NNC_EXEC_SUCCESS)
		return 0;
	uint8_t* const dense = (uint8_t*)ccmalloc(size);
	parity_tensor_download(b);
	parity_tensor_copy(b, b.host->data.u8, dense, 0);
	const int is_same = memcmp(dense, expected, size) == 0 && parity_tensor_damage(b) == 0;
	ccfree(dense);
	return is_same;
}

// b.dim[i] = a.dim[perm[i]].
static void _permute(const uint8_t* const a, const int* const dim, const int nd, const int* const perm, uint8_t* const b, const size_t datatype_size)
{
	int stride[CCV_NNC_MAX_DIM_ALLOC];
	int index[CCV_NNC_MAX_DIM_ALLOC] = {};
	int nd_dim[CCV_NNC_MAX_DIM_ALLOC] = {};
	size_t i, count = 1;
	int j;
	for (j = 0; j < nd; j++)
	{
		nd_dim[j] = dim[j];
		count *= dim[j];
	}
	parity_get_stride(nd_dim, stride);
	for (i = 0; i < count; i++)
	{
		size_t offset = 0;
		for (j = 0; j < nd; j++)
			offset += (size_t)index[j] * stride[perm[j]];
		memcpy(b + i * datatype_size, a + offset * datatype_size, datatype_size);
		for (j = nd - 1; j >= 0 && ++index[j] == dim[perm[j]]; j--)
			index[j] = 0;
	}
}

static void _print_failure(const char* const name, const int datatype, const int nd, const int* const dim, const int a_is_view, const int b_is_view, const int from, const int to)
{
	int i;
	printf("\n\tfailed: %s, %s [", name, parity_datatype_name(datatype));
	for (i = 0; i < nd; i++)
		printf(i ? ", %d" : "%d", dim[i]);
	printf("]%s%s, from device %d to %d", a_is_view ? ", input view" : "", b_is_view ? ", output view" : "", from, to);
}

// Random shapes, with sizes that are either odd or good for vectorized kernels.
static int _random_dim(dsfmt_t* const dsfmt, const int max_nd, int dim[CCV_NNC_MAX_DIM_ALLOC])
{
	static const int sizes[] = { 1, 2, 3, 4, 5, 7, 8, 16 };
	const int nd = _random_int(dsfmt, 1, max_nd);
	size_t count = 1;
	int i;
	memset(dim, 0, sizeof(int) * CCV_NNC_MAX_DIM_ALLOC);
	for (i = nd - 1; i >= 0; i--)
	{
		dim[i] = sizes[_random_int(dsfmt, 0, 7)];
		if (count * dim[i] > 20000)
			dim[i] = 1;
		count *= dim[i];
	}
	return nd;
}

// MARK - DATA_TRANSFER

// Between CPU (-1), and both devices, on the stream of stream_id (-1 for none).
static int _data_transfer_failures(const int from, const int to, const int stream_id, const int trials, const uint32_t seed)
{
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	ccv_nnc_stream_context_t* const stream_context = stream_id >= 0 ? _stream_new(stream_id) : 0;
	int i, failures = 0;
	for (i = 0; i < trials; i++)
	{
		int dim[CCV_NNC_MAX_DIM_ALLOC];
		const int nd = _random_dim(&dsfmt, 8, dim);
		const int datatype = all_datatypes[i % ALL_DATATYPE_COUNT];
		const int a_is_view = (i / ALL_DATATYPE_COUNT) & 1;
		const int b_is_view = (i / ALL_DATATYPE_COUNT) & 2;
		const ccv_nnc_tensor_param_t params = _params(CCV_TENSOR_FORMAT_NHWC, datatype, nd, dim);
		const parity_tensor_t a = parity_tensor_new(params, !!a_is_view, from);
		const parity_tensor_t b = parity_tensor_new(params, !!b_is_view, to);
		uint8_t* const dense = _random_tensor(&dsfmt, a);
		ccv_nnc_cmd_t cmd = (i & 1) ? CMD_DATA_TRANSFER_BACKWARD() : CMD_DATA_TRANSFER_FORWARD();
		cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
		if (!_exec_and_compare(cmd, a, b, dense, stream_context))
		{
			_print_failure("data transfer", datatype, nd, dim, a_is_view, b_is_view, from, to);
			++failures;
		}
		ccfree(dense);
		parity_tensor_free(a);
		parity_tensor_free(b);
	}
	if (stream_context)
		ccv_nnc_stream_context_free(stream_context);
	return failures;
}

TEST_CASE("data transfer of views up to 8 dimensions within a device")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	int i, failures = 0;
	for (i = 0; i < DEVICE_COUNT; i++)
	{
		failures += _data_transfer_failures(i, i, i, 112, 10 + i);
		failures += _data_transfer_failures(i, i, -1, 56, 20 + i);
	}
	REQUIRE_EQ(failures, 0, "%d transfers are wrong", failures);
}

TEST_CASE("data transfer of views up to 8 dimensions between CPU and devices")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	int i, failures = 0;
	for (i = 0; i < DEVICE_COUNT; i++)
	{
		failures += _data_transfer_failures(-1, i, i, 112, 30 + i);
		failures += _data_transfer_failures(i, -1, i, 112, 40 + i);
		failures += _data_transfer_failures(-1, i, -1, 56, 50 + i);
		failures += _data_transfer_failures(i, -1, -1, 56, 60 + i);
	}
	failures += _data_transfer_failures(-1, -1, -1, 56, 70);
	failures += _data_transfer_failures(-1, -1, 0, 56, 71);
	REQUIRE_EQ(failures, 0, "%d transfers are wrong", failures);
}

TEST_CASE("data transfer of views up to 8 dimensions between devices")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 1);
	int i, failures = 0;
	for (i = 0; i < 2; i++)
	{
		failures += _data_transfer_failures(i, 1 - i, i, 56, 80 + i);
		failures += _data_transfer_failures(i, 1 - i, 1 - i, 56, 90 + i);
		failures += _data_transfer_failures(i, 1 - i, -1, 56, 100 + i);
		// The stream is on neither.
		failures += _data_transfer_failures(i, i, 1 - i, 28, 110 + i);
		failures += _data_transfer_failures(-1, i, 1 - i, 28, 120 + i);
		failures += _data_transfer_failures(i, -1, 1 - i, 28, 130 + i);
	}
	REQUIRE_EQ(failures, 0, "%d transfers are wrong", failures);
}

TEST_CASE("data transfer of quantized tensors")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 0);
	const ccv_nnc_tensor_param_t dense = CPU_TENSOR_NHWC(16BF, 64, 333);
	ccv_nnc_tensor_param_t params[7];
	int i, qbits;
	for (qbits = 4; qbits <= 8; qbits++)
		params[qbits - 4] = ccv_nnc_tensor_palettize(dense, qbits, 1280);
	params[5] = ccv_nnc_tensor_8i_rowwise(dense);
	params[6] = ccv_nnc_tensor_8i_rowwise(CPU_TENSOR_NCHW(32F, 16, 7, 9));
	for (i = 0; i < 7; i++)
	{
		const int last = DEVICE_COUNT - 1;
		const size_t size = ccv_nnc_tensor_data_size_without_padding(params[i]);
		ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, params[i], 0);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, parity_device_params(params[i], 0), 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, parity_device_params(params[i], 0), 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, parity_device_params(params[i], last), 0);
		ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, params[i], 0);
		_random_bytes(&dsfmt, ha->data.u8, size);
		memset(hc->data.u8, 0, size);
		ccv_nnc_stream_context_t* const stream_context = _stream_new(0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(a), stream_context), CCV_NNC_EXEC_SUCCESS, "should upload");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), stream_context), CCV_NNC_EXEC_SUCCESS, "should copy");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(c), stream_context), CCV_NNC_EXEC_SUCCESS, "should copy to the last device");
		ccv_nnc_stream_context_wait(stream_context);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(c), TENSOR_LIST(hc), 0), CCV_NNC_EXEC_SUCCESS, "should download");
		REQUIRE(memcmp(ha->data.u8, hc->data.u8, size) == 0, "should have the same bytes for format %d", i);
		ccv_nnc_stream_context_free(stream_context);
		ccv_nnc_tensor_free(ha);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
		ccv_nnc_tensor_free(hc);
	}
}

// Nobody waits for the stream before using the CPU side again, thus, a transfer has to be done with pageable memory when it returns. A
// large buffer that is aligned to a huge page is where the driver would pin the pages and return early.
TEST_CASE("data transfer finishes with pageable memory before it returns")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const size_t size = 96 * MB;
	const int n = size / sizeof(int);
	int i, j, k;
	for (i = 0; i < DEVICE_COUNT; i++)
	{
		ccv_nnc_stream_context_t* const stream_context = _stream_new(i);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, parity_device_params(CPU_TENSOR_NHWC(32S, 2, n / 2), i), 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, parity_device_params(CPU_TENSOR_NHWC(32S, 2, n / 2), i), 0);
		for (k = 0; k < 2; k++) // The second time, the CPU side is a view.
		{
			uint8_t* const memory = (uint8_t*)mmap(0, size + 2 * MB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
			REQUIRE(memory != MAP_FAILED, "should have memory");
			int* const data = (int*)(((uintptr_t)memory + 2 * MB - 1) & ~(uintptr_t)(2 * MB - 1));
			const int count = k == 0 ? n : n - 2;
			for (j = 0; j < n; j++)
				data[j] = j + k;
			ccv_nnc_tensor_t ha = ccv_nnc_tensor(data, CPU_TENSOR_NHWC(32S, 2, n / 2), 0);
			ccv_nnc_tensor_view_t* const va = k == 0 ? (ccv_nnc_tensor_view_t*)&ha : ccv_nnc_tensor_view_new(&ha, CPU_TENSOR_NHWC(32S, 2, n / 2 - 1), DIM_ALLOC(0, 1), DIM_ALLOC(n / 2, 1));
			ccv_nnc_tensor_view_t* const vb = k == 0 ? (ccv_nnc_tensor_view_t*)a : ccv_nnc_tensor_view_new(a, parity_device_params(CPU_TENSOR_NHWC(32S, 2, n / 2 - 1), i), DIM_ALLOC(0, 1), DIM_ALLOC(n / 2, 1));
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(-1), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(a, b), stream_context);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)va), TENSOR_LIST((ccv_nnc_tensor_t*)vb), stream_context), CCV_NNC_EXEC_SUCCESS, "should upload");
			memset(data, 0, size);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), stream_context), CCV_NNC_EXEC_SUCCESS, "should copy");
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(&ha), stream_context), CCV_NNC_EXEC_SUCCESS, "should download");
			long wrong = 0;
			int good = 0;
			for (j = 0; j < n; j++)
				if (k == 1 && j % (n / 2) == 0)
					wrong += data[j] != -1;
				else {
					wrong += data[j] != j + k;
					++good;
				}
			REQUIRE_EQ(wrong, 0, "should have everything when it returns");
			REQUIRE_EQ(good, count, "should compare every value");
			munmap(memory, size + 2 * MB);
			if (k == 1)
			{
				ccv_nnc_tensor_view_free(va);
				ccv_nnc_tensor_view_free(vb);
			}
		}
		ccv_nnc_stream_context_wait(stream_context);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
		ccv_nnc_stream_context_free(stream_context);
	}
}

// MARK - FORMAT_TRANSFORM

TEST_CASE("format transform of views up to 8 dimensions in the same format")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	int i, j, failures = 0;
	for (j = 0; j < DEVICE_COUNT; j++)
	{
		ccv_nnc_stream_context_t* const stream_context = _stream_new(j);
		for (i = 0; i < 112; i++)
		{
			int dim[CCV_NNC_MAX_DIM_ALLOC];
			const int nd = _random_dim(&dsfmt, 8, dim);
			const int datatype = all_datatypes[i % ALL_DATATYPE_COUNT];
			const int a_is_view = (i / ALL_DATATYPE_COUNT) & 1;
			const int b_is_view = ((i / ALL_DATATYPE_COUNT) & 2) >> 1;
			const ccv_nnc_tensor_param_t params = _params(CCV_TENSOR_FORMAT_NCHW, datatype, nd, dim);
			const parity_tensor_t a = parity_tensor_new(params, a_is_view, j);
			const parity_tensor_t b = parity_tensor_new(params, b_is_view, j);
			uint8_t* const dense = _random_tensor(&dsfmt, a);
			ccv_nnc_cmd_t cmd = (i & 1) ? CMD_FORMAT_TRANSFORM_BACKWARD() : CMD_FORMAT_TRANSFORM_FORWARD();
			cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
			if (!_exec_and_compare(cmd, a, b, dense, (i & 2) ? stream_context : 0))
			{
				_print_failure("format transform", datatype, nd, dim, a_is_view, b_is_view, j, j);
				++failures;
			}
			ccfree(dense);
			parity_tensor_free(a);
			parity_tensor_free(b);
		}
		ccv_nnc_stream_context_free(stream_context);
	}
	REQUIRE_EQ(failures, 0, "%d transforms are wrong", failures);
}

// Which dimension of N, C, spatial... each dimension of a format is.
static void _format_order(const int format, const int nd, int order[CCV_NNC_MAX_DIM_ALLOC])
{
	const int has_n = nd == 2 || nd >= 4;
	int i, k = 0;
	if (has_n && format != CCV_TENSOR_FORMAT_CHWN)
		order[k++] = 0;
	if (format != CCV_TENSOR_FORMAT_NHWC)
		order[k++] = 1;
	for (i = 0; i < nd - 1 - has_n; i++)
		order[k++] = 2 + i;
	if (format == CCV_TENSOR_FORMAT_NHWC)
		order[k++] = 1;
	if (has_n && format == CCV_TENSOR_FORMAT_CHWN)
		order[k++] = 0;
}

TEST_CASE("format transform between NCHW, NHWC and CHWN")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	static const int formats[] = { CCV_TENSOR_FORMAT_NCHW, CCV_TENSOR_FORMAT_NHWC, CCV_TENSOR_FORMAT_CHWN };
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 2);
	int i, j, k, x, y, failures = 0;
	for (j = 0; j < DEVICE_COUNT; j++)
	{
		ccv_nnc_stream_context_t* const stream_context = _stream_new(j);
		for (i = 0; i < 252; i++)
		{
			const int from = formats[i % 3], to = formats[(i / 3) % 3];
			int dim[CCV_NNC_MAX_DIM_ALLOC], b_dim[CCV_NNC_MAX_DIM_ALLOC] = {};
			int a_order[CCV_NNC_MAX_DIM_ALLOC], b_order[CCV_NNC_MAX_DIM_ALLOC], perm[CCV_NNC_MAX_DIM_ALLOC];
			const int nd = _random_dim(&dsfmt, 6, dim);
			const int datatype = all_datatypes[i % ALL_DATATYPE_COUNT];
			const int a_is_view = _random_int(&dsfmt, 0, 1);
			const int b_is_view = _random_int(&dsfmt, 0, 1);
			_format_order(from, nd, a_order);
			_format_order(to, nd, b_order);
			for (x = 0; x < nd; x++)
				for (y = 0; y < nd; y++)
					if (a_order[y] == b_order[x])
						perm[x] = y;
			for (k = 0; k < nd; k++)
				b_dim[k] = dim[perm[k]];
			const parity_tensor_t a = parity_tensor_new(_params(from, datatype, nd, dim), a_is_view, j);
			const parity_tensor_t b = parity_tensor_new(_params(to, datatype, nd, b_dim), b_is_view, j);
			uint8_t* const dense = _random_tensor(&dsfmt, a);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(a.tensor->info);
			uint8_t* const expected = (uint8_t*)ccmalloc(size);
			_permute(dense, dim, nd, perm, expected, CCV_GET_DATA_TYPE_SIZE(datatype));
			ccv_nnc_cmd_t cmd = CMD_FORMAT_TRANSFORM_FORWARD();
			cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
			if (!_exec_and_compare(cmd, a, b, expected, stream_context))
			{
				_print_failure("format transform", datatype, nd, dim, a_is_view, b_is_view, j, j);
				printf(" (format %d to %d)", from, to);
				++failures;
			}
			ccfree(dense);
			ccfree(expected);
			parity_tensor_free(a);
			parity_tensor_free(b);
		}
		ccv_nnc_stream_context_free(stream_context);
	}
	REQUIRE_EQ(failures, 0, "%d transforms are wrong", failures);
}

// A view with permuted strides into a dense tensor, this is what ccv_cnnp_permute followed by ccv_cnnp_contiguous runs. The shapes are the
// ones that image and video models patchify and unpatchify with.
TEST_CASE("format transform of permuted views")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	static const struct {
		int nd;
		int dim[8];
		int perm[8];
	} cases[] = {
		{ 3, { 16, 77, 40 }, { 1, 0, 2 } },
		{ 4, { 2, 64, 8, 40 }, { 0, 2, 1, 3 } },
		{ 4, { 2, 31, 33, 12 }, { 0, 3, 1, 2 } },
		{ 5, { 1, 9, 5, 16, 24 }, { 0, 2, 1, 3, 4 } },
		{ 6, { 1, 32, 24, 16, 2, 2 }, { 0, 1, 4, 2, 5, 3 } },
		{ 6, { 1, 32, 24, 2, 2, 16 }, { 0, 1, 3, 2, 4, 5 } },
		{ 7, { 16, 3, 2, 12, 2, 10, 2 }, { 0, 2, 4, 6, 1, 3, 5 } },
		{ 8, { 2, 3, 2, 5, 2, 4, 2, 3 }, { 0, 7, 1, 4, 2, 5, 3, 6 } },
	};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 3);
	int i, j, k, d, failures = 0;
	for (j = 0; j < DEVICE_COUNT; j++)
		for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
			for (d = 0; d < ALL_DATATYPE_COUNT; d++)
			{
				const int nd = cases[i].nd;
				const int datatype = all_datatypes[d];
				int b_dim[CCV_NNC_MAX_DIM_ALLOC] = {}, stride[CCV_NNC_MAX_DIM_ALLOC] = {}, ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
				const parity_tensor_t a = parity_tensor_new(_params(CCV_TENSOR_FORMAT_NHWC, datatype, nd, cases[i].dim), 0, j);
				for (k = 0; k < nd; k++)
				{
					b_dim[k] = cases[i].dim[cases[i].perm[k]];
					stride[k] = a.stride[cases[i].perm[k]];
				}
				const ccv_nnc_tensor_param_t params = _params(CCV_TENSOR_FORMAT_NHWC, datatype, nd, b_dim);
				const parity_tensor_t b = parity_tensor_new(params, 0, j);
				uint8_t* const dense = _random_tensor(&dsfmt, a);
				const size_t size = ccv_nnc_tensor_data_size_without_padding(params);
				uint8_t* const expected = (uint8_t*)ccmalloc(size);
				_permute(dense, cases[i].dim, nd, cases[i].perm, expected, CCV_GET_DATA_TYPE_SIZE(datatype));
				ccv_nnc_cmd_t cmd = CMD_FORMAT_TRANSFORM_FORWARD();
				cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
				parity_tensor_t view = a;
				view.tensor = (ccv_nnc_tensor_t*)ccv_nnc_tensor_view_new(a.device, parity_device_params(params, j), ofs, stride);
				if (!_exec_and_compare(cmd, view, b, expected, 0))
				{
					_print_failure("permute", datatype, nd, cases[i].dim, 1, 0, j, j);
					++failures;
				}
				ccv_nnc_tensor_view_free((ccv_nnc_tensor_view_t*)view.tensor);
				ccfree(dense);
				ccfree(expected);
				parity_tensor_free(a);
				parity_tensor_free(b);
			}
	REQUIRE_EQ(failures, 0, "%d transforms are wrong", failures);
}

PARITY_CASE("parity format transform",
	{ .name = "NHWC to NCHW", .cmd = CMD_FORMAT_TRANSFORM_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 12)) }, .output_size = 1, .outputs = { NCHW(2, 12, 31, 33) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "NCHW to NHWC", .cmd = CMD_FORMAT_TRANSFORM_FORWARD(), .input_size = 1, .inputs = { IN(NCHW(2, 16, 31, 33)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 16) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "NHWC to NCHW, long rows", .cmd = CMD_FORMAT_TRANSFORM_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 67, 61, 24)) }, .output_size = 1, .outputs = { NCHW(2, 24, 67, 61) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "HWC to CHW", .cmd = CMD_FORMAT_TRANSFORM_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(31, 33, 3)) }, .output_size = 1, .outputs = { NCHW(3, 31, 33) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "NHWC to NHWC", .cmd = CMD_FORMAT_TRANSFORM_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 32, 16)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "backward NCHW to NHWC", .cmd = CMD_FORMAT_TRANSFORM_BACKWARD(), .input_size = 1, .inputs = { IN(NCHW(2, 12, 31, 33)) }, .output_size = 1, .outputs = { NHWC(2, 31, 33, 12) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

PARITY_CASE("parity data transfer",
	{ .name = "data transfer", .cmd = CMD_DATA_TRANSFER_FORWARD(), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 12)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "data transfer backward", .cmd = CMD_DATA_TRANSFER_BACKWARD(), .input_size = 1, .inputs = { IN(NCHW(2, 16, 32, 32)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "data transfer 2 tensors", .cmd = CMD_DATA_TRANSFER_FORWARD(), .input_size = 2, .inputs = { IN(NHWC(77, 768)), IN(NHWC(2, 3, 5)) }, .output_size = 2, .compare_size = 2, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

// MARK - TRANSPOSE

TEST_CASE("transpose of views up to 8 dimensions")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 4);
	int i, j, k, failures = 0;
	for (j = 0; j < DEVICE_COUNT; j++)
	{
		ccv_nnc_stream_context_t* const stream_context = _stream_new(j);
		for (i = 0; i < 224; i++)
		{
			int dim[CCV_NNC_MAX_DIM_ALLOC], b_dim[CCV_NNC_MAX_DIM_ALLOC] = {}, perm[CCV_NNC_MAX_DIM_ALLOC];
			const int nd = _random_dim(&dsfmt, 8, dim);
			const int datatype = all_datatypes[i % ALL_DATATYPE_COUNT];
			const int a_is_view = _random_int(&dsfmt, 0, 1);
			const int b_is_view = _random_int(&dsfmt, 0, 1);
			const int axis[] = { _random_int(&dsfmt, 0, nd - 1), _random_int(&dsfmt, 0, nd - 1) };
			for (k = 0; k < nd; k++)
				perm[k] = k == axis[0] ? axis[1] : (k == axis[1] ? axis[0] : k);
			for (k = 0; k < nd; k++)
				b_dim[k] = dim[perm[k]];
			const parity_tensor_t a = parity_tensor_new(_params(CCV_TENSOR_FORMAT_NHWC, datatype, nd, dim), a_is_view, j);
			const parity_tensor_t b = parity_tensor_new(_params(CCV_TENSOR_FORMAT_NHWC, datatype, nd, b_dim), b_is_view, j);
			uint8_t* const dense = _random_tensor(&dsfmt, a);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(a.tensor->info);
			uint8_t* const expected = (uint8_t*)ccmalloc(size);
			_permute(dense, dim, nd, perm, expected, CCV_GET_DATA_TYPE_SIZE(datatype));
			ccv_nnc_cmd_t cmd = (i & 1) ? CMD_TRANSPOSE_BACKWARD(axis[0], axis[1]) : CMD_TRANSPOSE_FORWARD(axis[0], axis[1]);
			cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
			if (!_exec_and_compare(cmd, a, b, expected, stream_context))
			{
				_print_failure("transpose", datatype, nd, dim, a_is_view, b_is_view, j, j);
				printf(" (axis %d and %d)", axis[0], axis[1]);
				++failures;
			}
			ccfree(dense);
			ccfree(expected);
			parity_tensor_free(a);
			parity_tensor_free(b);
		}
		ccv_nnc_stream_context_free(stream_context);
	}
	REQUIRE_EQ(failures, 0, "%d transposes are wrong", failures);
}

PARITY_CASE("parity transpose",
	{ .name = "transpose 1 2", .cmd = CMD_TRANSPOSE_FORWARD(1, 2), .input_size = 1, .inputs = { IN(NHWC(2, 77, 8, 40)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "transpose 0 1", .cmd = CMD_TRANSPOSE_FORWARD(0, 1), .input_size = 1, .inputs = { IN(NHWC(77, 333)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "transpose 0 1, long rows", .cmd = CMD_TRANSPOSE_FORWARD(0, 1), .input_size = 1, .inputs = { IN(NHWC(1025, 131)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "transpose 2 3", .cmd = CMD_TRANSPOSE_FORWARD(2, 3), .input_size = 1, .inputs = { IN(NHWC(2, 3, 128, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "transpose backward 1 3", .cmd = CMD_TRANSPOSE_BACKWARD(1, 3), .input_size = 1, .inputs = { IN(NCHW(2, 16, 5, 32)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

// MARK - SET

static void _set_value(const int datatype, const float value, uint8_t* const data, const size_t count)
{
	size_t i;
	for (i = 0; i < count; i++)
		switch (datatype)
		{
			case CCV_8U:
				data[i] = (uint8_t)value;
				break;
			case CCV_16F:
				((uint16_t*)data)[i] = parity_float_to_half(value);
				break;
			case CCV_16BF:
				((uint16_t*)data)[i] = parity_float_to_bfloat(value);
				break;
			case CCV_32F:
				((float*)data)[i] = value;
				break;
			case CCV_32S:
				((int*)data)[i] = (int)value;
				break;
			case CCV_64F:
				((double*)data)[i] = value;
				break;
			case CCV_64S:
				((int64_t*)data)[i] = (int64_t)value;
				break;
		}
}

TEST_CASE("set of views up to 8 dimensions")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 5);
	int i, j, failures = 0;
	for (j = 0; j < DEVICE_COUNT; j++)
	{
		ccv_nnc_stream_context_t* const stream_context = _stream_new(j);
		for (i = 0; i < 84; i++)
		{
			int dim[CCV_NNC_MAX_DIM_ALLOC];
			const int nd = _random_dim(&dsfmt, 8, dim);
			const int datatype = all_datatypes[i % ALL_DATATYPE_COUNT];
			const int is_view = (i / ALL_DATATYPE_COUNT) & 1;
			const int is_backward = (i / ALL_DATATYPE_COUNT) % 3 == 2;
			const float value = datatype == CCV_8U ? 201 : 12.3456 * (i % 5 - 2);
			const parity_tensor_t b = parity_tensor_new(_params(CCV_TENSOR_FORMAT_NHWC, datatype, nd, dim), is_view, j);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(b.tensor->info);
			uint8_t* const expected = (uint8_t*)ccmalloc(size);
			uint8_t* const dense = (uint8_t*)ccmalloc(size);
			_set_value(datatype, is_backward ? 0 : value, expected, ccv_nnc_tensor_count(b.tensor->info));
			ccv_nnc_cmd_t cmd = is_backward ? CMD_SET_BACKWARD(value) : CMD_SET_FORWARD(value);
			cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
			parity_tensor_upload(b);
			const int status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(b.tensor), stream_context);
			ccv_nnc_stream_context_wait(stream_context);
			parity_tensor_download(b);
			parity_tensor_copy(b, b.host->data.u8, dense, 0);
			if (status != CCV_NNC_EXEC_SUCCESS || memcmp(dense, expected, size) != 0 || parity_tensor_damage(b) != 0)
			{
				_print_failure("set", datatype, nd, dim, 0, is_view, j, j);
				++failures;
			}
			ccfree(expected);
			ccfree(dense);
			parity_tensor_free(b);
		}
		ccv_nnc_stream_context_free(stream_context);
	}
	REQUIRE_EQ(failures, 0, "%d tensors are wrong", failures);
}

// MARK - MASKED_FILL

PARITY_CASE("parity masked fill",
	{ .name = "masked fill float mask", .cmd = CMD_MASKED_FILL_FORWARD(1, -1e4), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 16)), IN(NHWC(2, 31, 33, 16)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "masked fill int mask", .cmd = CMD_MASKED_FILL_FORWARD(1, -1.5), .input_size = 2, .inputs = { IN(NHWC(2, 31, 33, 16)), IN(CPU_TENSOR_NHWC(32S, 2, 31, 33, 16), 0, 3) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS | PARITY_INPLACE },
	{ .name = "masked fill broadcast mask", .cmd = CMD_MASKED_FILL_FORWARD(0, -65504), .input_size = 2, .inputs = { IN(NHWC(2, 8, 77, 77)), IN(CPU_TENSOR_NHWC(32S, 1, 1, 77, 77), 0, 2) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "masked fill broadcast the last dimension", .cmd = CMD_MASKED_FILL_FORWARD(0, 3), .input_size = 2, .inputs = { IN(NHWC(2, 77, 64)), IN(CPU_TENSOR_NHWC(32S, 2, 77, 1), 0, 2) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "masked fill backward", .cmd = CMD_MASKED_FILL_BACKWARD(1, -1.5), .input_size = 3, .inputs = { IN(NHWC(2, 77, 64)), {}, IN(CPU_TENSOR_NHWC(32S, 2, 77, 64), 0, 3) }, .output_size = 1, .outputs = { NHWC(2, 77, 64) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS })

static float _get_value(const ccv_nnc_tensor_t* const tensor, const int i)
{
	float f;
	if (tensor->info.datatype == CCV_32S)
		return tensor->data.i32[i];
	parity_to_float(tensor->data.u8 + i * CCV_GET_DATA_TYPE_SIZE(tensor->info.datatype), &f, 1, tensor->info.datatype);
	return f;
}

// Every pair of data types, dense. A mask that doesn't broadcast by its shape repeats, as it does with CUDA.
TEST_CASE("masked fill with every pair of data types")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	static const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF, CCV_32S };
	int i, j, k, x;
	for (k = 0; k < DEVICE_COUNT; k++)
		for (i = 0; i < 4; i++)
			for (j = 0; j < 4; j++)
			{
				const ccv_nnc_tensor_param_t a_params = _params(CCV_TENSOR_FORMAT_NHWC, datatypes[i], 2, DIM_ALLOC(6, 35));
				const ccv_nnc_tensor_param_t b_params = _params(CCV_TENSOR_FORMAT_NHWC, datatypes[j], 2, (i + j) & 1 ? DIM_ALLOC(2, 35) : DIM_ALLOC(6, 35));
				const int b_count = ccv_nnc_tensor_count(b_params);
				ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, a_params, 0);
				ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, b_params, 0);
				ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, parity_device_params(a_params, k), 0);
				ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, parity_device_params(b_params, k), 0);
				ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, parity_device_params(a_params, k), 0);
				ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, a_params, 0);
				for (x = 0; x < 210; x++)
					_set_value(datatypes[i], x % 100, ha->data.u8 + x * CCV_GET_DATA_TYPE_SIZE(datatypes[i]), 1);
				for (x = 0; x < b_count; x++)
					_set_value(datatypes[j], x % 3, hb->data.u8 + x * CCV_GET_DATA_TYPE_SIZE(datatypes[j]), 1);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hb), TENSOR_LIST(a, b), 0);
				ccv_nnc_cmd_t cmd = CMD_MASKED_FILL_FORWARD(2, 5);
				cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a, b), TENSOR_LIST(c), 0), CCV_NNC_EXEC_SUCCESS, "should run %s with a mask of %s", parity_datatype_name(datatypes[i]), parity_datatype_name(datatypes[j]));
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(c), TENSOR_LIST(hc), 0);
				for (x = 0; x < 210; x++)
				{
					const float value = _get_value(hc, x);
					REQUIRE_EQ(value, (x % b_count) % 3 == 2 ? 5 : x % 100, "%s with a mask of %s at %d", parity_datatype_name(datatypes[i]), parity_datatype_name(datatypes[j]), x);
				}
				ccv_nnc_tensor_free(ha);
				ccv_nnc_tensor_free(hb);
				ccv_nnc_tensor_free(a);
				ccv_nnc_tensor_free(b);
				ccv_nnc_tensor_free(c);
				ccv_nnc_tensor_free(hc);
			}
}

// MARK - DATATYPE_CONVERSION

static double _load(const int datatype, const uint8_t* const data, const size_t i)
{
	float f;
	switch (datatype)
	{
		case CCV_64F:
			return ((const double*)data)[i];
		case CCV_32S:
			return ((const int*)data)[i];
	}
	parity_to_float(data + i * CCV_GET_DATA_TYPE_SIZE(datatype), &f, 1, datatype);
	return f;
}

static void _store(const int datatype, uint8_t* const data, const size_t i, const double value)
{
	const float f = value;
	switch (datatype)
	{
		case CCV_64F:
			((double*)data)[i] = value;
			return;
		case CCV_32S:
			((int*)data)[i] = (int)value;
			return;
	}
	parity_from_float(&f, data + i * CCV_GET_DATA_TYPE_SIZE(datatype), 1, datatype);
}

static int _is_nan(const int datatype, const uint8_t* const data, const size_t i)
{
	return datatype != CCV_32S && isnan(_load(datatype, data, i));
}

TEST_CASE("datatype conversion between every pair of data types")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	static const int datatypes[] = { CCV_64F, CCV_32F, CCV_16F, CCV_16BF, CCV_32S };
	// Ties of both 16-bit types, the largest and smallest values, values that overflow and underflow.
	static const double special[] = {
		0, -0.0, 1, -1, 1 + 0x1p-11, 1 + 0x3p-11, -1 - 0x1p-11, 1 + 0x1p-11 + 0x1p-20, 1 + 0x1p-8, 1 + 0x3p-8, 1 + 0x1p-8 + 0x1p-20, 65504, 65519, 65520, -65520, 1e6, 3.3895e38, 3.4e38, 1e300, -1e300,
		0x1p-14, 0x1p-24, 0x1p-25, 0x3p-25, 0x1.8p-15, 1e-30, 1e-300, INFINITY, -INFINITY, NAN, 0x1.ffcp-1, 0x1.ffep-1, 0x1.ffp-1, 2049, 2051, 257, 259,
	};
	const int special_count = sizeof(special) / sizeof(special[0]);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 6);
	int i, j, k, x, trial, failures = 0;
	for (k = 0; k < DEVICE_COUNT; k++)
		for (i = 0; i < 5; i++)
			for (j = 0; j < 5; j++)
				for (trial = 0; trial < 6; trial++)
				{
					const int a_datatype = datatypes[i], b_datatype = datatypes[j];
					int dim[CCV_NNC_MAX_DIM_ALLOC];
					int nd = 4;
					if (trial < 4)
						memcpy(dim, DIM_ALLOC(2, 9, 16, 7 + trial), sizeof(dim));
					else
						nd = _random_dim(&dsfmt, 8, dim);
					const parity_tensor_t a = parity_tensor_new(_params(CCV_TENSOR_FORMAT_NHWC, a_datatype, nd, dim), trial & 1, k);
					const parity_tensor_t b = parity_tensor_new(_params(CCV_TENSOR_FORMAT_NHWC, b_datatype, nd, dim), (trial >> 1) & 1, k);
					const size_t count = ccv_nnc_tensor_count(a.tensor->info);
					uint8_t* const da = (uint8_t*)ccmalloc(sizeof(double) * count);
					uint8_t* const db = (uint8_t*)ccmalloc(sizeof(double) * count);
					uint8_t* const expected = (uint8_t*)ccmalloc(sizeof(double) * count);
					for (x = 0; x < count; x++)
					{
						double value = x < special_count ? special[x] : parity_random(&dsfmt, 0, 0, x % 2 ? 1 : 300);
						// A conversion to integer that overflows is undefined.
						if ((a_datatype == CCV_32S || b_datatype == CCV_32S) && !(fabs(value) < 60000))
							value = x;
						_store(a_datatype, da, x, value);
						_store(b_datatype, expected, x, _load(a_datatype, da, x));
					}
					parity_tensor_copy(a, a.host->data.u8, da, 1);
					parity_tensor_upload(a);
					parity_tensor_upload(b);
					ccv_nnc_cmd_t cmd = (trial & 1) ? CMD_DATATYPE_CONVERSION_BACKWARD() : CMD_DATATYPE_CONVERSION_FORWARD();
					cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
					const int status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a.tensor), TENSOR_LIST(b.tensor), 0);
					parity_tensor_download(b);
					parity_tensor_copy(b, b.host->data.u8, db, 0);
					int wrong = 0;
					const size_t size = CCV_GET_DATA_TYPE_SIZE(b_datatype);
					for (x = 0; x < count; x++)
						if (memcmp(db + x * size, expected + x * size, size) != 0 && !(_is_nan(b_datatype, db, x) && _is_nan(b_datatype, expected, x)))
						{
							if (!wrong)
								printf("\n\t%s to %s: %.17g became %.17g, should be %.17g", parity_datatype_name(a_datatype), parity_datatype_name(b_datatype), _load(a_datatype, da, x), _load(b_datatype, db, x), _load(b_datatype, expected, x));
							++wrong;
						}
					if (status != CCV_NNC_EXEC_SUCCESS || wrong || parity_tensor_damage(b))
					{
						_print_failure("datatype conversion", b_datatype, nd, dim, trial & 1, (trial >> 1) & 1, k, k);
						printf(", %d wrong of %d, status %d", wrong, (int)count, status);
						++failures;
					}
					ccfree(da);
					ccfree(db);
					ccfree(expected);
					parity_tensor_free(a);
					parity_tensor_free(b);
				}
	REQUIRE_EQ(failures, 0, "%d conversions are wrong", failures);
}

TEST_CASE("datatype conversion to another shape with as many elements")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const ccv_nnc_tensor_param_t shapes[] = { CPU_TENSOR_NHWC(16F, 6), CPU_TENSOR_NHWC(16F, 2, 3, 1), CPU_TENSOR_NHWC(16F, 3, 2), CPU_TENSOR_NHWC(32F, 6) };
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 3), 0);
	int i, j, k;
	for (i = 0; i < 6; i++)
		ha->data.f32[i] = i + 1;
	for (k = 0; k < DEVICE_COUNT; k++)
	{
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, parity_device_params(ha->info, k), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(a), 0);
		for (j = 0; j < sizeof(shapes) / sizeof(shapes[0]); j++)
		{
			ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, parity_device_params(shapes[j], k), 0);
			ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, shapes[j], 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0), CCV_NNC_EXEC_SUCCESS, "should convert to shape %d", j);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(hb), 0);
			for (i = 0; i < 6; i++)
				REQUIRE_EQ(_load(shapes[j].datatype, hb->data.u8, i), i + 1, "shape %d at %d", j, i);
			ccv_nnc_tensor_free(b);
			ccv_nnc_tensor_free(hb);
		}
		// The elements of a view are not in one piece, then the shape matters.
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, parity_device_params(CPU_TENSOR_NHWC(16F, 2, 2), k), 0);
		ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new(0, parity_device_params(CPU_TENSOR_NHWC(16F, 4), k), 0);
		ccv_nnc_tensor_view_t* const view = ccv_nnc_tensor_view_new(a, parity_device_params(CPU_TENSOR_NHWC(32F, 2, 2), k), DIM_ALLOC(0, 1), DIM_ALLOC(3, 1));
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)view), TENSOR_LIST(c), 0), CCV_NNC_EXEC_SUCCESS, "should convert a view to the same shape");
		REQUIRE(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)view), TENSOR_LIST(d), 0) != CCV_NNC_EXEC_SUCCESS, "should not convert a view to another shape");
		ccv_nnc_tensor_view_free(view);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(c);
		ccv_nnc_tensor_free(d);
	}
	ccv_nnc_tensor_free(ha);
}

// MARK - What must not run

TEST_CASE("data commands accept empty tensors")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	int k;
	for (k = 0; k < 2; k++)
	{
		ccv_nnc_stream_context_t* const stream_context = k ? _stream_new(0) : 0;
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 0), 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 0), 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 0), 0);
		ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new(0, GPU_TENSOR_NCHW(000, 32F, 0), 0);
		ccv_nnc_tensor_t* const h = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 0), 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, h, b), TENSOR_LIST(b, a, h), stream_context), CCV_NNC_EXEC_SUCCESS, "data transfer");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(a), stream_context), CCV_NNC_EXEC_SUCCESS, "set");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_MASKED_FILL_FORWARD(1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a), TENSOR_LIST(b), stream_context), CCV_NNC_EXEC_SUCCESS, "masked fill");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(c), stream_context), CCV_NNC_EXEC_SUCCESS, "datatype conversion");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_FORMAT_TRANSFORM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(d), stream_context), CCV_NNC_EXEC_SUCCESS, "format transform");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_TRANSPOSE_FORWARD(0, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), stream_context), CCV_NNC_EXEC_SUCCESS, "transpose");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_TRANSPOSE_FORWARD(0, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(c), stream_context), CCV_NNC_EXEC_SUCCESS, "transpose to another data type");
		if (stream_context)
		{
			ccv_nnc_stream_context_wait(stream_context);
			ccv_nnc_stream_context_free(stream_context);
		}
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
		ccv_nnc_tensor_free(d);
		ccv_nnc_tensor_free(h);
	}
}

static float _first(const ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_tensor_param_t params = tensor->info;
	params.type = CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* const h = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)tensor), TENSOR_LIST(h), 0);
	const float value = _load(params.datatype, h->data.u8, 0);
	ccv_nnc_tensor_free(h);
	return value;
}

TEST_CASE("data commands skip an empty tensor, and run the others")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 3), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 3), 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 3), 0);
	ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3, 2), 0);
	ccv_nnc_tensor_t* const e = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 2, 3), 0);
	ccv_nnc_tensor_t* const empty = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 0), 0);
	ccv_nnc_tensor_t* const empty_16f = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 0), 0);
	ccv_nnc_cmd_exec(CMD_SET_FORWARD(3), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(a), 0);
	ccv_nnc_cmd_exec(CMD_SET_FORWARD(4), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(b, c, d, e), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_FORMAT_TRANSFORM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(empty, a, a), TENSOR_LIST(b, empty, c), 0), CCV_NNC_EXEC_SUCCESS, "format transform");
	REQUIRE_EQ(_first(b), 4, "should not write if the input is empty");
	REQUIRE_EQ(_first(c), 3, "should run the last one");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_TRANSPOSE_FORWARD(0, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a), TENSOR_LIST(empty, d), 0), CCV_NNC_EXEC_SUCCESS, "transpose");
	REQUIRE_EQ(_first(d), 3, "should run the last one");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a), TENSOR_LIST(empty_16f, e), 0), CCV_NNC_EXEC_SUCCESS, "datatype conversion");
	REQUIRE_EQ(_first(e), 3, "should run the last one");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(d);
	ccv_nnc_tensor_free(e);
	ccv_nnc_tensor_free(empty);
	ccv_nnc_tensor_free(empty_16f);
}

// The size of these depends on more than the data type and the number of elements.
TEST_CASE("data transfer rejects quantized tensors with another layout")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	const ccv_nnc_tensor_param_t dense = GPU_TENSOR_NHWC(000, 16F, 64, 1024);
	const ccv_nnc_tensor_param_t params[][2] = {
		{ ccv_nnc_tensor_palettize(dense, 8, 1024), ccv_nnc_tensor_palettize(dense, 8, 8192) },
		{ ccv_nnc_tensor_8i_rowwise_x(dense, CCV_NNC_QX_8I_ROWWISE_Q4_K), ccv_nnc_tensor_8i_rowwise_x(dense, CCV_NNC_QX_8I_ROWWISE_Q2_K) },
		{ ccv_nnc_tensor_8i_rowwise_x(dense, CCV_NNC_QX_8I_ROWWISE_Q4_K), ccv_nnc_tensor_8i_rowwise_x(dense, CCV_NNC_QX_8I_ROWWISE_Q4_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) },
		{ ccv_nnc_tensor_8i_rowwise(dense), ccv_nnc_tensor_8i_rowwise(GPU_TENSOR_NHWC(000, 16F, 1024, 64)) },
	};
	int i;
	for (i = 0; i < sizeof(params) / sizeof(params[0]); i++)
	{
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params[i][0], 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, params[i][1], 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, params[i][0], 0);
		REQUIRE(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0) != CCV_NNC_EXEC_SUCCESS, "should not copy %d", i);
		REQUIRE(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "should not copy %d back", i);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(c), 0), CCV_NNC_EXEC_SUCCESS, "should copy %d to the same layout", i);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
	}
}

TEST_CASE("data commands reject shapes that don't match and tensors on other devices")
{
	GUARD_ELSE_RETURN(DEVICE_COUNT > 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 4, 6), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, 6), 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, GPU_TENSOR_NCHW(000, 32F, 4, 7), 0);
	ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 6), 0);
	ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(a, b, c), 0);
	REQUIRE(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0) != CCV_NNC_EXEC_SUCCESS, "data transfer to a smaller tensor");
	REQUIRE(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(d), 0) != CCV_NNC_EXEC_SUCCESS, "data transfer to another data type");
	REQUIRE(ccv_nnc_cmd_exec(CMD_FORMAT_TRANSFORM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "format transform to a larger tensor");
	REQUIRE(ccv_nnc_cmd_exec(CMD_FORMAT_TRANSFORM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(c), 0) != CCV_NNC_EXEC_SUCCESS, "format transform to another shape");
	REQUIRE(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(d), 0) != CCV_NNC_EXEC_SUCCESS, "datatype conversion to a larger tensor");
	REQUIRE(ccv_nnc_cmd_exec(CMD_TRANSPOSE_FORWARD(0, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS, "transpose to the shape from before");
	REQUIRE(ccv_nnc_cmd_exec(CMD_MASKED_FILL_FORWARD(1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(b, a), TENSOR_LIST(b), 0) != CCV_NNC_EXEC_SUCCESS, "masked fill with a mask that is larger");
	// An empty tensor has no memory. If it repeated like a scalar, this would be a page fault too.
	ccv_nnc_tensor_t* const empty = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 0), 0);
	ccv_nnc_tensor_t* const f = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 4, 6), 0);
	REQUIRE(ccv_nnc_cmd_exec(CMD_MASKED_FILL_FORWARD(1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(a, empty), TENSOR_LIST(f), 0) != CCV_NNC_EXEC_SUCCESS, "masked fill with an empty mask");
	REQUIRE(ccv_nnc_cmd_exec(CMD_MASKED_FILL_FORWARD(1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(empty, a), TENSOR_LIST(f), 0) != CCV_NNC_EXEC_SUCCESS, "masked fill of an empty tensor");
	REQUIRE(ccv_nnc_cmd_exec(CMD_MASKED_FILL_FORWARD(1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a), TENSOR_LIST(empty), 0) != CCV_NNC_EXEC_SUCCESS, "masked fill to an empty tensor");
	REQUIRE(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(empty), TENSOR_LIST(d), 0) != CCV_NNC_EXEC_SUCCESS, "datatype conversion of an empty tensor");
	REQUIRE(ccv_nnc_cmd_exec(CMD_TRANSPOSE_FORWARD(0, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(empty), TENSOR_LIST(f), 0) != CCV_NNC_EXEC_SUCCESS, "transpose of an empty tensor");
	ccv_nnc_tensor_free(empty);
	ccv_nnc_tensor_free(f);
	if (DEVICE_COUNT > 1)
	{
		// This would be a page fault, after which the process cannot use the device.
		ccv_nnc_tensor_t* const e = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(001, 16F, 4, 6), 0);
		REQUIRE(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(e), 0) != CCV_NNC_EXEC_SUCCESS, "datatype conversion between devices");
		ccv_nnc_stream_context_t* const stream_context = _stream_new(1);
		REQUIRE(ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(d), stream_context) != CCV_NNC_EXEC_SUCCESS, "datatype conversion on the stream of another device");
		ccv_nnc_stream_context_free(stream_context);
		ccv_nnc_tensor_free(e);
	}
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 4, 6), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(ha), 0);
	int i;
	for (i = 0; i < 24; i++)
		REQUIRE_EQ(ha->data.f32[i], 1, "should not change what is there");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(d);
	ccv_nnc_tensor_free(ha);
}

#include "case_main.h"
