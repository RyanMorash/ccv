#include <nnc/sycl/ccv_nnc_sycl.hpp>

// Innermost dimension first, strides are in elements.
typedef struct {
	int type;
	int nd;
	int64_t adim[CCV_NNC_SYCL_MAX_DIM];
	int64_t bdim[CCV_NNC_SYCL_MAX_DIM];
	int64_t begin[CCV_NNC_SYCL_MAX_DIM];
	int64_t astride[CCV_NNC_SYCL_MAX_DIM];
	int64_t bstride[CCV_NNC_SYCL_MAX_DIM];
} ccv_nnc_sycl_pad_t;

// Drops the dimensions that have one element, and merges the ones without padding into their neighbor. Returns 0 if a doesn't have
// enough elements to reflect, or if there are too many dimensions left.
static int _ccv_nnc_pad_dims(const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const b, const int* const begin, const int type, ccv_nnc_sycl_pad_t* const pad)
{
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	ccv_nnc_sycl_pad_t dims = {};
	int64_t astride[CCV_NNC_MAX_DIM_ALLOC];
	int64_t bstride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(a, astride);
	ccv_nnc_sycl_tensor_get_stride(b, bstride);
	dims.type = type;
	int i;
	for (i = nd - 1; i >= 0; i--)
	{
		const int64_t adim = a->info.dim[i];
		const int64_t bdim = b->info.dim[i];
		// The same as in the kernel, this reflects at both ends, but only once at each.
		if (type == CCV_NNC_PAD_REFLECT && (begin[i] > 2 * adim - 2 || bdim - 1 - begin[i] > 2 * adim - 2))
			return 0;
		if (adim == 1 && bdim == 1 && begin[i] == 0)
			continue;
		const int k = dims.nd - 1;
		// A row without padding is a part of the next dimension. If that has padding, whole rows of zeros are contiguous too.
		if (k >= 0 && dims.begin[k] == 0 && dims.adim[k] == dims.bdim[k] &&
			astride[i] == dims.astride[k] * dims.adim[k] && bstride[i] == dims.bstride[k] * dims.bdim[k] &&
			(type == CCV_NNC_PAD_ZERO || (begin[i] == 0 && adim == bdim)))
		{
			dims.begin[k] = begin[i] * dims.adim[k];
			dims.bdim[k] = bdim * dims.adim[k];
			dims.adim[k] *= adim;
			continue;
		}
		if (dims.nd == CCV_NNC_SYCL_MAX_DIM)
			return 0;
		dims.adim[dims.nd] = adim;
		dims.bdim[dims.nd] = bdim;
		dims.begin[dims.nd] = begin[i];
		dims.astride[dims.nd] = astride[i];
		dims.bstride[dims.nd++] = bstride[i];
	}
	if (!dims.nd)
	{
		dims.nd = 1;
		dims.adim[0] = dims.bdim[0] = dims.astride[0] = dims.bstride[0] = 1;
	}
	*pad = dims;
	return 1;
}

// Where element i of b is in a, along dimension k. Out of bounds means 0.
static inline int64_t _ccv_nnc_pad_index(const ccv_nnc_sycl_pad_t& pad, const int k, const int64_t i)
{
	const int64_t x = i - pad.begin[k];
	const int64_t last = pad.adim[k] - 1;
	if (pad.type == CCV_NNC_PAD_REPLICATE)
		return sycl::clamp(x, (int64_t)0, last);
	if (pad.type == CCV_NNC_PAD_REFLECT)
	{
		const int64_t y = sycl::abs(x);
		return y > last ? 2 * last - y : y;
	}
	return x;
}

// Copies elements, T is the unsigned integer of the same size. Every work-item does 16 bytes along the innermost dimension. IS_ALIGNED
// is for b. With IS_ROW, there is no padding along the innermost dimension, and a is aligned as well.
template<typename T, bool IS_ROW, bool IS_ALIGNED>
static void _ccv_nnc_pad_launch(sycl::queue& queue, const ccv_nnc_sycl_pad_t pad, const T* const a, T* const b)
{
	constexpr int V = 16 / sizeof(T);
	using vector = sycl::vec<T, V>;
	const int64_t blocks = (pad.bdim[0] + V - 1) / V;
	size_t count = blocks;
	for (int i = 1; i < pad.nd; i++)
		count *= pad.bdim[i];
	const bool is_32_bit = count <= UINT32_MAX;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		size_t rest = item.get_global_id(0);
		if (rest >= count)
			return;
		int64_t x = 0, aofs = 0, bofs = 0;
		bool is_inside = true;
		for (int k = 0; k < pad.nd; k++)
		{
			int64_t i = rest;
			if (k < pad.nd - 1)
			{
				// 64-bit divisions are emulated.
				const size_t dim = k == 0 ? blocks : pad.bdim[k];
				const size_t next = is_32_bit ? (uint32_t)rest / (uint32_t)dim : rest / dim;
				i = rest - next * dim;
				rest = next;
			}
			if (k == 0)
			{
				x = i * V;
				continue;
			}
			const int64_t j = _ccv_nnc_pad_index(pad, k, i);
			is_inside = is_inside && j >= 0 && j < pad.adim[k];
			aofs += j * pad.astride[k];
			bofs += i * pad.bstride[k];
		}
		const T* const ap = a + aofs;
		T* const bp = b + bofs + x * pad.bstride[0];
		const int size = (int)sycl::min(pad.bdim[0] - x, (int64_t)V);
		if (IS_ROW && size == V)
		{
			*(vector*)bp = is_inside ? *(const vector*)(ap + x) : vector(0);
			return;
		}
		const auto load = [&](const int i) {
			const int64_t j = _ccv_nnc_pad_index(pad, 0, x + i);
			return is_inside && j >= 0 && j < pad.adim[0] ? ap[j * pad.astride[0]] : (T)0;
		};
		if (IS_ALIGNED && size == V)
		{
			vector v;
			for (int i = 0; i < V; i++)
				v[i] = load(i);
			*(vector*)bp = v;
		} else
			for (int i = 0; i < size; i++)
				bp[i * pad.bstride[0]] = load(i);
	});
}

static bool _ccv_nnc_pad_is_aligned(const void* const data, const size_t datatype_size, const int nd, const int64_t* const stride)
{
	if (((uintptr_t)data & 15) != 0 || stride[0] != 1)
		return false;
	for (int i = 1; i < nd; i++)
		if (stride[i] * datatype_size % 16 != 0)
			return false;
	return true;
}

static int _ccv_nnc_pad_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const int type = cmd.info.pad.type;
	if (type != CCV_NNC_PAD_ZERO && type != CCV_NNC_PAD_REPLICATE && type != CCV_NNC_PAD_REFLECT)
		return CCV_NNC_EXEC_INVALID;
	if (a->info.format != b->info.format || a->info.datatype != b->info.datatype || ccv_nnc_tensor_nd(a->info.dim) != ccv_nnc_tensor_nd(b->info.dim))
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_nd(b->info.dim) == 0) // Both are empty.
		return CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_sycl_pad_t pad;
	// As with CUDA, how much there is at the end follows from the size of b.
	if (!_ccv_nnc_pad_dims(a, b, cmd.info.size.dim, type, &pad))
		return CCV_NNC_EXEC_INVALID;
	const size_t datatype_size = CCV_GET_DATA_TYPE_SIZE(a->info.datatype);
	const bool is_aligned = _ccv_nnc_pad_is_aligned(b->data.u8, datatype_size, pad.nd, pad.bstride);
	const bool is_row = is_aligned && pad.begin[0] == 0 && pad.adim[0] == pad.bdim[0] && _ccv_nnc_pad_is_aligned(a->data.u8, datatype_size, pad.nd, pad.astride);
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto datatype) {
		using T = typename ccv_nnc_sycl_bits_t<sizeof(typename decltype(datatype)::type)>::type;
		const T* const ap = (const T*)a->data.u8;
		T* const bp = (T*)b->data.u8;
		if (is_row)
			_ccv_nnc_pad_launch<T, true, true>(queue, pad, ap, bp);
		else if (is_aligned)
			_ccv_nnc_pad_launch<T, false, true>(queue, pad, ap, bp);
		else
			_ccv_nnc_pad_launch<T, false, false>(queue, pad, ap, bp);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_PAD_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_pad_forw;
}
