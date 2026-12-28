#include <nnc/sycl/ccv_nnc_sycl.hpp>

enum {
	CCV_NNC_SOFTMAX_SHORT_ROW_WIDTH = 2048,
	CCV_NNC_SOFTMAX_SUB_GROUP_SIZE = 32,
	CCV_NNC_SOFTMAX_MAX_LOCAL_SIZE = 1024 // The largest one of the device.
};

// The kernels compute in float. The error of native::exp is around 4e-6 of the value, only 32-bit outputs can see that.
template<typename T>
static inline float _ccv_nnc_softmax_exp(const float x)
{
	if constexpr (std::is_same_v<T, float>)
		return sycl::exp(x);
	else
		return sycl::native::exp(x);
}

// The group, either a work-group or a sub-group, does one row in 3 passes: find the maximum, sum, and write. This reads the row 3
// times, but only the first one goes to the memory, the others hit the cache. Thus, it is as fast as keeping the row in the local
// memory, and there is no limit on how long the row is.
//
// NaN: whether the maximum considers it or not, the sum is NaN, and the whole row becomes NaN.
template<typename T, typename Group>
static inline void _ccv_nnc_softmax_row(const Group group, const T* const a, T* const b, const uint32_t count)
{
	using vector_t = ccv_nnc_sycl_vector_t<T>;
	using vec = typename vector_t::type;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	const uint32_t first = (uint32_t)group.get_local_linear_id();
	const uint32_t step = (uint32_t)group.get_local_linear_range();
	// A row can start anywhere. Go over the aligned vectors that cover it, and skip the elements that are not in the row.
	const uint32_t a_begin = (uint32_t)((uintptr_t)a / sizeof(T)) % V;
	const uint32_t b_begin = (uint32_t)((uintptr_t)b / sizeof(T)) % V;
	const vec* const va = (const vec*)(a - a_begin);
	vec* const vb = (vec*)(b - b_begin);
	const uint32_t a_vectors = (a_begin + count + V - 1) / V;
	const uint32_t b_vectors = (b_begin + count + V - 1) / V;
	float maxval = -INFINITY;
	for (uint32_t i = first; i < a_vectors; i += step)
	{
		const vec x = va[i];
		for (uint32_t j = 0; j < V; j++)
			if (i * V + j - a_begin < count) // Unsigned, this checks both ends.
				maxval = sycl::fmax(maxval, vector_t::get(x, j));
	}
	maxval = sycl::reduce_over_group(group, maxval, sycl::maximum<float>());
	float sumval = 0;
	for (uint32_t i = first; i < a_vectors; i += step)
	{
		const vec x = va[i];
		for (uint32_t j = 0; j < V; j++)
			if (i * V + j - a_begin < count)
				sumval += _ccv_nnc_softmax_exp<T>(vector_t::get(x, j) - maxval);
	}
	sumval = 1.f / sycl::reduce_over_group(group, sumval, sycl::plus<float>());
	for (uint32_t i = first; i < b_vectors; i += step)
	{
		if (a_begin == b_begin && i * V >= b_begin && (i + 1) * V <= b_begin + count)
		{
			const vec x = va[i];
			vec y;
			for (int j = 0; j < V; j++)
				vector_t::set(y, j, _ccv_nnc_softmax_exp<T>(vector_t::get(x, j) - maxval) * sumval);
			vb[i] = y;
		} else
			for (uint32_t j = 0; j < V; j++)
			{
				const uint32_t k = i * V + j - b_begin;
				if (k < count)
					b[k] = (T)(_ccv_nnc_softmax_exp<T>((float)a[k] - maxval) * sumval);
			}
	}
}

// rows are over {a, b}, one element for each row.
template<typename T>
static void _ccv_nnc_softmax_rows(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& rows, const size_t row_width, const T* const a, T* const b)
{
	const ccv_nnc_sycl_views_t<2> v = rows;
	const bool is_32_bit = v.count <= UINT32_MAX;
	const uint32_t count = (uint32_t)row_width;
	if (row_width <= CCV_NNC_SOFTMAX_SHORT_ROW_WIDTH) // Starting a small work-group for each of these takes longer than the work.
	{
		const size_t local_size = CCV_NNC_SYCL_LOCAL_SIZE;
		const size_t group_rows = CCV_NNC_SYCL_LOCAL_SIZE / CCV_NNC_SOFTMAX_SUB_GROUP_SIZE;
		queue.parallel_for(sycl::nd_range<1>((v.count + group_rows - 1) / group_rows * local_size, local_size), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(CCV_NNC_SOFTMAX_SUB_GROUP_SIZE)]] {
			const sycl::sub_group sub_group = item.get_sub_group();
			const size_t i = item.get_group(0) * group_rows + sub_group.get_group_id()[0];
			if (i >= v.count)
				return;
			int64_t offset[2];
			ccv_nnc_sycl_unravel<2>(v.nd, v.dim, v.stride, i, is_32_bit, offset);
			_ccv_nnc_softmax_row(sub_group, a + offset[0], b + offset[1], count);
		});
		return;
	}
	size_t local_size = CCV_NNC_SYCL_LOCAL_SIZE;
	while (local_size < CCV_NNC_SOFTMAX_MAX_LOCAL_SIZE && local_size * CCV_NNC_SYCL_VECTOR_SIZE * 4 < row_width) // 4 vectors each.
		local_size *= 2;
	queue.parallel_for(sycl::nd_range<1>(v.count * local_size, local_size), [=](sycl::nd_item<1> item) {
		int64_t offset[2];
		ccv_nnc_sycl_unravel<2>(v.nd, v.dim, v.stride, item.get_group(0), is_32_bit, offset);
		_ccv_nnc_softmax_row(item.get_group(), a + offset[0], b + offset[1], count);
	});
}

// The same when the elements of a row are apart.
template<typename T>
static void _ccv_nnc_softmax_strided_rows(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& rows, const size_t row_width, const int64_t a_stride, const int64_t b_stride, const T* const a, T* const b)
{
	const ccv_nnc_sycl_views_t<2> v = rows;
	const size_t row_count = rows.count;
	const bool is_32_bit = row_count <= UINT32_MAX;
	const size_t local_size = CCV_NNC_SYCL_LOCAL_SIZE;
	queue.parallel_for(sycl::nd_range<1>(row_count * local_size, local_size), [=](sycl::nd_item<1> item) {
		int64_t offset[2];
		ccv_nnc_sycl_unravel<2>(v.nd, v.dim, v.stride, item.get_group(0), is_32_bit, offset);
		const T* const ap = a + offset[0];
		T* const bp = b + offset[1];
		const size_t first = item.get_local_id(0);
		float maxval = -INFINITY;
		for (size_t i = first; i < row_width; i += local_size)
			maxval = sycl::fmax(maxval, (float)ap[i * a_stride]);
		maxval = sycl::reduce_over_group(item.get_group(), maxval, sycl::maximum<float>());
		float sumval = 0;
		for (size_t i = first; i < row_width; i += local_size)
			sumval += _ccv_nnc_softmax_exp<T>((float)ap[i * a_stride] - maxval);
		sumval = 1.f / sycl::reduce_over_group(item.get_group(), sumval, sycl::plus<float>());
		for (size_t i = first; i < row_width; i += local_size)
			bp[i * b_stride] = (T)(_ccv_nnc_softmax_exp<T>((float)ap[i * a_stride] - maxval) * sumval);
	});
}

// Over the last axis. For more than 2 dimensions that is what the MPS backend does, and what the models mean when they call this
// on [heads, queries, keys]. The CPU one normalizes over everything but the first dimension, these agree up to 2 dimensions.
static int _ccv_nnc_softmax_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	if (a->info.datatype != b->info.datatype)
		return CCV_NNC_EXEC_INVALID;
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	if (nd != ccv_nnc_tensor_nd(b->info.dim))
		return CCV_NNC_EXEC_INVALID;
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	int i;
	for (i = 0; i < nd; i++)
	{
		if (a->info.dim[i] != b->info.dim[i])
			return CCV_NNC_EXEC_INVALID;
		dim[i] = a->info.dim[i];
	}
	if (nd == 0)
		return CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_sycl_tensor_get_stride(a, stride[0]);
	ccv_nnc_sycl_tensor_get_stride(b, stride[1]);
	const int64_t row_width = dim[nd - 1];
	const int64_t a_stride = stride[0][nd - 1];
	const int64_t b_stride = stride[1][nd - 1];
	dim[nd - 1] = 1;
	ccv_nnc_sycl_views_t<2> rows;
	if (!ccv_nnc_sycl_views_from_stride<2>(nd, dim, stride, &rows))
		return CCV_NNC_EXEC_INVALID;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		if (a_stride == 1 && b_stride == 1)
			_ccv_nnc_softmax_rows(queue, rows, row_width, (const T*)a->data.u8, (T*)b->data.u8);
		else
			_ccv_nnc_softmax_strided_rows(queue, rows, row_width, a_stride, b_stride, (const T*)a->data.u8, (T*)b->data.u8);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SOFTMAX_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_softmax_forw;
}
