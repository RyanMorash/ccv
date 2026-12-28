#include <nnc/sycl/ccv_nnc_sycl.hpp>

enum {
	CCV_NNC_SYCL_UNIQUE_ITEM_COUNT = 64, // One bit each.
	CCV_NNC_SYCL_UNIQUE_GROUP_COUNT = CCV_NNC_SYCL_LOCAL_SIZE * CCV_NNC_SYCL_UNIQUE_ITEM_COUNT
};

// Which of the elements from begin on are the first of a run (they are not the same as the one before).
template<typename T>
static inline uint64_t _ccv_nnc_sycl_unique_consecutive_first(const T* const a, const int64_t a_stride, const size_t begin, const size_t count)
{
	using type = ccv_nnc_sycl_compute_t<T>;
	uint64_t first = 0;
	if (begin >= count)
		return 0;
	const int length = (int)sycl::min(count - begin, (size_t)CCV_NNC_SYCL_UNIQUE_ITEM_COUNT);
	type last = begin > 0 ? (type)a[(int64_t)(begin - 1) * a_stride] : (type)0;
	for (int i = 0; i < length; i++)
	{
		const type x = (type)a[(int64_t)(begin + i) * a_stride];
		if (x != last || begin + i == 0) // NaN isn't the same as another NaN, as on CPU.
			first |= (uint64_t)1 << i;
		last = x;
	}
	return first;
}

template<typename T>
static void _ccv_nnc_sycl_unique_consecutive(sycl::queue& queue, const size_t count, const uint32_t bincount, const T* const a, const int64_t a_stride, T* const b, const int64_t b_stride, int* const indices, const int64_t indices_stride, uint32_t* const start, uint32_t* const run_count, uint32_t* const group_runs, uint32_t* const group_offset)
{
	constexpr size_t ITEM_COUNT = CCV_NNC_SYCL_UNIQUE_ITEM_COUNT;
	constexpr size_t GROUP_COUNT = CCV_NNC_SYCL_UNIQUE_GROUP_COUNT;
	const size_t group_count = (count + GROUP_COUNT - 1) / GROUP_COUNT;
	const sycl::nd_range<1> range(group_count * CCV_NNC_SYCL_LOCAL_SIZE, CCV_NNC_SYCL_LOCAL_SIZE);
	if (group_count > 1)
	{
		// How many runs start in each group, and in the groups before it.
		queue.parallel_for(range, [=](sycl::nd_item<1> item) {
			const uint64_t first = _ccv_nnc_sycl_unique_consecutive_first(a, a_stride, item.get_global_id(0) * ITEM_COUNT, count);
			const uint32_t runs = sycl::reduce_over_group(item.get_group(), (uint32_t)sycl::popcount(first), sycl::plus<uint32_t>());
			if (item.get_local_id(0) == 0)
				group_runs[item.get_group(0)] = runs;
		});
		queue.parallel_for(sycl::nd_range<1>(CCV_NNC_SYCL_LOCAL_SIZE, CCV_NNC_SYCL_LOCAL_SIZE), [=](sycl::nd_item<1> item) {
			sycl::joint_exclusive_scan(item.get_group(), (const uint32_t*)group_runs, (const uint32_t*)group_runs + group_count, group_offset, sycl::plus<uint32_t>());
		});
	}
	queue.parallel_for(range, [=](sycl::nd_item<1> item) {
		const size_t begin = item.get_global_id(0) * ITEM_COUNT;
		uint64_t first = _ccv_nnc_sycl_unique_consecutive_first(a, a_stride, begin, count);
		uint32_t run = sycl::exclusive_scan_over_group(item.get_group(), (uint32_t)sycl::popcount(first), sycl::plus<uint32_t>());
		if (group_count > 1)
			run += group_offset[item.get_group(0)];
		for (; first; first &= first - 1, run++)
		{
			const size_t i = begin + sycl::ctz(first);
			if (run <= bincount) // One more than what fits, that is where the last one ends.
				start[run] = (uint32_t)i;
			if (run < bincount)
				b[run * b_stride] = a[(int64_t)i * a_stride];
		}
		if (item.get_global_id(0) == item.get_global_range(0) - 1)
			*run_count = run;
	});
	queue.parallel_for(ccv_nnc_sycl_nd_range(bincount), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= bincount)
			return;
		const uint32_t runs = *run_count;
		if (i < runs)
			indices[(int64_t)i * indices_stride] = (int)((i + 1 < runs ? start[i + 1] : (uint32_t)count) - start[i]);
		else {
			b[(int64_t)i * b_stride] = (T)(ccv_nnc_sycl_compute_t<T>)-1;
			indices[(int64_t)i * indices_stride] = 0;
		}
	});
}

// If there are more runs than the outputs have space for, these are the first ones (as on CPU, CUDA writes past the end). If there
// are less, the rest is -1 with a length of 0.
static int _ccv_nnc_unique_consecutive_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 2);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	ccv_nnc_tensor_view_t* const indices = (ccv_nnc_tensor_view_t*)outputs[1];
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	const int indices_nd = ccv_nnc_tensor_nd(indices->info.dim);
	if (a->info.datatype != b->info.datatype || indices->info.datatype != CCV_32S)
		return CCV_NNC_EXEC_INVALID;
	if (b_nd == 0 && indices_nd == 0)
		return CCV_NNC_EXEC_SUCCESS;
	if (a_nd != 1 || b_nd != 1 || indices_nd != 1 || b->info.dim[0] != indices->info.dim[0])
		return CCV_NNC_EXEC_INVALID;
	int64_t a_stride[CCV_NNC_MAX_DIM_ALLOC], b_stride[CCV_NNC_MAX_DIM_ALLOC], indices_stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(a, a_stride);
	ccv_nnc_sycl_tensor_get_stride(b, b_stride);
	ccv_nnc_sycl_tensor_get_stride(indices, indices_stride);
	const size_t count = a->info.dim[0];
	const uint32_t bincount = b->info.dim[0];
	const size_t group_size = (count + CCV_NNC_SYCL_UNIQUE_GROUP_COUNT - 1) / CCV_NNC_SYCL_UNIQUE_GROUP_COUNT * sizeof(uint32_t);
	ccv_nnc_sycl_workspace_t workspace;
	const size_t start = workspace.reserve(((size_t)bincount + 1) * sizeof(uint32_t));
	const size_t run_count = workspace.reserve(sizeof(uint32_t));
	const size_t group_runs = workspace.reserve(group_size);
	const size_t group_offset = workspace.reserve(group_size);
	workspace.commit(stream_context);
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES, int32_t>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		_ccv_nnc_sycl_unique_consecutive(queue, count, bincount, (const T*)a->data.u8, a_stride[0], (T*)b->data.u8, b_stride[0], indices->data.i32, indices_stride[0], workspace.at<uint32_t>(start), workspace.at<uint32_t>(run_count), workspace.at<uint32_t>(group_runs), workspace.at<uint32_t>(group_offset));
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_UNIQUE_CONSECUTIVE_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_unique_consecutive_forw;
}
