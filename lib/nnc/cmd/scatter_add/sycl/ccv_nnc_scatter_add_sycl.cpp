#include <nnc/sycl/ccv_nnc_sycl.hpp>
#include <nnc/sycl/ccv_nnc_sycl_sort.hpp>

enum {
	CCV_NNC_SYCL_SCATTER_ADD_MAX_COUNT = 1 << 17 // The rows that one kernel adds up at most, more can take too long if they all go to the same one.
};

struct _ccv_nnc_sycl_scatter_add_t {
	size_t rows; // Of b.
	uint32_t cols; // In vectors, if it is vectorized.
	int64_t a_stride[2]; // The strides are for rows and columns.
	int64_t b_stride[2];
	int64_t addend_stride[2];
	int64_t gate_stride;
};

// b[row] = addend[row] * sigmoid(gate[row]) + the sum of the rows of a that are for this row, always in the order of a. keys has the
// row of b in the upper half and the row of a in the lower half, sorted, start tells where these for a row of b begin.
template<int V, typename T>
static void _ccv_nnc_sycl_scatter_add(sycl::queue& queue, const _ccv_nnc_sycl_scatter_add_t& params, const T* const a, const T* const addend, const T* const gate, T* const b, const uint64_t* const keys, const uint32_t* const start, float* const partial, const uint32_t first, const bool is_last)
{
	using vector_t = ccv_nnc_sycl_vector_t<T>;
	const _ccv_nnc_sycl_scatter_add_t p = params;
	const size_t count = p.rows * p.cols;
	const bool is_32_bit = count <= UINT32_MAX;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= count)
			return;
		const size_t row = is_32_bit ? (uint32_t)i / p.cols : i / p.cols;
		const int64_t j = (int64_t)(i - row * p.cols);
		float sum[V];
		const auto add = [&](const T* const x, const int64_t offset, const float scale) {
			if constexpr (V == 1)
				sum[0] += (float)x[offset] * scale;
			else {
				const typename vector_t::type v = vector_t::load(x, offset);
				for (int k = 0; k < V; k++)
					sum[k] += vector_t::get(v, k) * scale;
			}
		};
		for (int k = 0; k < V; k++)
			sum[k] = first > 0 ? partial[i * V + k] : 0;
		if (first == 0 && addend)
			add(addend, (int64_t)row * p.addend_stride[0] + j * p.addend_stride[1], gate ? 1.f / (1.f + sycl::exp(-(float)gate[(int64_t)row * p.gate_stride])) : 1.f);
		const uint32_t begin = start[row] + first;
		const uint32_t end = sycl::min(start[row + 1], start[row] + first + CCV_NNC_SYCL_SCATTER_ADD_MAX_COUNT);
		for (uint32_t k = begin; k < end; k++)
			add(a, (int64_t)(uint32_t)keys[k] * p.a_stride[0] + j * p.a_stride[1], 1.f);
		if (!is_last)
			for (int k = 0; k < V; k++)
				partial[i * V + k] = sum[k];
		else if constexpr (V == 1)
			b[(int64_t)row * p.b_stride[0] + j * p.b_stride[1]] = (T)sum[0];
		else {
			typename vector_t::type v;
			for (int k = 0; k < V; k++)
				vector_t::set(v, k, sum[k]);
			vector_t::store(b, (int64_t)row * p.b_stride[0] + j, v);
		}
	});
}

// Rows without an index within b are left out. The addend can be the same memory as b.
static int _ccv_nnc_scatter_add_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size < 2 || input_size > 4 || output_size != 1)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const addend = input_size > 2 ? (const ccv_nnc_tensor_view_t*)inputs[2] : 0;
	const ccv_nnc_tensor_view_t* const gate = input_size > 3 ? (const ccv_nnc_tensor_view_t*)inputs[3] : 0;
	if (gate && !addend)
		return CCV_NNC_EXEC_INVALID;
	if (outputs[0]->info.dim[0] == 0) // The other tensors may have no memory.
		return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const indices = (const ccv_nnc_tensor_view_t*)inputs[1];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	const int rows = b->info.dim[0];
	const int cols = b_nd < 2 ? 1 : b->info.dim[1];
	const int a_rows = a->info.dim[0]; // This can be 0.
	if (a->info.datatype != b->info.datatype || indices->info.datatype != CCV_32S || b_nd > 2 || a_nd > 2 || ccv_nnc_tensor_nd(indices->info.dim) > 1 ||
		a_rows != indices->info.dim[0] || (a_rows > 0 && (a_nd < 2 ? 1 : a->info.dim[1]) != cols))
		return CCV_NNC_EXEC_INVALID;
	if (addend && (addend->info.datatype != b->info.datatype || ccv_nnc_tensor_nd(addend->info.dim) > 2 || addend->info.dim[0] != rows ||
		(ccv_nnc_tensor_nd(addend->info.dim) < 2 ? 1 : addend->info.dim[1]) != cols))
		return CCV_NNC_EXEC_INVALID;
	// The gate logits may be a column of a wider tensor.
	const int gate_nd = gate ? ccv_nnc_tensor_nd(gate->info.dim) : 0;
	if (gate && (gate->info.datatype != b->info.datatype || ccv_nnc_tensor_count(gate->info) != rows ||
		(!CCV_IS_TENSOR_CONTIGUOUS(gate) && (gate_nd > 2 || (gate_nd == 2 && gate->info.dim[1] != 1)))))
		return CCV_NNC_EXEC_INVALID;
	_ccv_nnc_sycl_scatter_add_t params = {
		.rows = (size_t)rows,
		.cols = (uint32_t)cols,
		.gate_stride = gate && !CCV_IS_TENSOR_CONTIGUOUS(gate) ? gate->stride[0] : 1,
	};
	const auto get_stride = [](const ccv_nnc_tensor_view_t* const tensor, int64_t* const strides) {
		int64_t stride[CCV_NNC_MAX_DIM_ALLOC] = {};
		ccv_nnc_sycl_tensor_get_stride(tensor, stride);
		strides[0] = stride[0];
		strides[1] = ccv_nnc_tensor_nd(tensor->info.dim) < 2 ? 1 : stride[1];
	};
	get_stride(a, params.a_stride);
	get_stride(b, params.b_stride);
	if (addend)
		get_stride(addend, params.addend_stride);
	int64_t indices_stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	ccv_nnc_sycl_tensor_get_stride(indices, indices_stride);
	const int64_t index_stride = indices_stride[0];
	const bool has_partial = a_rows > CCV_NNC_SYCL_SCATTER_ADD_MAX_COUNT;
	ccv_nnc_sycl_workspace_t workspace;
	const size_t start = workspace.reserve(((size_t)rows + 1) * sizeof(uint32_t));
	const size_t keys = workspace.reserve((size_t)a_rows * sizeof(uint64_t));
	const size_t sort = workspace.reserve(ccv_nnc_sycl_sort_workspace_size(1, a_rows, a_rows));
	const size_t partial = workspace.reserve(has_partial ? (size_t)rows * cols * sizeof(float) : 0);
	workspace.commit(stream_context);
	const uint32_t key_count = a_rows;
	uint64_t* const keys_data = workspace.at<uint64_t>(keys);
	uint32_t* const start_data = workspace.at<uint32_t>(start);
	const int* const index = indices->data.i32;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	ccv_nnc_sycl_sort(queue, 1, key_count, key_count, workspace.at<uint64_t>(sort), [=](const uint32_t run, const uint32_t i) {
		return ((uint64_t)(uint32_t)index[i * index_stride] << 32) | i; // A negative one is larger than any row.
	}, [=](const uint32_t run, const uint32_t k, const uint64_t key) {
		keys_data[k] = key;
	});
	const size_t start_count = (size_t)rows + 1;
	queue.parallel_for(ccv_nnc_sycl_nd_range(start_count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= start_count)
			return;
		uint32_t begin = 0, end = key_count;
		while (begin < end)
		{
			const uint32_t middle = begin + (end - begin) / 2;
			if (keys_data[middle] < (uint64_t)i << 32)
				begin = middle + 1;
			else
				end = middle;
		}
		start_data[i] = begin;
	});
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(b->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		using vector_t = ccv_nnc_sycl_vector_t<T>;
		constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
		const T* const a_data = (const T*)a->data.u8;
		const T* const addend_data = addend ? (const T*)addend->data.u8 : 0;
		const T* const gate_data = gate ? (const T*)gate->data.u8 : 0;
		T* const b_data = (T*)b->data.u8;
		const auto is_vector = [](const T* const data, const int64_t* const stride) {
			return stride[1] == 1 && stride[0] % V == 0 && vector_t::is_aligned(data);
		};
		const bool is_vectorized = cols % V == 0 && is_vector(a_data, params.a_stride) && is_vector(b_data, params.b_stride) && (!addend || is_vector(addend_data, params.addend_stride));
		if (is_vectorized)
		{
			params.cols /= V;
			params.a_stride[0] /= V;
			params.b_stride[0] /= V;
			params.addend_stride[0] /= V;
		}
		uint32_t first = 0;
		do {
			const bool is_last = first + CCV_NNC_SYCL_SCATTER_ADD_MAX_COUNT >= key_count;
			if (is_vectorized)
				_ccv_nnc_sycl_scatter_add<V>(queue, params, a_data, addend_data, gate_data, b_data, keys_data, start_data, workspace.at<float>(partial), first, is_last);
			else
				_ccv_nnc_sycl_scatter_add<1>(queue, params, a_data, addend_data, gate_data, b_data, keys_data, start_data, workspace.at<float>(partial), first, is_last);
			first += CCV_NNC_SYCL_SCATTER_ADD_MAX_COUNT;
		} while (first < key_count);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_scatter_add_forw;
}
