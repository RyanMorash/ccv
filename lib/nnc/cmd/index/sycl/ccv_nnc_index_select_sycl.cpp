#include <nnc/sycl/ccv_nnc_sycl.hpp>

// b[i] = a[indices[i]] for rows. An index that is out of range gives a row of 0, nothing is read outside of a.
struct _ccv_nnc_sycl_index_select_t {
	size_t a_rows;
	size_t rows; // Of indices and b.
	uint32_t cols;
	int64_t a_stride[2]; // The strides are for rows and columns.
	int64_t b_stride[2];
	int64_t indices_stride;
};

// Calls f(row, col, index) for each element of b, the index is -1 if it is out of range.
template<typename F>
static void _ccv_nnc_sycl_index_select_for_each(sycl::queue& queue, const _ccv_nnc_sycl_index_select_t& params, const int* const indices, const F& f)
{
	const size_t a_rows = params.a_rows;
	const uint32_t cols = params.cols;
	const int64_t indices_stride = params.indices_stride;
	const size_t count = params.rows * cols;
	const bool is_32_bit = count <= UINT32_MAX;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= count)
			return;
		const int64_t row = is_32_bit ? (uint32_t)i / cols : i / cols;
		const int64_t index = indices[row * indices_stride];
		f(row, (uint32_t)(i - row * cols), (uint64_t)index < a_rows ? index : -1);
	});
}

// MARK - Dense

// T is any type of that size, up to 16 bytes at once.
template<typename T>
static void _ccv_nnc_sycl_index_select_copy(sycl::queue& queue, const _ccv_nnc_sycl_index_select_t& params, const void* const a, const int* const indices, void* const b)
{
	const _ccv_nnc_sycl_index_select_t p = params;
	const T* const a_data = (const T*)a;
	T* const b_data = (T*)b;
	_ccv_nnc_sycl_index_select_for_each(queue, p, indices, [=](const int64_t row, const int64_t col, const int64_t index) {
		b_data[row * p.b_stride[0] + col * p.b_stride[1]] = index >= 0 ? a_data[index * p.a_stride[0] + col * p.a_stride[1]] : T(0);
	});
}

static int _ccv_nnc_sycl_index_select_dense(sycl::queue& queue, const _ccv_nnc_sycl_index_select_t& params, const size_t datatype_size, const void* const a, const int* const indices, void* const b)
{
	using vector = sycl::vec<uint32_t, 4>;
	const size_t elements = sizeof(vector) / datatype_size;
	if (params.a_stride[1] == 1 && params.b_stride[1] == 1 && params.cols % elements == 0 && params.a_stride[0] % elements == 0 && params.b_stride[0] % elements == 0 &&
		((uintptr_t)a & (sizeof(vector) - 1)) == 0 && ((uintptr_t)b & (sizeof(vector) - 1)) == 0)
	{
		_ccv_nnc_sycl_index_select_t vectors = params;
		vectors.cols /= elements;
		vectors.a_stride[0] /= (int64_t)elements;
		vectors.b_stride[0] /= (int64_t)elements;
		_ccv_nnc_sycl_index_select_copy<vector>(queue, vectors, a, indices, b);
		return CCV_NNC_EXEC_SUCCESS;
	}
	switch (datatype_size)
	{
		case 2:
			_ccv_nnc_sycl_index_select_copy<uint16_t>(queue, params, a, indices, b);
			return CCV_NNC_EXEC_SUCCESS;
		case 4:
			_ccv_nnc_sycl_index_select_copy<uint32_t>(queue, params, a, indices, b);
			return CCV_NNC_EXEC_SUCCESS;
	}
	return CCV_NNC_EXEC_INVALID;
}

// With a floating point index, interpolate between the two rows next to it. The last row repeats.
template<typename T>
static void _ccv_nnc_sycl_index_select_linear(sycl::queue& queue, const _ccv_nnc_sycl_index_select_t& params, const T* const a, const float* const indices, T* const b)
{
	const _ccv_nnc_sycl_index_select_t p = params;
	const size_t count = p.rows * p.cols;
	const bool is_32_bit = count <= UINT32_MAX;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= count)
			return;
		const int64_t row = is_32_bit ? (uint32_t)i / p.cols : i / p.cols;
		const int64_t col = (int64_t)(i - row * p.cols);
		const float index = indices[row * p.indices_stride];
		float value = 0;
		if (index > -1 && index < (float)p.a_rows) // This is false for NaN. Between -1 and 0 it extrapolates, as on CPU.
		{
			const int64_t last = (int64_t)p.a_rows - 1;
			const int64_t index_0 = sycl::min((int64_t)index, last);
			const int64_t index_1 = sycl::min(index_0 + 1, last);
			const float w1 = index - (float)index_0;
			const float w0 = 1 - w1;
			value = (float)a[index_0 * p.a_stride[0] + col * p.a_stride[1]] * w0 + (float)a[index_1 * p.a_stride[0] + col * p.a_stride[1]] * w1;
		}
		b[row * p.b_stride[0] + col * p.b_stride[1]] = (T)value;
	});
}

// MARK - Quantized

// See _ccv_nnc_sycl_dequantize_8i_rowwise in ccv_nnc_palettize_sycl.cpp.
template<typename T>
static void _ccv_nnc_sycl_index_select_8i_rowwise(sycl::queue& queue, const _ccv_nnc_sycl_index_select_t& params, const int8_t* const a, const T* const scales, const int* const indices, T* const b)
{
	const _ccv_nnc_sycl_index_select_t p = params;
	using vector_q = ccv_nnc_sycl_vector_t<int8_t>;
	using vector_t = ccv_nnc_sycl_vector_t<T>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (p.cols % V == 0 && p.b_stride[1] == 1 && p.b_stride[0] % V == 0 && vector_q::is_aligned(a) && vector_t::is_aligned(b))
	{
		_ccv_nnc_sycl_index_select_t vectors = p;
		vectors.cols /= V;
		const int64_t b_stride = p.b_stride[0] / V;
		const int64_t cols = vectors.cols;
		_ccv_nnc_sycl_index_select_for_each(queue, vectors, indices, [=](const int64_t row, const int64_t col, const int64_t index) {
			typename vector_t::type values(0);
			if (index >= 0)
			{
				const float scale = (float)scales[index];
				const typename vector_q::type q = vector_q::load(a, index * cols + col);
				for (int i = 0; i < V; i++)
					vector_t::set(values, i, (float)vector_q::get(q, i) * scale);
			}
			vector_t::store(b, row * b_stride + col, values);
		});
		return;
	}
	_ccv_nnc_sycl_index_select_for_each(queue, p, indices, [=](const int64_t row, const int64_t col, const int64_t index) {
		b[row * p.b_stride[0] + col * p.b_stride[1]] = index >= 0 ? (T)((float)a[index * p.cols + col] * (float)scales[index]) : T(0);
	});
}

// See _ccv_nnc_sycl_depalettize in ccv_nnc_palettize_sycl.cpp. Each block is a palette, and then the codes, most significant bit
// first. T only matters for its size.
template<typename T>
static void _ccv_nnc_sycl_index_select_palettized(sycl::queue& queue, const _ccv_nnc_sycl_index_select_t& params, const uint8_t* const a, const int qbits, const int number_in_blocks, const int* const indices, T* const b)
{
	const _ccv_nnc_sycl_index_select_t p = params;
	const size_t code_size = qbits == 8 ? number_in_blocks : (qbits == 4 ? number_in_blocks / 2 : (qbits == 6 ? number_in_blocks / 4 * 3 : number_in_blocks / 8 * qbits));
	const size_t palette_size = sizeof(T) << qbits;
	const size_t block_size = palette_size + code_size;
	const bool is_32_bit = p.a_rows * p.cols <= UINT32_MAX;
	_ccv_nnc_sycl_index_select_for_each(queue, p, indices, [=](const int64_t row, const int64_t col, const int64_t index) {
		T value = 0;
		if (index >= 0)
		{
			const size_t i = index * p.cols + col;
			const size_t block_id = is_32_bit ? (uint32_t)i / (uint32_t)number_in_blocks : i / (size_t)number_in_blocks;
			const uint32_t bit = (uint32_t)(i - block_id * number_in_blocks) * qbits;
			const uint8_t* const block = a + block_id * block_size;
			const uint8_t* const codes = block + palette_size + (bit >> 3);
			const int shift = bit & 7;
			const uint32_t bits = ((uint32_t)codes[0] << 8) | (shift + qbits > 8 ? codes[1] : 0);
			value = ((const T*)block)[(bits >> (16 - shift - qbits)) & ((1u << qbits) - 1)];
		}
		b[row * p.b_stride[0] + col * p.b_stride[1]] = value;
	});
}

// Put the packed rows and their scales together as a tensor of the same format, which only has the selected ones. A row is a number
// of bits that can end anywhere in a byte.
static void _ccv_nnc_sycl_index_select_pack(sycl::queue& queue, const size_t a_rows, const size_t rows, const uint32_t row_bits, const uint32_t* const a, const size_t a_scale_offset, const int* const indices, const int64_t indices_stride, uint32_t* const packed, const size_t scale_offset, const size_t scale_size)
{
	const size_t count = (rows * row_bits + 31) / 32;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= count)
			return;
		const size_t row = i * 32 / row_bits;
		const uint32_t offset = (uint32_t)(i * 32 - row * row_bits);
		// The bits of a row from an offset on, as many as there are up to 32, the others are 0.
		const auto load = [=](const size_t row, const uint32_t offset) {
			const int64_t index = row < rows ? indices[(int64_t)row * indices_stride] : -1;
			if ((uint64_t)index >= a_rows)
				return 0u;
			const uint32_t length = sycl::min(row_bits - offset, 32u);
			const size_t bit = index * row_bits + offset;
			const int shift = (int)(bit & 31);
			uint32_t bits = a[bit >> 5] >> shift;
			if (shift + length > 32)
				bits |= a[(bit >> 5) + 1] << (32 - shift);
			return length < 32 ? bits & ((1u << length) - 1) : bits;
		};
		// There is no row with less than 32 bits, hence, it can only be two.
		uint32_t bits = load(row, offset);
		if (row_bits - offset < 32)
			bits |= load(row + 1, 0) << (row_bits - offset);
		packed[i] = bits;
	});
	const auto scale = [&](const auto type) {
		using T = typename decltype(type)::type;
		const T* const a_scales = (const T*)((const uint8_t*)a + a_scale_offset);
		T* const scales = (T*)((uint8_t*)packed + scale_offset);
		queue.parallel_for(ccv_nnc_sycl_nd_range(rows), [=](sycl::nd_item<1> item) {
			const size_t i = item.get_global_id(0);
			if (i >= rows)
				return;
			const int64_t index = indices[(int64_t)i * indices_stride];
			scales[i] = (uint64_t)index < a_rows ? a_scales[index] : T(0);
		});
	};
	if (scale_size == 2)
		scale(ccv_nnc_sycl_type_t<uint16_t>());
	else
		scale(ccv_nnc_sycl_type_t<uint32_t>());
}

static int _ccv_nnc_sycl_index_select_qx(const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const indices, ccv_nnc_tensor_view_t* const b, const _ccv_nnc_sycl_index_select_t& params, ccv_nnc_stream_context_t* const stream_context)
{
	const int datatype = ccv_nnc_sycl_dense_datatype(a->info);
	if (datatype != b->info.datatype || indices->info.datatype != CCV_32S || !CCV_IS_TENSOR_CONTIGUOUS(a))
		return CCV_NNC_EXEC_INVALID;
	const int subtype = a->info.datatype & 0xf00;
	if (subtype >= 0x400 && subtype <= 0x800)
	{
		if (a->info.reserved <= 0)
			return CCV_NNC_EXEC_INVALID;
		sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(datatype, [&](const auto type) {
			using T = typename ccv_nnc_sycl_bits_t<sizeof(typename decltype(type)::type)>::type;
			_ccv_nnc_sycl_index_select_palettized(queue, params, a->data.u8, subtype >> 8, a->info.reserved, indices->data.i32, (T*)b->data.u8);
		});
	}
	const size_t scale_size = CCV_GET_DATA_TYPE_SIZE(datatype);
	if (ccv_nnc_tensor_nd(a->info.dim) != 2) // The scales are for rows, CUDA doesn't take these either.
		return CCV_NNC_EXEC_INVALID;
	const size_t a_scale_offset = ccv_nnc_tensor_data_size_without_padding(a->info) - params.a_rows * scale_size;
	if (subtype == CCV_NNC_QX_8I_ROWWISE)
	{
		sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(datatype, [&](const auto type) {
			using T = typename decltype(type)::type;
			_ccv_nnc_sycl_index_select_8i_rowwise(queue, params, (const int8_t*)a->data.u8, (const T*)(a->data.u8 + a_scale_offset), indices->data.i32, (T*)b->data.u8);
		});
	}
	if (subtype != CCV_NNC_QX_8I_ROWWISE_X)
		return CCV_NNC_EXEC_INVALID;
	const int format = a->info.reserved;
	switch (format & ~CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) // The ones that ccv_nnc_sycl_decode_qx has.
	{
		case CCV_NNC_QX_8I_ROWWISE_Q6_K:
		case CCV_NNC_QX_8I_ROWWISE_Q5_K:
		case CCV_NNC_QX_8I_ROWWISE_Q4_K:
		case CCV_NNC_QX_8I_ROWWISE_Q3_K:
		case CCV_NNC_QX_8I_ROWWISE_Q2_K:
			break;
		default: // Here, and not when it decodes: by then, there are commands on the stream already.
			throw std::invalid_argument("the packed row-wise int8 format " + std::to_string(format) + " is not supported, only Q2_K to Q6_K are, with or without Hadamard");
	}
	ccv_nnc_tensor_param_t packed_params = a->info;
	packed_params.dim[0] = params.rows;
	const size_t packed_size = ccv_nnc_tensor_data_size_without_padding(packed_params);
	const bool is_contiguous = params.b_stride[1] == 1 && params.b_stride[0] == params.cols;
	ccv_nnc_sycl_workspace_t workspace;
	const size_t packed = workspace.reserve(packed_size);
	const size_t dense = workspace.reserve(is_contiguous ? 0 : params.rows * params.cols * scale_size);
	workspace.commit(stream_context);
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	_ccv_nnc_sycl_index_select_pack(queue, params.a_rows, params.rows, (uint32_t)ccv_nnc_8i_rowwise_x_payload_bits(format, 1, params.cols), (const uint32_t*)a->data.u8, a_scale_offset, indices->data.i32, params.indices_stride, workspace.at<uint32_t>(packed), packed_size - params.rows * scale_size, scale_size);
	if (is_contiguous)
	{
		ccv_nnc_sycl_decode_qx(workspace.at<uint8_t>(packed), packed_params, b->data.u8, stream_context);
		return CCV_NNC_EXEC_SUCCESS;
	}
	ccv_nnc_sycl_decode_qx(workspace.at<uint8_t>(packed), packed_params, workspace.at<uint8_t>(dense), stream_context);
	const int64_t dim[] = { (int64_t)params.rows, params.cols };
	const int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC] = { { params.cols, 1 }, { params.b_stride[0], params.b_stride[1] } };
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views_from_stride<2>(2, dim, stride, &views))
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_move(queue, views, workspace.at<uint8_t>(dense), b->data.u8, scale_size);
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_index_select_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size == 2);
	assert(output_size == 1);
	// A table of embeddings can be the largest tensor of a model, and this takes a few rows of it.
	CCV_NNC_SYCL_BEGIN_UNSTAGED(inputs, input_size, outputs, output_size, stream_context)
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const indices = (const ccv_nnc_tensor_view_t*)inputs[1];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	const int a_cols = a_nd < 2 ? 1 : a->info.dim[1];
	const int b_cols = b_nd < 2 ? 1 : b->info.dim[1];
	if (a_nd == 0 || a_nd > 2 || b_nd > 2 || ccv_nnc_tensor_nd(indices->info.dim) != 1 || a_cols != b_cols || b->info.dim[0] != indices->info.dim[0])
		return CCV_NNC_EXEC_INVALID;
	int64_t a_stride[CCV_NNC_MAX_DIM_ALLOC], b_stride[CCV_NNC_MAX_DIM_ALLOC], indices_stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(a, a_stride);
	ccv_nnc_sycl_tensor_get_stride(b, b_stride);
	ccv_nnc_sycl_tensor_get_stride(indices, indices_stride);
	const _ccv_nnc_sycl_index_select_t params = {
		.a_rows = (size_t)a->info.dim[0],
		.rows = (size_t)b->info.dim[0],
		.cols = (uint32_t)b_cols,
		.a_stride = { a_stride[0], a_nd < 2 ? 1 : a_stride[1] },
		.b_stride = { b_stride[0], b_nd < 2 ? 1 : b_stride[1] },
		.indices_stride = indices_stride[0],
	};
	if (CCV_GET_DATA_TYPE(a->info.datatype) == CCV_QX)
		return _ccv_nnc_sycl_index_select_qx(a, indices, b, params, stream_context);
	if (a->info.datatype != b->info.datatype)
		return CCV_NNC_EXEC_INVALID;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	if (indices->info.datatype == CCV_32S)
		return _ccv_nnc_sycl_index_select_dense(queue, params, CCV_GET_DATA_TYPE_SIZE(a->info.datatype), a->data.u8, indices->data.i32, b->data.u8);
	if (indices->info.datatype != CCV_32F)
		return CCV_NNC_EXEC_INVALID;
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		_ccv_nnc_sycl_index_select_linear(queue, params, (const T*)a->data.u8, indices->data.f32, (T*)b->data.u8);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_INDEX_SELECT_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_index_select_forw;
}
