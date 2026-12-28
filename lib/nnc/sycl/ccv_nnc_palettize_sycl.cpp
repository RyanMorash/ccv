#include "ccv_nnc_sycl.hpp"
#include <string>

// MARK - Palettize

// Data types only matter for their size here, the palette holds the values.
template<int QBITS, typename T>
static void _ccv_nnc_sycl_depalettize(sycl::queue& queue, const uint8_t* const input, const int number_in_blocks, T* const output, const size_t output_length)
{
	// These are the sizes that ccv_nnc_palettize uses, they are not the same as number_in_blocks * QBITS / 8 when that has a remainder.
	const size_t code_size = QBITS == 8 ? number_in_blocks : (QBITS == 4 ? number_in_blocks / 2 : (QBITS == 6 ? number_in_blocks / 4 * 3 : number_in_blocks / 8 * QBITS));
	const size_t palette_size = sizeof(T) << QBITS;
	const size_t block_size = palette_size + code_size;
	// 8 codes are always whole bytes, QBITS of them, most significant bit first.
	const uint32_t oct_count = (uint32_t)((number_in_blocks + 7) / 8);
	const size_t block_count = (output_length + number_in_blocks - 1) / number_in_blocks;
	const size_t count = block_count * oct_count;
	using vector = sycl::vec<T, 8>;
	// Tensors always are, but the block size can be anything.
	const bool is_aligned = number_in_blocks % 8 == 0 && block_size % 4 == 0 && ((uintptr_t)input & 3) == 0 && ((uintptr_t)output & (sizeof(vector) - 1)) == 0;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		// This is less than the device memory in bytes over 8 (elements) over 2 (bytes at least each), 32-bit is enough.
		const uint32_t k = (uint32_t)item.get_global_id(0);
		const uint32_t i = k / oct_count;
		const uint32_t j = (k - i * oct_count) * 8;
		const size_t offset = (size_t)i * number_in_blocks + j;
		if (offset >= output_length)
			return;
		const int length = (int)sycl::min(output_length - offset, (size_t)sycl::min((uint32_t)number_in_blocks - j, 8u));
		const uint8_t* const block = input + i * block_size;
		const T* const palette = (const T*)block;
		const uint32_t code_offset = j / 8 * QBITS;
		uint64_t code = 0;
		if (length == 8 && is_aligned)
		{
			// Whole words are 2 to 3 times faster than bytes.
			const uint32_t* const words = (const uint32_t*)(block + palette_size) + (code_offset >> 2);
			const int shift = (code_offset & 3) * 8;
			uint64_t bytes = words[0];
			if (QBITS > 4)
			{
				bytes = (bytes | ((uint64_t)words[1] << 32)) >> shift;
				if (shift + QBITS * 8 > 64)
					bytes |= (uint64_t)words[2] << (64 - shift);
			}
			for (int x = 0; x < QBITS; x++)
				code = (code << 8) | ((bytes >> (x * 8)) & 0xff);
			vector values;
			for (int x = 0; x < 8; x++)
				values[x] = palette[(code >> ((7 - x) * QBITS)) & ((1 << QBITS) - 1)];
			*(vector*)(output + offset) = values;
			return;
		}
		const uint8_t* const codes = block + palette_size + code_offset;
		const int byte_count = (length * QBITS + 7) / 8; // Not more than this, there may be nothing behind it.
		for (int x = 0; x < QBITS; x++)
			code = (code << 8) | (x < byte_count ? codes[x] : 0);
		for (int x = 0; x < length; x++)
			output[offset + x] = palette[(code >> ((7 - x) * QBITS)) & ((1 << QBITS) - 1)];
	});
}

template<typename T>
static void _ccv_nnc_sycl_depalettize_qbits(sycl::queue& queue, const void* const input, const int qbits, const int number_in_blocks, void* const output, const size_t output_length)
{
	switch (qbits)
	{
		case 4:
			_ccv_nnc_sycl_depalettize<4>(queue, (const uint8_t*)input, number_in_blocks, (T*)output, output_length);
			return;
		case 5:
			_ccv_nnc_sycl_depalettize<5>(queue, (const uint8_t*)input, number_in_blocks, (T*)output, output_length);
			return;
		case 6:
			_ccv_nnc_sycl_depalettize<6>(queue, (const uint8_t*)input, number_in_blocks, (T*)output, output_length);
			return;
		case 7:
			_ccv_nnc_sycl_depalettize<7>(queue, (const uint8_t*)input, number_in_blocks, (T*)output, output_length);
			return;
		case 8:
			_ccv_nnc_sycl_depalettize<8>(queue, (const uint8_t*)input, number_in_blocks, (T*)output, output_length);
			return;
	}
	throw std::invalid_argument("cannot depalettize " + std::to_string(qbits) + " bits");
}

static void _ccv_nnc_sycl_depalettize_launch(sycl::queue& queue, const void* const input, const int datatype, const int qbits, const int number_in_blocks, void* const output, const size_t output_length)
{
	if (!output_length)
		return;
	if (number_in_blocks <= 0)
		throw std::invalid_argument("cannot depalettize without a block size");
	const int result = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_REAL_TYPES>(datatype, [&](const auto type) {
		using T = typename ccv_nnc_sycl_bits_t<sizeof(typename decltype(type)::type)>::type;
		_ccv_nnc_sycl_depalettize_qbits<T>(queue, input, qbits, number_in_blocks, output, output_length);
	});
	if (result != CCV_NNC_EXEC_SUCCESS)
		throw std::invalid_argument("cannot depalettize to this data type");
}

// MARK - 8I Row-wise

// The CPU decoder truncates to 16-bit floating points, this rounds to the nearest, as CUDA and MPS do.
template<typename T>
static void _ccv_nnc_sycl_dequantize_8i_rowwise(sycl::queue& queue, const int8_t* const input, const size_t row_length, const T* const scales, T* const output, const size_t output_length)
{
	using type = ccv_nnc_sycl_compute_t<T>;
	using vector_q = ccv_nnc_sycl_vector_t<int8_t>;
	using vector_t = ccv_nnc_sycl_vector_t<T>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (row_length % V == 0 && vector_q::is_aligned(input) && vector_t::is_aligned(output))
	{
		const size_t vector_count = row_length / V;
		queue.parallel_for(ccv_nnc_sycl_nd_range(output_length / V), [=](sycl::nd_item<1> item) {
			const size_t i = item.get_global_id(0);
			if (i >= output_length / V)
				return;
			const type scale = (type)scales[(uint32_t)i / (uint32_t)vector_count]; // The memory is not large enough to need more bits.
			const typename vector_q::type q = vector_q::load(input, i);
			typename vector_t::type values;
			for (int j = 0; j < V; j++)
				vector_t::set(values, j, (type)vector_q::get(q, j) * scale);
			vector_t::store(output, i, values);
		});
		return;
	}
	queue.parallel_for(ccv_nnc_sycl_nd_range(output_length), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i < output_length)
			output[i] = (T)((type)input[i] * (type)scales[i / row_length]);
	});
}

static void _ccv_nnc_sycl_dequantize_8i_rowwise_launch(sycl::queue& queue, const void* const input, const int datatype, const size_t input_length, const size_t row_length, void* const output, const size_t output_length)
{
	if (!output_length)
		return;
	const size_t scale_offset = (output_length + 127) & ~(size_t)127;
	if (row_length == 0 || output_length % row_length != 0 || input_length < scale_offset + output_length / row_length * CCV_GET_DATA_TYPE_SIZE(datatype))
		throw std::invalid_argument("the size of the row-wise int8 data doesn't match its shape");
	const int result = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_REAL_TYPES>(datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		_ccv_nnc_sycl_dequantize_8i_rowwise(queue, (const int8_t*)input, row_length, (const T*)((const uint8_t*)input + scale_offset), (T*)output, output_length);
	});
	if (result != CCV_NNC_EXEC_SUCCESS)
		throw std::invalid_argument("cannot dequantize row-wise int8 to this data type");
}

// MARK - 8I Row-wise, Packed

// See _ccv_nnc_8i_rowwise_packed_decode_group in ccv_nnc_8i_rowwise.c. A group is size codes of code_bits each, followed by a
// multiplier and an offset, everything least significant bit first. Bits is a function (bit, bits) to read from the group. The
// value of each code is scale * code + offset, that fits in int8, and is multiplied by the scale of the row afterwards.
template<int FORMAT> struct _ccv_nnc_sycl_8i_rowwise_x_group_t;

template<> struct _ccv_nnc_sycl_8i_rowwise_x_group_t<CCV_NNC_QX_8I_ROWWISE_Q6_K> {
	enum { size = 8, code_bits = 6, bits = 52 };
	template<typename Bits> static int code(const Bits& get, const int i) { return (int)(get(i * 6, 6) ^ 32) - 32; }
	template<typename Bits> static int scale(const Bits& get) { return (int)get(48, 2) + 1; }
	template<typename Bits> static int offset(const Bits& get) { return (int)(get(50, 2) ^ 2) - 2; }
};

template<> struct _ccv_nnc_sycl_8i_rowwise_x_group_t<CCV_NNC_QX_8I_ROWWISE_Q5_K> {
	enum { size = 16, code_bits = 5, bits = 88 };
	template<typename Bits> static int code(const Bits& get, const int i) { return (int)get(i * 5, 5) - 16; }
	template<typename Bits> static int scale(const Bits& get) { return (int)get(80, 3) + 1; }
	template<typename Bits> static int offset(const Bits& get) { return (int)get(83, 5) - 16; }
};

template<> struct _ccv_nnc_sycl_8i_rowwise_x_group_t<CCV_NNC_QX_8I_ROWWISE_Q4_K> {
	enum { size = 16, code_bits = 4, bits = 72 };
	template<typename Bits> static int code(const Bits& get, const int i) { return (int)get(i * 4, 4) - 8; }
	template<typename Bits> static int scale(const Bits& get) { return (int)get(64, 4) + 1; }
	template<typename Bits> static int offset(const Bits& get) { return (int)get(68, 4) - 8; }
};

template<> struct _ccv_nnc_sycl_8i_rowwise_x_group_t<CCV_NNC_QX_8I_ROWWISE_Q3_K> {
	enum { size = 16, code_bits = 3, bits = 56 };
	template<typename Bits> static int code(const Bits& get, const int i) { return (int)get(i * 3, 3) - 4; }
	template<typename Bits> static int scale(const Bits& get) { return (int)get(48, 5) + 1; }
	template<typename Bits> static int offset(const Bits& get) { return ((int)get(53, 3) - 4) * 2; }
};

template<> struct _ccv_nnc_sycl_8i_rowwise_x_group_t<CCV_NNC_QX_8I_ROWWISE_Q2_K> {
	enum { size = 16, code_bits = 2, bits = 42 };
	template<typename Bits> static int code(const Bits& get, const int i) { return (int)get(i * 2, 2); }
	template<typename Bits> static int scale(const Bits& get) { return (int)get(32, 6) + 1; }
	template<typename Bits> static int offset(const Bits& get) { return -(int)get(38, 4) * 8; }
};

// The int8 value of each code of group k.
template<int FORMAT>
static inline void _ccv_nnc_sycl_8i_rowwise_x_group(const uint32_t* const input, const size_t k, int* const values)
{
	using group_t = _ccv_nnc_sycl_8i_rowwise_x_group_t<FORMAT>;
	constexpr int WORDS = (group_t::bits + 31) / 32; // When the first bit is bit 0.
	const size_t first_bit = k * group_t::bits;
	const uint32_t* const data = input + (first_bit >> 5);
	const int shift = (int)(first_bit & 31);
	uint32_t words[WORDS];
	uint32_t word = data[0];
	for (int x = 0; x < WORDS; x++)
	{
		// The last group may end where the memory ends.
		const uint32_t next = (x + 1) * 32 < shift + group_t::bits ? data[x + 1] : 0;
		words[x] = (uint32_t)((((uint64_t)next << 32) | word) >> shift);
		word = next;
	}
	const auto get = [&](const int bit, const int bits) {
		uint32_t v = words[bit >> 5] >> (bit & 31);
		if ((bit & 31) + bits > 32)
			v |= words[(bit >> 5) + 1] << (32 - (bit & 31));
		return v & ((1u << bits) - 1);
	};
	const int scale = group_t::scale(get);
	const int offset = group_t::offset(get);
	for (int x = 0; x < group_t::size; x++)
		values[x] = group_t::code(get, x) * scale + offset;
}

// Without scales, the output is the int8 value of each code.
template<int FORMAT, typename T>
static void _ccv_nnc_sycl_dequantize_8i_rowwise_x(sycl::queue& queue, const uint32_t* const input, const size_t row_length, const T* const scales, T* const output, const size_t output_length)
{
	using group_t = _ccv_nnc_sycl_8i_rowwise_x_group_t<FORMAT>;
	using type = ccv_nnc_sycl_compute_t<T>;
	const uint32_t groups_per_row = (uint32_t)((row_length + group_t::size - 1) / group_t::size);
	const size_t count = output_length / row_length * groups_per_row;
	using vector = sycl::vec<typename ccv_nnc_sycl_bits_t<sizeof(T)>::type, 8>;
	const bool is_aligned = row_length % 8 == 0 && ((uintptr_t)output & (sizeof(vector) - 1)) == 0;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		const size_t k = item.get_global_id(0);
		if (k >= count)
			return;
		const uint32_t i = (uint32_t)k / groups_per_row;
		const size_t j = ((uint32_t)k - i * groups_per_row) * (size_t)group_t::size;
		int codes[group_t::size];
		_ccv_nnc_sycl_8i_rowwise_x_group<FORMAT>(input, k, codes);
		T values[group_t::size];
		if constexpr (std::is_same_v<T, int8_t>)
		{
			for (int x = 0; x < group_t::size; x++)
				values[x] = (int8_t)codes[x];
		} else {
			const type row_scale = (type)scales[i];
			for (int x = 0; x < group_t::size; x++)
				values[x] = (T)((type)codes[x] * row_scale);
		}
		T* const row = output + i * row_length + j;
		if (j + group_t::size <= row_length && is_aligned)
			for (int x = 0; x < group_t::size; x += 8)
			{
				vector v;
				for (int y = 0; y < 8; y++)
					v[y] = sycl::bit_cast<typename vector::element_type>(values[x + y]);
				*(vector*)(row + x) = v;
			}
		else if (j + group_t::size <= row_length)
			for (int x = 0; x < group_t::size; x++)
				row[x] = values[x];
		else
			for (size_t x = 0; x < row_length - j; x++)
				row[x] = values[x];
	});
}

// 16 consecutive values for each work-item of a sub-group, see ccv_nnc_sycl_hadamard_256.
template<typename T>
static inline void _ccv_nnc_sycl_hadamard_256_store(T* const output, const T* const values, const bool is_aligned)
{
	using vector = sycl::vec<typename ccv_nnc_sycl_bits_t<sizeof(T)>::type, 8>;
	if (is_aligned)
		for (int x = 0; x < 16; x += 8)
		{
			vector v;
			for (int y = 0; y < 8; y++)
				v[y] = sycl::bit_cast<typename vector::element_type>(values[x + y]);
			*(vector*)(output + x) = v;
		}
	else
		for (int x = 0; x < 16; x++)
			output[x] = values[x];
}

static inline sycl::nd_range<1> _ccv_nnc_sycl_hadamard_256_nd_range(const size_t block_count)
{
	return ccv_nnc_sycl_nd_range(block_count * CCV_NNC_SYCL_HADAMARD_SUB_GROUP_SIZE);
}

static inline size_t _ccv_nnc_sycl_hadamard_256_block(const sycl::nd_item<1>& item)
{
	const sycl::sub_group sub_group = item.get_sub_group();
	return item.get_group_linear_id() * sub_group.get_group_linear_range() + sub_group.get_group_linear_id();
}

// The rows are rotated back. The codes are integers, thus, this only rounds once, when it multiplies them by the scale.
template<int FORMAT, typename T>
static void _ccv_nnc_sycl_dequantize_8i_rowwise_x_hadamard_256(sycl::queue& queue, const uint32_t* const input, const size_t row_length, const T* const scales, T* const output, const size_t output_length)
{
	using group_t = _ccv_nnc_sycl_8i_rowwise_x_group_t<FORMAT>;
	using type = ccv_nnc_sycl_compute_t<T>;
	static_assert(16 % group_t::size == 0, "a work-item has 16 values");
	const size_t block_count = output_length / CCV_NNC_SYCL_HADAMARD_SIZE;
	const uint32_t blocks_per_row = (uint32_t)(row_length / CCV_NNC_SYCL_HADAMARD_SIZE);
	const bool is_aligned = ((uintptr_t)output & (sizeof(T) * 8 - 1)) == 0;
	queue.parallel_for(_ccv_nnc_sycl_hadamard_256_nd_range(block_count), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(CCV_NNC_SYCL_HADAMARD_SUB_GROUP_SIZE)]] {
		const size_t block = _ccv_nnc_sycl_hadamard_256_block(item);
		if (block >= block_count)
			return;
		const sycl::sub_group sub_group = item.get_sub_group();
		const size_t i = block * 16 + sub_group.get_local_linear_id();
		int codes[16];
		for (int x = 0; x < 16; x += group_t::size)
			_ccv_nnc_sycl_8i_rowwise_x_group<FORMAT>(input, i * (16 / group_t::size) + x / group_t::size, codes + x);
		float rotated[16];
		for (int x = 0; x < 16; x++)
			rotated[x] = (float)codes[x];
		ccv_nnc_sycl_hadamard_256(sub_group, rotated);
		const type scale = (type)scales[(uint32_t)block / blocks_per_row] * (type)0.0625;
		T values[16];
		for (int x = 0; x < 16; x++)
			values[x] = (T)((type)rotated[x] * scale);
		_ccv_nnc_sycl_hadamard_256_store(output + i * 16, values, is_aligned);
	});
}

template<typename T>
static void _ccv_nnc_sycl_hadamard_256(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const T* const a, const int64_t a_stride, T* const b)
{
	const ccv_nnc_sycl_views_t<2> v = views;
	const size_t count = views.count;
	const bool is_32_bit = count <= UINT32_MAX;
	using vector = sycl::vec<typename ccv_nnc_sycl_bits_t<sizeof(T)>::type, 8>;
	const auto is_aligned = [&](const int i, const T* const ptr) {
		bool aligned = ((uintptr_t)ptr & (sizeof(vector) - 1)) == 0;
		for (int j = 0; j < v.nd; j++)
			aligned = aligned && (v.dim[j] == 1 || v.stride[i][j] % 8 == 0);
		return aligned;
	};
	const bool a_is_aligned = a_stride == 1 && is_aligned(0, a);
	const bool b_is_aligned = is_aligned(1, b);
	queue.parallel_for(_ccv_nnc_sycl_hadamard_256_nd_range(count), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(CCV_NNC_SYCL_HADAMARD_SUB_GROUP_SIZE)]] {
		const size_t block = _ccv_nnc_sycl_hadamard_256_block(item);
		if (block >= count)
			return;
		const sycl::sub_group sub_group = item.get_sub_group();
		const int64_t first = (int64_t)sub_group.get_local_linear_id() * 16;
		int64_t offset[2];
		ccv_nnc_sycl_unravel<2>(v.nd, v.dim, v.stride, block, is_32_bit, offset);
		const T* const row = a + offset[0] + first * a_stride;
		float rotated[16];
		if (a_is_aligned)
			for (int x = 0; x < 16; x += 8)
			{
				const vector values = *(const vector*)(row + x);
				for (int y = 0; y < 8; y++)
				{
					const typename vector::element_type value = values[y];
					rotated[x + y] = (float)sycl::bit_cast<T>(value);
				}
			}
		else
			for (int x = 0; x < 16; x++)
				rotated[x] = (float)row[x * a_stride];
		ccv_nnc_sycl_hadamard_256(sub_group, rotated);
		T values[16];
		for (int x = 0; x < 16; x++)
			values[x] = (T)(rotated[x] * 0.0625f);
		_ccv_nnc_sycl_hadamard_256_store(b + offset[1] + first, values, b_is_aligned);
	});
}

void ccv_nnc_sycl_hadamard_256_launch(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const int datatype, const void* const a, const int64_t a_stride, void* const b)
{
	if (!views.count)
		return;
	const int result = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		_ccv_nnc_sycl_hadamard_256(queue, views, (const T*)a, a_stride, (T*)b);
	});
	if (result != CCV_NNC_EXEC_SUCCESS)
		throw std::invalid_argument("cannot rotate this data type");
}

static size_t _ccv_nnc_sycl_8i_rowwise_x_scale_offset(const int datatype, const size_t input_length, const size_t row_length, const int format, const size_t output_length)
{
	switch (format & ~CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
	{
		case CCV_NNC_QX_8I_ROWWISE_Q6_K:
		case CCV_NNC_QX_8I_ROWWISE_Q5_K:
		case CCV_NNC_QX_8I_ROWWISE_Q4_K:
		case CCV_NNC_QX_8I_ROWWISE_Q3_K:
		case CCV_NNC_QX_8I_ROWWISE_Q2_K:
			break;
		default:
			throw std::invalid_argument("the packed row-wise int8 format " + std::to_string(format) + " is not supported, only Q2_K to Q6_K are, with or without Hadamard");
	}
	if ((format & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) && row_length % CCV_NNC_SYCL_HADAMARD_SIZE != 0)
		throw std::invalid_argument("packed row-wise int8 data with Hadamard needs rows of a multiple of 256");
	if (row_length == 0 || output_length % row_length != 0)
		throw std::invalid_argument("the size of the packed row-wise int8 data doesn't match its shape");
	const size_t row_count = output_length / row_length;
	const size_t scale_offset = ((size_t)((ccv_nnc_8i_rowwise_x_payload_bits(format, row_count, row_length) + 7) / 8) + 127) & ~(size_t)127;
	if (input_length < scale_offset + row_count * CCV_GET_DATA_TYPE_SIZE(datatype))
		throw std::invalid_argument("the size of the packed row-wise int8 data doesn't match its shape");
	return scale_offset;
}

template<typename T>
static void _ccv_nnc_sycl_dequantize_8i_rowwise_x_format(sycl::queue& queue, const void* const input, const size_t row_length, const int format, const T* const scales, T* const output, const size_t output_length)
{
	const auto dequantize = [&](const auto codec) {
		constexpr int FORMAT = decltype(codec)::value;
		if constexpr (!std::is_same_v<T, int8_t>) // The rotated codes would not be integers of 8 bits.
			if (format & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
			{
				_ccv_nnc_sycl_dequantize_8i_rowwise_x_hadamard_256<FORMAT>(queue, (const uint32_t*)input, row_length, scales, output, output_length);
				return;
			}
		_ccv_nnc_sycl_dequantize_8i_rowwise_x<FORMAT>(queue, (const uint32_t*)input, row_length, scales, output, output_length);
	};
	switch (format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK)
	{
		case CCV_NNC_QX_8I_ROWWISE_Q6_K:
			dequantize(std::integral_constant<int, CCV_NNC_QX_8I_ROWWISE_Q6_K>());
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q5_K:
			dequantize(std::integral_constant<int, CCV_NNC_QX_8I_ROWWISE_Q5_K>());
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q4_K:
			dequantize(std::integral_constant<int, CCV_NNC_QX_8I_ROWWISE_Q4_K>());
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q3_K:
			dequantize(std::integral_constant<int, CCV_NNC_QX_8I_ROWWISE_Q3_K>());
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q2_K:
			dequantize(std::integral_constant<int, CCV_NNC_QX_8I_ROWWISE_Q2_K>());
			break;
	}
}

static void _ccv_nnc_sycl_dequantize_8i_rowwise_x_launch(sycl::queue& queue, const void* const input, const int datatype, const size_t input_length, const size_t row_length, const int format, void* const output, const size_t output_length)
{
	if (!output_length)
		return;
	const size_t scale_offset = _ccv_nnc_sycl_8i_rowwise_x_scale_offset(datatype, input_length, row_length, format, output_length);
	const int result = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_REAL_TYPES>(datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		_ccv_nnc_sycl_dequantize_8i_rowwise_x_format(queue, input, row_length, format, (const T*)((const uint8_t*)input + scale_offset), (T*)output, output_length);
	});
	if (result != CCV_NNC_EXEC_SUCCESS)
		throw std::invalid_argument("cannot dequantize packed row-wise int8 to this data type");
}

// MARK - Entry Points

void ccv_nnc_sycl_decode_qx(const void* const input, const ccv_nnc_tensor_param_t params, void* const output, ccv_nnc_stream_context_t* const stream_context)
{
	if (CCV_GET_DATA_TYPE(params.datatype) != CCV_QX)
		throw std::invalid_argument("the tensor is not quantized");
	const size_t count = ccv_nnc_tensor_count(params);
	if (!count)
		return;
	if (!input || !output)
		throw std::invalid_argument("decode with a null pointer");
	const int datatype = (params.datatype & 0xff) << 12;
	const int subtype = params.datatype & 0xf00;
	const int row_length = params.dim[ccv_nnc_tensor_nd(params.dim) - 1];
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	if (subtype >= 0x400 && subtype <= 0x800)
		_ccv_nnc_sycl_depalettize_launch(queue, input, datatype, subtype >> 8, params.reserved, output, count);
	else if (subtype == CCV_NNC_QX_8I_ROWWISE)
		_ccv_nnc_sycl_dequantize_8i_rowwise_launch(queue, input, datatype, ccv_nnc_tensor_data_size_without_padding(params), row_length, output, count);
	else if (subtype == CCV_NNC_QX_8I_ROWWISE_X)
		_ccv_nnc_sycl_dequantize_8i_rowwise_x_launch(queue, input, datatype, ccv_nnc_tensor_data_size_without_padding(params), row_length, params.reserved, output, count);
	else
		throw std::invalid_argument("the quantized format " + std::to_string(subtype >> 8) + " is not supported");
}

static void _ccv_nnc_sycl_unpack_8i_rowwise_x_launch(sycl::queue& queue, const void* const input, const int datatype, const size_t input_length, const size_t row_length, const int format, void* const output, const size_t output_length)
{
	if (!output_length)
		return;
	const size_t scale_offset = _ccv_nnc_sycl_8i_rowwise_x_scale_offset(datatype, input_length, row_length, format, output_length);
	_ccv_nnc_sycl_dequantize_8i_rowwise_x_format<int8_t>(queue, input, row_length, format, 0, (int8_t*)output, output_length);
	queue.memcpy((uint8_t*)output + ((output_length + 127) & ~(size_t)127), (const uint8_t*)input + scale_offset, output_length / row_length * CCV_GET_DATA_TYPE_SIZE(datatype));
}

void ccv_nnc_sycl_unpack_8i_rowwise_x(const void* const input, const ccv_nnc_tensor_param_t params, void* const output, ccv_nnc_stream_context_t* const stream_context)
{
	if (!input || !output)
		throw std::invalid_argument("unpack with a null pointer");
	_ccv_nnc_sycl_unpack_8i_rowwise_x_launch(ccv_nnc_stream_context_get_queue(stream_context), input, ccv_nnc_sycl_dense_datatype(params), ccv_nnc_tensor_data_size_without_padding(params), params.dim[ccv_nnc_tensor_nd(params.dim) - 1], params.reserved, output, ccv_nnc_tensor_count(params));
}

// For callers in C. On the NULL stream, nothing else knows that it has to wait for this, thus, wait here.
template<typename F>
static void _ccv_nnc_sycl_decode(const char* const function, const void* const output, ccv_nnc_stream_context_t* const stream_context, const F f)
{
	try {
		if (!output)
			throw std::invalid_argument("decode to a null pointer");
		if (!stream_context)
			ccv_nnc_sycl_use_device_of(output);
		sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
		{
			ccv_nnc_tensor_t tensor = {};
			tensor.info.type = CCV_TENSOR_GPU_MEMORY;
			tensor.data.u8 = (uint8_t*)output;
			ccv_nnc_tensor_t* const outputs[] = { &tensor };
			const ccv_nnc_sycl_managed_scope_t managed(stream_context, 0, 0, outputs, 1); // The same as for the output of a command.
			f(queue);
		}
		if (!stream_context)
			queue.wait_and_throw();
	} catch (const std::exception& e) {
		(void)ccv_nnc_sycl_report(function, e);
	}
}

size_t ccv_nnc_compat_qx_dense_data_size(const ccv_nnc_tensor_param_t params)
{
	assert(CCV_GET_DATA_TYPE(params.datatype) == CCV_QX);
	ccv_nnc_tensor_param_t dense_params = params;
	dense_params.datatype = (params.datatype & 0xff) << 12;
	dense_params.reserved = 0;
	return ccv_nnc_tensor_data_size(dense_params);
}

void ccv_nnc_compat_depalettize(const void* input, const int datatype, const size_t input_length, const int qbits, const int number_in_blocks, void* output, const size_t output_length, ccv_nnc_stream_context_t* const stream_context)
{
	_ccv_nnc_sycl_decode(__func__, output, stream_context, [&](sycl::queue& queue) {
		_ccv_nnc_sycl_depalettize_launch(queue, input, datatype, qbits, number_in_blocks, output, output_length);
	});
}

void ccv_nnc_compat_dequantize_8i_rowwise(const void* input, const int datatype, const size_t input_length, const size_t row_length, void* output, const size_t output_length, ccv_nnc_stream_context_t* const stream_context)
{
	_ccv_nnc_sycl_decode(__func__, output, stream_context, [&](sycl::queue& queue) {
		_ccv_nnc_sycl_dequantize_8i_rowwise_launch(queue, input, datatype, input_length, row_length, output, output_length);
	});
}

void ccv_nnc_compat_dequantize_8i_rowwise_x_fp(const void* input, const int datatype, const size_t input_length, const size_t row_length, const int format, void* output, const size_t output_length, ccv_nnc_stream_context_t* const stream_context)
{
	_ccv_nnc_sycl_decode(__func__, output, stream_context, [&](sycl::queue& queue) {
		_ccv_nnc_sycl_dequantize_8i_rowwise_x_launch(queue, input, datatype, input_length, row_length, format, output, output_length);
	});
}

void ccv_nnc_compat_dequantize_8i_rowwise_x(const void* input, const int datatype, const size_t input_length, const size_t row_length, const int format, void* output, const size_t output_length, ccv_nnc_stream_context_t* const stream_context)
{
	_ccv_nnc_sycl_decode(__func__, output, stream_context, [&](sycl::queue& queue) {
		_ccv_nnc_sycl_unpack_8i_rowwise_x_launch(queue, input, datatype, input_length, row_length, format, output, output_length);
	});
}

void ccv_nnc_compat_decode_qx(const void* input, const ccv_nnc_tensor_param_t params, void* output, ccv_nnc_stream_context_t* const stream_context)
{
	_ccv_nnc_sycl_decode(__func__, output, stream_context, [&](sycl::queue& queue) {
		ccv_nnc_sycl_decode_qx(input, params, output, stream_context);
	});
}

// Many published models have weights with the Hadamard rotation, for example the 4-bit S versions of Draw Things. The commands of this backend
// rotate in ccv_nnc_sycl_decode_qx, or in GEMM, these two are only here for callers in C.
static void _ccv_nnc_sycl_hadamard_256_contiguous(sycl::queue& queue, const void* const input, const int datatype, const size_t length, void* const output)
{
	if (length % CCV_NNC_SYCL_HADAMARD_SIZE != 0)
		throw std::invalid_argument("can only rotate blocks of 256 values");
	ccv_nnc_sycl_views_t<2> views = {};
	views.nd = 1;
	views.dim[0] = views.count = length / CCV_NNC_SYCL_HADAMARD_SIZE;
	views.stride[0][0] = views.stride[1][0] = CCV_NNC_SYCL_HADAMARD_SIZE;
	ccv_nnc_sycl_hadamard_256_launch(queue, views, datatype, input, 1, output);
}

void ccv_nnc_compat_dequantize_8i_rowwise_x_fp_hadamard_256(const void* input, const int datatype, const size_t input_length, const size_t row_length, const int format, void* output, const size_t output_length, const void* activation, const size_t activation_length, void* activation_output, ccv_nnc_stream_context_t* const stream_context)
{
	_ccv_nnc_sycl_decode(__func__, output, stream_context, [&](sycl::queue& queue) {
		_ccv_nnc_sycl_dequantize_8i_rowwise_x_launch(queue, input, datatype, input_length, row_length, format & ~CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, output, output_length);
	});
	ccv_nnc_compat_hadamard_256(activation, datatype, activation_length, activation_output, stream_context);
}

void ccv_nnc_compat_hadamard_256(const void* input, const int datatype, const size_t length, void* output, ccv_nnc_stream_context_t* const stream_context)
{
	if (!length) // Then, there may be no memory for it either.
		return;
	_ccv_nnc_sycl_decode(__func__, output, stream_context, [&](sycl::queue& queue) {
		_ccv_nnc_sycl_hadamard_256_contiguous(queue, input, datatype, length, output);
	});
}

// oneDNN multiplies row-wise int8 weights directly, a command doesn't need these.
int ccv_nnc_compat_8i_rowwise_gemm_supported(const int datatype, const void* const a, const void* const w, const void* const bias, const void* const b, const int m, const int n, const int k, size_t* const workspace_size)
{
	return 0;
}

int ccv_nnc_compat_8i_rowwise_gemm(const int datatype, const void* const a, const void* const w, const void* const bias, void* const b, const int m, const int n, const int k, void* const workspace, ccv_nnc_stream_context_t* const stream_context)
{
	return 0;
}
