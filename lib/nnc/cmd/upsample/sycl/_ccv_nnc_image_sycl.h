#ifndef GUARD_ccv_nnc_image_sycl_internal_h
#define GUARD_ccv_nnc_image_sycl_internal_h

#include <nnc/sycl/ccv_nnc_sycl.hpp>

// Shared by the commands that look at the neighbors of a pixel (upsample, pool, grid sample).

// A tensor as [n, c, h, w], whatever the format is. Strides are in elements.
typedef struct {
	int64_t dim[4];
	int64_t stride[4];
} ccv_nnc_sycl_image_t;

// Without n or c, these are 1. Returns 0 if the tensor has another number of dimensions than 2 to 4.
CCV_WARN_UNUSED(static inline int) ccv_nnc_sycl_image(const ccv_nnc_tensor_view_t* const a, ccv_nnc_sycl_image_t* const image)
{
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	if (nd < CCV_NNC_MAX_DIM || nd > CCV_NNC_MAX_DIM + 2)
		return 0;
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(a, stride);
	const int is_nchw = a->info.format == CCV_TENSOR_FORMAT_NCHW;
	const int hw = nd == 2 ? 0 : nd - 3 + is_nchw;
	const int axis[4] = { nd == 4 ? 0 : -1, nd == 2 ? -1 : (is_nchw ? hw - 1 : hw + 2), hw, hw + 1 };
	for (int i = 0; i < 4; i++)
	{
		image->dim[i] = axis[i] >= 0 ? a->info.dim[axis[i]] : 1;
		image->stride[i] = axis[i] >= 0 ? stride[axis[i]] : 0;
	}
	return 1;
}

// Whether every V elements along dimension inner are contiguous, and aligned to V elements.
CCV_WARN_UNUSED(static inline bool) ccv_nnc_sycl_image_is_aligned(const ccv_nnc_sycl_image_t& image, const void* const data, const size_t datatype_size, const int inner, const int V)
{
	if (((uintptr_t)data & (V * datatype_size - 1)) != 0 || image.stride[inner] != 1)
		return false;
	for (int i = 0; i < 4; i++)
		if (i != inner && image.dim[i] > 1 && image.stride[i] % V != 0)
			return false;
	return true;
}

template<typename I>
static inline void ccv_nnc_sycl_image_unravel(const int64_t dim[4], const size_t i, int64_t index[4])
{
	I rest = (I)i;
	for (int j = 0; j < 3; j++)
	{
		const I next = rest / (I)dim[j];
		index[j] = rest - next * (I)dim[j];
		rest = next;
	}
	index[3] = rest;
}

// Goes through an image in the order it is in memory, V elements along the innermost dimension at once (the last ones can be fewer).
template<bool IS_NCHW, int V>
struct ccv_nnc_sycl_image_loop_t {
	static constexpr int inner = IS_NCHW ? 3 : 1;
	size_t count;
	int64_t dim[4]; // Innermost first.
	bool is_32_bit; // 64-bit divisions are emulated.
	explicit ccv_nnc_sycl_image_loop_t(const ccv_nnc_sycl_image_t& image)
	{
		dim[0] = (image.dim[inner] + V - 1) / V;
		dim[1] = image.dim[IS_NCHW ? 2 : 3];
		dim[2] = image.dim[IS_NCHW ? 1 : 2];
		dim[3] = image.dim[0];
		count = (size_t)dim[0] * dim[1] * dim[2] * dim[3];
		is_32_bit = count <= UINT32_MAX;
	}
	// Where the first of these V elements is, as [n, c, h, w].
	void index(const size_t i, int64_t index[4]) const
	{
		int64_t j[4];
		if (is_32_bit)
			ccv_nnc_sycl_image_unravel<uint32_t>(dim, i, j);
		else
			ccv_nnc_sycl_image_unravel<size_t>(dim, i, j);
		index[0] = j[3];
		index[1] = IS_NCHW ? j[2] : j[0] * V;
		index[2] = IS_NCHW ? j[1] : j[2];
		index[3] = IS_NCHW ? j[0] * V : j[1];
	}
};

#endif
