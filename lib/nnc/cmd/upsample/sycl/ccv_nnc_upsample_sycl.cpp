#include "_ccv_nnc_image_sycl.h"

// Where element i of b is in a, along h or w.
//
// The CPU implementation computes this as (i + 0.5) * scale in double, with the scale in float. The coordinate decides which pixel
// is the nearest, and its fraction is the weight, computing in float is not enough for either. A float is an integer of 24 bits and
// an exponent though, thus, the exact coordinate is (i * step + begin) >> shift with 64-bit integers.
typedef struct {
	int64_t size;
	int64_t step;
	int64_t begin;
	float unit; // 1 / (1 << shift).
	int shift;
	int align_corners;
	int is_power_of_2; // Only for nearest, it is i >> shift.
} ccv_nnc_sycl_upsample_scale_t;

static ccv_nnc_sycl_upsample_scale_t _ccv_nnc_upsample_scale(const int type, const int align_corners, const int64_t adim, const int64_t bdim)
{
	ccv_nnc_sycl_upsample_scale_t scale = {};
	scale.size = adim;
	scale.align_corners = align_corners;
	if (type == CCV_NNC_UPSAMPLE_NEAREST && !align_corners)
		for (int i = 0; i < 8; i++)
			if (bdim == (adim << i))
			{
				scale.shift = i;
				scale.is_power_of_2 = 1;
				return scale;
			}
	const float ratio = align_corners ? (float)(adim - 1) / ccv_max(1, bdim - 1) : (float)adim / bdim;
	int exponent;
	const int64_t multiplier = (int64_t)(frexpf(ratio, &exponent) * (1 << 24));
	scale.shift = 24 - exponent;
	if (align_corners)
		scale.step = multiplier;
	else {
		// (i + 0.5) * ratio, and bilinear is relative to the center of the first pixel.
		scale.step = 2 * multiplier;
		scale.begin = type == CCV_NNC_UPSAMPLE_NEAREST ? multiplier : multiplier - ((int64_t)1 << scale.shift);
		++scale.shift;
	}
	scale.unit = ldexpf(1, -scale.shift);
	return scale;
}

static inline int64_t _ccv_nnc_upsample_nearest(const ccv_nnc_sycl_upsample_scale_t& scale, const int64_t i)
{
	if (scale.is_power_of_2)
		return i >> scale.shift;
	if (!scale.align_corners)
		return sycl::min((i * scale.step + scale.begin) >> scale.shift, scale.size - 1);
	// The CPU implementation rounds to float before it adds 0.5.
	const float x = (float)(i * scale.step) * scale.unit;
	const int64_t x0 = (int64_t)x;
	return sycl::min(x0 + (x - x0 >= 0.5f ? 1 : 0), scale.size - 1);
}

typedef struct {
	int64_t i0;
	int64_t i1;
	float w0;
	float w1;
} ccv_nnc_sycl_upsample_coeff_t;

static inline ccv_nnc_sycl_upsample_coeff_t _ccv_nnc_upsample_bilinear(const ccv_nnc_sycl_upsample_scale_t& scale, const int64_t i)
{
	ccv_nnc_sycl_upsample_coeff_t coeff;
	const float x = (float)(i * scale.step + scale.begin) * scale.unit;
	coeff.i0 = sycl::min((int64_t)x, scale.size - 1);
	// Before the center of the first pixel, both are the first pixel. The CPU implementation has (int)(x + 1) here, that rounds up to
	// one pixel too far if x is right below 1, 2, 4, 8, ...
	coeff.i1 = x < 0 ? 0 : sycl::min(coeff.i0 + 1, scale.size - 1);
	coeff.w1 = x - coeff.i0;
	coeff.w0 = 1 - coeff.w1;
	return coeff;
}

// Copies elements, T is the unsigned integer of the same size. IS_ALIGNED is for b, and also for a if the format is NHWC.
template<typename T, bool IS_NCHW, bool IS_ALIGNED>
static void _ccv_nnc_upsample_nearest_launch(sycl::queue& queue, const ccv_nnc_sycl_image_t aimage, const ccv_nnc_sycl_image_t bimage, const ccv_nnc_sycl_upsample_scale_t yscale, const ccv_nnc_sycl_upsample_scale_t xscale, const T* const a, T* const b)
{
	constexpr int V = 16 / sizeof(T);
	using vector = sycl::vec<T, V>;
	const ccv_nnc_sycl_image_loop_t<IS_NCHW, V> loop(bimage);
	queue.parallel_for(ccv_nnc_sycl_nd_range(loop.count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= loop.count)
			return;
		int64_t index[4];
		loop.index(i, index);
		const T* const ap = a + index[0] * aimage.stride[0] + index[1] * aimage.stride[1] + _ccv_nnc_upsample_nearest(yscale, index[2]) * aimage.stride[2];
		T* const bp = b + index[0] * bimage.stride[0] + index[1] * bimage.stride[1] + index[2] * bimage.stride[2] + index[3] * bimage.stride[3];
		const int count = (int)sycl::min(bimage.dim[loop.inner] - index[loop.inner], (int64_t)V);
		if constexpr (IS_NCHW)
		{
			if (IS_ALIGNED && count == V)
			{
				vector v;
				for (int j = 0; j < V; j++)
					v[j] = ap[_ccv_nnc_upsample_nearest(xscale, index[3] + j) * aimage.stride[3]];
				*(vector*)bp = v;
			} else
				for (int j = 0; j < count; j++)
					bp[j * bimage.stride[3]] = ap[_ccv_nnc_upsample_nearest(xscale, index[3] + j) * aimage.stride[3]];
		} else {
			const T* const apx = ap + _ccv_nnc_upsample_nearest(xscale, index[3]) * aimage.stride[3];
			if (IS_ALIGNED && count == V)
				*(vector*)bp = *(const vector*)apx;
			else
				for (int j = 0; j < count; j++)
					bp[j * bimage.stride[1]] = apx[j * aimage.stride[1]];
		}
	});
}

// This is what a decoder does most of the time: twice the size in NCHW, both aligned. Every work-item loads 8 bytes and stores 16.
template<typename T>
static void _ccv_nnc_upsample_nearest_2x_nchw_launch(sycl::queue& queue, const ccv_nnc_sycl_image_t aimage, const ccv_nnc_sycl_image_t bimage, const ccv_nnc_sycl_upsample_scale_t yscale, const T* const a, T* const b)
{
	constexpr int V = 16 / sizeof(T);
	const ccv_nnc_sycl_image_loop_t<true, V> loop(bimage);
	queue.parallel_for(ccv_nnc_sycl_nd_range(loop.count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= loop.count)
			return;
		int64_t index[4];
		loop.index(i, index);
		const T* const ap = a + index[0] * aimage.stride[0] + index[1] * aimage.stride[1] + _ccv_nnc_upsample_nearest(yscale, index[2]) * aimage.stride[2] + index[3] / 2;
		T* const bp = b + index[0] * bimage.stride[0] + index[1] * bimage.stride[1] + index[2] * bimage.stride[2] + index[3];
		const int count = (int)sycl::min(bimage.dim[3] - index[3], (int64_t)V);
		if (count < V)
		{
			for (int j = 0; j < count; j++)
				bp[j] = ap[j / 2];
			return;
		}
		sycl::vec<uint32_t, 4> v;
		if constexpr (sizeof(T) == 2)
		{
			const sycl::vec<uint16_t, 4> x = *(const sycl::vec<uint16_t, 4>*)ap;
			for (int j = 0; j < 4; j++)
				v[j] = (uint32_t)x[j] * 0x10001;
		} else {
			const sycl::vec<uint32_t, 2> x = *(const sycl::vec<uint32_t, 2>*)ap;
			for (int j = 0; j < 4; j++)
				v[j] = x[j / 2];
		}
		*(sycl::vec<uint32_t, 4>*)bp = v;
	});
}

template<typename T, bool IS_NCHW, bool IS_ALIGNED>
static void _ccv_nnc_upsample_bilinear_launch(sycl::queue& queue, const ccv_nnc_sycl_image_t aimage, const ccv_nnc_sycl_image_t bimage, const ccv_nnc_sycl_upsample_scale_t yscale, const ccv_nnc_sycl_upsample_scale_t xscale, const T* const a, T* const b)
{
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	using vector = ccv_nnc_sycl_vector_t<T>;
	const ccv_nnc_sycl_image_loop_t<IS_NCHW, V> loop(bimage);
	queue.parallel_for(ccv_nnc_sycl_nd_range(loop.count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= loop.count)
			return;
		int64_t index[4];
		loop.index(i, index);
		const ccv_nnc_sycl_upsample_coeff_t y = _ccv_nnc_upsample_bilinear(yscale, index[2]);
		const T* const ap = a + index[0] * aimage.stride[0] + index[1] * aimage.stride[1];
		const T* const ap0 = ap + y.i0 * aimage.stride[2];
		const T* const ap1 = ap + y.i1 * aimage.stride[2];
		T* const bp = b + index[0] * bimage.stride[0] + index[1] * bimage.stride[1] + index[2] * bimage.stride[2] + index[3] * bimage.stride[3];
		const int count = (int)sycl::min(bimage.dim[loop.inner] - index[loop.inner], (int64_t)V);
		if constexpr (IS_NCHW)
		{
			const auto sample = [&](const int j) {
				const ccv_nnc_sycl_upsample_coeff_t x = _ccv_nnc_upsample_bilinear(xscale, index[3] + j);
				const int64_t x0 = x.i0 * aimage.stride[3];
				const int64_t x1 = x.i1 * aimage.stride[3];
				return (float)ap0[x0] * x.w0 * y.w0 + (float)ap0[x1] * x.w1 * y.w0 + (float)ap1[x0] * x.w0 * y.w1 + (float)ap1[x1] * x.w1 * y.w1;
			};
			if (IS_ALIGNED && count == V)
			{
				typename vector::type v;
				for (int j = 0; j < V; j++)
					vector::set(v, j, sample(j));
				vector::store(bp, 0, v);
			} else
				for (int j = 0; j < count; j++)
					bp[j * bimage.stride[3]] = (T)sample(j);
		} else {
			const ccv_nnc_sycl_upsample_coeff_t x = _ccv_nnc_upsample_bilinear(xscale, index[3]);
			const T* const ap00 = ap0 + x.i0 * aimage.stride[3];
			const T* const ap01 = ap0 + x.i1 * aimage.stride[3];
			const T* const ap10 = ap1 + x.i0 * aimage.stride[3];
			const T* const ap11 = ap1 + x.i1 * aimage.stride[3];
			const float w00 = x.w0 * y.w0;
			const float w01 = x.w1 * y.w0;
			const float w10 = x.w0 * y.w1;
			const float w11 = x.w1 * y.w1;
			if (IS_ALIGNED && count == V)
			{
				const typename vector::type v00 = vector::load(ap00, 0);
				const typename vector::type v01 = vector::load(ap01, 0);
				const typename vector::type v10 = vector::load(ap10, 0);
				const typename vector::type v11 = vector::load(ap11, 0);
				typename vector::type v;
				for (int j = 0; j < V; j++)
					vector::set(v, j, vector::get(v00, j) * w00 + vector::get(v01, j) * w01 + vector::get(v10, j) * w10 + vector::get(v11, j) * w11);
				vector::store(bp, 0, v);
			} else
				for (int j = 0; j < count; j++)
				{
					const int64_t c = j * aimage.stride[1];
					bp[j * bimage.stride[1]] = (T)((float)ap00[c] * w00 + (float)ap01[c] * w01 + (float)ap10[c] * w10 + (float)ap11[c] * w11);
				}
		}
	});
}

static int _ccv_nnc_upsample_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size >= 1);
	assert(output_size >= 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const int type = cmd.info.upsample.type;
	const int align_corners = cmd.info.upsample.align_corners;
	if (type != CCV_NNC_UPSAMPLE_NEAREST && type != CCV_NNC_UPSAMPLE_BILINEAR)
		return CCV_NNC_EXEC_INVALID;
	if (a->info.format != b->info.format || a->info.datatype != b->info.datatype || ccv_nnc_tensor_nd(a->info.dim) != ccv_nnc_tensor_nd(b->info.dim))
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_nd(b->info.dim) == 0) // Both are empty.
		return CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_sycl_image_t aimage, bimage;
	if (!ccv_nnc_sycl_image(a, &aimage) || !ccv_nnc_sycl_image(b, &bimage) || aimage.dim[0] != bimage.dim[0] || aimage.dim[1] != bimage.dim[1])
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_sycl_upsample_scale_t yscale = _ccv_nnc_upsample_scale(type, align_corners, aimage.dim[2], bimage.dim[2]);
	const ccv_nnc_sycl_upsample_scale_t xscale = _ccv_nnc_upsample_scale(type, align_corners, aimage.dim[3], bimage.dim[3]);
	const int is_nchw = a->info.format == CCV_TENSOR_FORMAT_NCHW;
	const size_t datatype_size = CCV_GET_DATA_TYPE_SIZE(a->info.datatype);
	const int V = type == CCV_NNC_UPSAMPLE_NEAREST ? 16 / datatype_size : CCV_NNC_SYCL_VECTOR_SIZE;
	const bool is_aligned = ccv_nnc_sycl_image_is_aligned(bimage, b->data.u8, datatype_size, is_nchw ? 3 : 1, V) &&
		(is_nchw || ccv_nnc_sycl_image_is_aligned(aimage, a->data.u8, datatype_size, 1, V));
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto datatype) {
		using T = typename decltype(datatype)::type;
		using bits = typename ccv_nnc_sycl_bits_t<sizeof(T)>::type;
		if (type == CCV_NNC_UPSAMPLE_NEAREST && is_nchw && is_aligned && xscale.is_power_of_2 && xscale.shift == 1 && ccv_nnc_sycl_image_is_aligned(aimage, a->data.u8, datatype_size, 3, V / 2))
		{
			_ccv_nnc_upsample_nearest_2x_nchw_launch(queue, aimage, bimage, yscale, (const bits*)a->data.u8, (bits*)b->data.u8);
			return;
		}
		const auto launch = [&](const auto is_nchw, const auto is_aligned) {
			if (type == CCV_NNC_UPSAMPLE_NEAREST)
				_ccv_nnc_upsample_nearest_launch<bits, is_nchw(), is_aligned()>(queue, aimage, bimage, yscale, xscale, (const bits*)a->data.u8, (bits*)b->data.u8);
			else
				_ccv_nnc_upsample_bilinear_launch<T, is_nchw(), is_aligned()>(queue, aimage, bimage, yscale, xscale, (const T*)a->data.u8, (T*)b->data.u8);
		};
		if (is_nchw)
			is_aligned ? launch(std::true_type(), std::true_type()) : launch(std::true_type(), std::false_type());
		else
			is_aligned ? launch(std::false_type(), std::true_type()) : launch(std::false_type(), std::false_type());
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_UPSAMPLE_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_upsample_forw;
}
