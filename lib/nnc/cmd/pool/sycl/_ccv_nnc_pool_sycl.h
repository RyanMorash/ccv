#ifndef GUARD_ccv_nnc_pool_sycl_internal_h
#define GUARD_ccv_nnc_pool_sycl_internal_h

#include "../../upsample/sycl/_ccv_nnc_image_sycl.h"

// Op describes the pooling:
//
// struct avg_pool_t {
//     static float zero(void); // What to start with.
//     static float add(const float x, const float y);
//     static float reduce(const sycl::group<1>& group, const float x); // Over the x of every work-item.
//     static float store(const float x, const int count); // count is how many elements of the window are inside of a.
// };

enum {
	CCV_NNC_SYCL_POOL_SMALL_COUNT = 64 // Above this window size, a whole work-group does one element of b.
};

// Along h and w.
typedef struct {
	int64_t size[2];
	int64_t stride[2];
	int64_t begin[2];
} ccv_nnc_sycl_pool_window_t;

// The part of the window that is inside of a.
static inline void _ccv_nnc_pool_clip(const ccv_nnc_sycl_pool_window_t& window, const ccv_nnc_sycl_image_t& aimage, const int64_t index[4], int64_t* const offset, int size[2])
{
	*offset = index[0] * aimage.stride[0] + index[1] * aimage.stride[1];
	for (int i = 0; i < 2; i++)
	{
		const int64_t x = index[i + 2] * window.stride[i] - window.begin[i];
		const int64_t start = sycl::max(x, (int64_t)0);
		size[i] = (int)(sycl::min(x + window.size[i], aimage.dim[i + 2]) - start);
		*offset += start * aimage.stride[i + 2];
	}
}

static inline int64_t _ccv_nnc_pool_offset(const ccv_nnc_sycl_image_t& image, const int64_t index[4])
{
	return index[0] * image.stride[0] + index[1] * image.stride[1] + index[2] * image.stride[2] + index[3] * image.stride[3];
}

template<typename Op, bool IS_NCHW, typename T>
static void _ccv_nnc_pool_launch(sycl::queue& queue, const ccv_nnc_sycl_pool_window_t window, const ccv_nnc_sycl_image_t aimage, const ccv_nnc_sycl_image_t bimage, const T* const a, T* const b)
{
	const ccv_nnc_sycl_image_loop_t<IS_NCHW, 1> loop(bimage);
	if (window.size[0] * window.size[1] > CCV_NNC_SYCL_POOL_SMALL_COUNT)
	{
		const size_t local_size = CCV_NNC_SYCL_LOCAL_SIZE;
		queue.parallel_for(sycl::nd_range<1>(loop.count * local_size, local_size), [=](sycl::nd_item<1> item) {
			int64_t index[4], offset;
			int size[2];
			loop.index(item.get_group(0), index);
			_ccv_nnc_pool_clip(window, aimage, index, &offset, size);
			const uint32_t count = (uint32_t)size[0] * size[1];
			float x = Op::zero();
			for (uint32_t i = (uint32_t)item.get_local_id(0); i < count; i += (uint32_t)local_size)
			{
				const uint32_t h = i / (uint32_t)size[1];
				const uint32_t w = i - h * (uint32_t)size[1];
				x = Op::add(x, (float)a[offset + h * aimage.stride[2] + w * aimage.stride[3]]);
			}
			x = Op::reduce(item.get_group(), x);
			if (item.get_local_id(0) == 0)
				b[_ccv_nnc_pool_offset(bimage, index)] = (T)Op::store(x, (int)count);
		});
		return;
	}
	if constexpr (!IS_NCHW)
	{
		constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
		using vector = ccv_nnc_sycl_vector_t<T>;
		if (bimage.dim[1] % V == 0 && ccv_nnc_sycl_image_is_aligned(aimage, a, sizeof(T), 1, V) && ccv_nnc_sycl_image_is_aligned(bimage, b, sizeof(T), 1, V))
		{
			const ccv_nnc_sycl_image_loop_t<IS_NCHW, V> loop(bimage);
			queue.parallel_for(ccv_nnc_sycl_nd_range(loop.count), [=](sycl::nd_item<1> item) {
				const size_t i = item.get_global_id(0);
				if (i >= loop.count)
					return;
				int64_t index[4], offset;
				int size[2], j;
				loop.index(i, index);
				_ccv_nnc_pool_clip(window, aimage, index, &offset, size);
				float x[V];
				for (j = 0; j < V; j++)
					x[j] = Op::zero();
				for (int h = 0; h < size[0]; h++)
					for (int w = 0; w < size[1]; w++)
					{
						const typename vector::type v = vector::load(a + offset + h * aimage.stride[2] + w * aimage.stride[3], 0);
						for (j = 0; j < V; j++)
							x[j] = Op::add(x[j], vector::get(v, j));
					}
				typename vector::type v;
				for (j = 0; j < V; j++)
					vector::set(v, j, Op::store(x[j], size[0] * size[1]));
				vector::store(b + _ccv_nnc_pool_offset(bimage, index), 0, v);
			});
			return;
		}
	}
	queue.parallel_for(ccv_nnc_sycl_nd_range(loop.count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= loop.count)
			return;
		int64_t index[4], offset;
		int size[2];
		loop.index(i, index);
		_ccv_nnc_pool_clip(window, aimage, index, &offset, size);
		float x = Op::zero();
		for (int h = 0; h < size[0]; h++)
			for (int w = 0; w < size[1]; w++)
				x = Op::add(x, (float)a[offset + h * aimage.stride[2] + w * aimage.stride[3]]);
		b[_ccv_nnc_pool_offset(bimage, index)] = (T)Op::store(x, size[0] * size[1]);
	});
}

template<typename Op>
static int _ccv_nnc_pool_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	if (a->info.format != b->info.format || a->info.datatype != b->info.datatype)
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_nd(a->info.dim) < CCV_NNC_MAX_DIM + 1 || ccv_nnc_tensor_nd(b->info.dim) < CCV_NNC_MAX_DIM + 1)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_image_t aimage, bimage;
	if (!ccv_nnc_sycl_image(a, &aimage) || !ccv_nnc_sycl_image(b, &bimage) || aimage.dim[0] != bimage.dim[0] || aimage.dim[1] != bimage.dim[1])
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_pool_window_t window;
	for (int i = 0; i < 2; i++)
	{
		window.size[i] = cmd.info.size.dim[i];
		window.stride[i] = ccv_max(1, hint.stride.dim[i]);
		window.begin[i] = hint.border.begin[i];
		// Every window needs an element inside of a. If the first and the last one have it, all of them do.
		if (window.size[i] <= window.begin[i] || (bimage.dim[i + 2] - 1) * window.stride[i] - window.begin[i] >= aimage.dim[i + 2])
			return CCV_NNC_EXEC_INVALID;
	}
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		if (a->info.format == CCV_TENSOR_FORMAT_NCHW)
			_ccv_nnc_pool_launch<Op, true>(queue, window, aimage, bimage, (const T*)a->data.u8, (T*)b->data.u8);
		else
			_ccv_nnc_pool_launch<Op, false>(queue, window, aimage, bimage, (const T*)a->data.u8, (T*)b->data.u8);
	});
	CCV_NNC_SYCL_END(cmd)
}

#endif
