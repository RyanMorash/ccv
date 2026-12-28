#include "../../upsample/sycl/_ccv_nnc_image_sycl.h"

// Bilinear, and 0 outside of a. The grid has (x, y) for each pixel of b, from -1 to 1.
template<bool IS_NCHW, typename T, typename G>
static void _ccv_nnc_grid_sample_launch(sycl::queue& queue, const ccv_nnc_sycl_image_t aimage, const ccv_nnc_sycl_image_t gimage, const ccv_nnc_sycl_image_t bimage, const int align_corners, const T* const a, const G* const grid, T* const b)
{
	const ccv_nnc_sycl_image_loop_t<IS_NCHW, 1> loop(bimage);
	queue.parallel_for(ccv_nnc_sycl_nd_range(loop.count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= loop.count)
			return;
		int64_t index[4];
		loop.index(i, index);
		const T* const ap = a + index[0] * aimage.stride[0] + index[1] * aimage.stride[1];
		const G* const gp = grid + index[0] * gimage.stride[0] + index[2] * gimage.stride[2] + index[3] * gimage.stride[3];
		const float gx = (float)gp[0];
		const float gy = (float)gp[gimage.stride[1]];
		const float h = aimage.dim[2];
		const float w = aimage.dim[3];
		const float x = align_corners ? (gx + 1) * (w - 1) * 0.5f : ((gx + 1) * w - 1) * 0.5f;
		const float y = align_corners ? (gy + 1) * (h - 1) * 0.5f : ((gy + 1) * h - 1) * 0.5f;
		// Compare in float, x and y can be too large for an integer, or NaN.
		const float x0 = sycl::floor(x);
		const float y0 = sycl::floor(y);
		const auto load = [&](const float y, const float x) {
			return y >= 0 && y < h && x >= 0 && x < w ? (float)ap[(int64_t)y * aimage.stride[2] + (int64_t)x * aimage.stride[3]] : 0.f;
		};
		const float wx1 = x - x0;
		const float wy1 = y - y0;
		const float wx0 = 1 - wx1;
		const float wy0 = 1 - wy1;
		b[index[0] * bimage.stride[0] + index[1] * bimage.stride[1] + index[2] * bimage.stride[2] + index[3] * bimage.stride[3]] =
			(T)(load(y0, x0) * wy0 * wx0 + load(y0, x0 + 1) * wy0 * wx1 + load(y0 + 1, x0) * wy1 * wx0 + load(y0 + 1, x0 + 1) * wy1 * wx1);
	});
}

static int _ccv_nnc_grid_sample_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 2);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const grid = (const ccv_nnc_tensor_view_t*)inputs[1];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	if (a->info.format != b->info.format || a->info.datatype != b->info.datatype || grid->info.format != CCV_TENSOR_FORMAT_NHWC)
		return CCV_NNC_EXEC_INVALID;
	if (grid->info.datatype != CCV_32F && grid->info.datatype != a->info.datatype)
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_nd(a->info.dim) < CCV_NNC_MAX_DIM + 1 || ccv_nnc_tensor_nd(grid->info.dim) < CCV_NNC_MAX_DIM + 1 || ccv_nnc_tensor_nd(b->info.dim) < CCV_NNC_MAX_DIM + 1)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_image_t aimage, gimage, bimage;
	if (!ccv_nnc_sycl_image(a, &aimage) || !ccv_nnc_sycl_image(grid, &gimage) || !ccv_nnc_sycl_image(b, &bimage))
		return CCV_NNC_EXEC_INVALID;
	if (aimage.dim[0] != bimage.dim[0] || aimage.dim[1] != bimage.dim[1])
		return CCV_NNC_EXEC_INVALID;
	if (gimage.dim[0] != bimage.dim[0] || gimage.dim[1] != 2 || gimage.dim[2] != bimage.dim[2] || gimage.dim[3] != bimage.dim[3])
		return CCV_NNC_EXEC_INVALID;
	const int align_corners = cmd.info.grid_sample.align_corners;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		const auto launch = [&](const auto* const gp) {
			if (a->info.format == CCV_TENSOR_FORMAT_NCHW)
				_ccv_nnc_grid_sample_launch<true>(queue, aimage, gimage, bimage, align_corners, (const T*)a->data.u8, gp, (T*)b->data.u8);
			else
				_ccv_nnc_grid_sample_launch<false>(queue, aimage, gimage, bimage, align_corners, (const T*)a->data.u8, gp, (T*)b->data.u8);
		};
		if (grid->info.datatype == CCV_32F)
			launch((const float*)grid->data.u8);
		else
			launch((const T*)grid->data.u8);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GRID_SAMPLE_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_grid_sample_forw;
}
