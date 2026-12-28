#include <nnc/sycl/ccv_nnc_sycl.hpp>
#include <nnc/sycl/ccv_nnc_sycl_sort.hpp>

// Elements of the same value keep their order (as with CUDA, the CPU implementation is not stable). NaN is larger than any other
// value.
static int _ccv_nnc_sort_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 2);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	ccv_nnc_tensor_view_t* const indices = (ccv_nnc_tensor_view_t*)outputs[1];
	if (a->info.datatype != b->info.datatype || indices->info.datatype != CCV_32S)
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_nd(a->info.dim) == 0 && ccv_nnc_tensor_nd(b->info.dim) == 0 && ccv_nnc_tensor_nd(indices->info.dim) == 0)
		return CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_sycl_sort_views_t views;
	if (!ccv_nnc_sycl_sort_views(a, b, indices, cmd.info.sort.along_axis, &views) || views.kth != views.length)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_workspace_t workspace;
	const size_t keys = workspace.reserve(ccv_nnc_sycl_sort_workspace_size(views.runs.count, views.length, views.kth));
	workspace.commit(stream_context);
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES, int32_t>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		ccv_nnc_sycl_sort_tensor(queue, views, !!cmd.info.sort.descending, (const T*)a->data.u8, (T*)b->data.u8, indices->data.i32, workspace.at<uint64_t>(keys));
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SORT_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_sort_forw;
}
