#include "_ccv_nnc_gemm_sycl.h"

#ifdef HAVE_ONEDNN
// The rows of a are grouped into segments: the next counts[i] rows are multiplied with the weights (and get the bias) at indices[i],
// or if that is negative, there is no such segment. The rows behind the last segment are not written.
static int _ccv_nnc_segmented_gemm_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size >= 4);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const indices = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const counts = (const ccv_nnc_tensor_view_t*)inputs[2];
	const ccv_nnc_tensor_view_t* const w = (const ccv_nnc_tensor_view_t*)inputs[3];
	const ccv_nnc_tensor_view_t* const bias = input_size > 4 ? (const ccv_nnc_tensor_view_t*)inputs[4] : 0;
	const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)outputs[0];
	if (b->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	if (a->info.dim[0] == 0 || w->info.dim[0] == 0 || CCV_GET_DATA_TYPE(b->info.datatype) == CCV_QX)
		return CCV_NNC_EXEC_INVALID;
	const size_t count = ccv_nnc_tensor_count(indices->info);
	if (indices->info.datatype != CCV_32S || counts->info.datatype != CCV_32S || ccv_nnc_tensor_count(counts->info) != count || !CCV_IS_TENSOR_CONTIGUOUS(indices) || !CCV_IS_TENSOR_CONTIGUOUS(counts))
		return CCV_NNC_EXEC_INVALID;
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int w_nd = ccv_nnc_tensor_nd(w->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	// Batches of segments are not supported, more dimensions before that are.
	if (b_nd >= 3 && b->info.dim[b_nd - 3] != 1)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_gemm_param_t params = {};
	const int nd = params.nd = ccv_max(b_nd, 2) + 1;
	const int m = nd - 3, k = nd - 2, n = nd - 1;
	const int no_transpose[2] = {};
	for (int i = 0; i < m; i++)
		params.dim[i] = b->info.dim[i];
	params.dim[m] = b_nd > 1 ? b->info.dim[b_nd - 2] : 1;
	params.dim[k] = a_nd > 1 && cmd.info.blas.transpose_a[0] != cmd.info.blas.transpose_a[1] ? a->info.dim[a_nd - 2] : a->info.dim[a_nd - 1];
	params.dim[n] = b->info.dim[b_nd - 1];
	// One segment of the weights and of the bias, and the stride to the next.
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_tensor_view_t w_segment = ccv_nnc_get_tensor_view((const ccv_nnc_tensor_t*)w);
	ccv_nnc_sycl_tensor_get_stride(w, stride);
	const int w_count = w_nd >= 3 ? w->info.dim[w_nd - 3] : 1;
	const int64_t w_stride = w_nd >= 3 ? stride[w_nd - 3] : 0;
	w_segment.type |= CCV_TENSOR_VIEW;
	for (int i = 0; i < w_nd; i++)
		w_segment.stride[i] = stride[i];
	if (w_nd >= 3)
		w_segment.info.dim[w_nd - 3] = 1;
	ccv_nnc_tensor_view_t bias_segment = {};
	int64_t bias_stride = 0;
	if (bias)
	{
		const int bias_nd = ccv_nnc_tensor_nd(bias->info.dim);
		bias_segment = ccv_nnc_get_tensor_view((const ccv_nnc_tensor_t*)bias);
		ccv_nnc_sycl_tensor_get_stride(bias, stride);
		bias_segment.type |= CCV_TENSOR_VIEW;
		for (int i = 0; i < bias_nd; i++)
			bias_segment.stride[i] = stride[i];
		// The rows of a matrix are the segments. With more dimensions, it is like the weights.
		const int bias_dim = bias_nd >= 3 ? bias_nd - 3 : (bias_nd == 2 ? 0 : -1);
		if ((bias_dim >= 0 ? bias->info.dim[bias_dim] : 1) != w_count)
			return CCV_NNC_EXEC_INVALID;
		if (bias_dim >= 0)
		{
			bias_stride = stride[bias_dim];
			bias_segment.info.dim[bias_dim] = 1;
		}
	}
	if (!ccv_nnc_sycl_gemm_stride(a, cmd.info.blas.transpose_a, params, m, k, &params.a) ||
		!ccv_nnc_sycl_gemm_stride(&w_segment, cmd.info.blas.transpose_b, params, k, n, &params.w) ||
		(bias && !ccv_nnc_sycl_gemm_stride(&bias_segment, no_transpose, params, m, n, &params.bias)) ||
		!ccv_nnc_sycl_gemm_stride(b, no_transpose, params, m, n, &params.b))
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_gemm_t gemm(stream_context);
	// The scales of row-wise int8 weights are along n, if every segment is a transposed matrix.
	const bool is_rowwise = w->info.dim[w_nd - 1] == params.dim[k] && w_nd > 1 && cmd.info.blas.transpose_b[0] != cmd.info.blas.transpose_b[1] && ccv_nnc_tensor_count(w->info) == (size_t)w_count * params.dim[k] * params.dim[n];
	if (!gemm.tensor(a, &params.a, 0) || !gemm.tensor(w, &params.w, is_rowwise ? &params.scale : 0) || (bias && !gemm.tensor(bias, &params.bias, 0)) || !gemm.tensor(b, &params.b, 0))
		return CCV_NNC_EXEC_INVALID;
	// How many rows each segment has is only known on the GPU, thus, this has to wait.
	std::vector<int> host_indices(count), host_counts(count);
	ccv_nnc_sycl_copy(stream_context, host_indices.data(), CCV_TENSOR_CPU_MEMORY, indices->data.i32, indices->info.type, sizeof(int) * count);
	ccv_nnc_sycl_copy(stream_context, host_counts.data(), CCV_TENSOR_CPU_MEMORY, counts->data.i32, counts->info.type, sizeof(int) * count);
	int64_t offset = 0;
	for (size_t i = 0; i < count; i++)
	{
		if (host_indices[i] < 0)
			continue;
		if (host_indices[i] >= w_count || host_counts[i] < 0 || offset + host_counts[i] > params.dim[m])
			return CCV_NNC_EXEC_INVALID;
		if (host_counts[i] == 0)
			continue;
		ccv_nnc_sycl_gemm_param_t segment = params;
		segment.dim[m] = host_counts[i];
		segment.a.offset += offset * params.a.stride[m] * CCV_GET_DATA_TYPE_SIZE(params.a.datatype);
		segment.w.offset += host_indices[i] * w_stride * CCV_GET_DATA_TYPE_SIZE(params.w.datatype);
		segment.scale.offset += host_indices[i] * params.dim[n] * CCV_GET_DATA_TYPE_SIZE(params.scale.datatype);
		segment.bias.offset += host_indices[i] * bias_stride * CCV_GET_DATA_TYPE_SIZE(params.bias.datatype);
		segment.b.offset += offset * params.b.stride[m] * CCV_GET_DATA_TYPE_SIZE(params.b.datatype);
		if (!gemm.add(segment))
			return CCV_NNC_EXEC_INVALID;
		offset += host_counts[i];
	}
	gemm.run();
	return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_END(cmd)
}
#endif

REGISTER_COMMAND_BACKEND(CCV_NNC_SEGMENTED_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
#ifdef HAVE_ONEDNN
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_segmented_gemm_forw;
#endif
}
