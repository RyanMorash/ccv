#include <nnc/sycl/ccv_nnc_sycl.hpp>

// b = (a - mean) * scale / (sqrt(var) + epsilon) + bias. This is where epsilon goes on CPU, cuDNN has it inside of the square root.
struct batch_norm_channel_t {
	float mean;
	float scale;
	float bias;
};

// views are over a, b, and the channels.
template<typename T>
static void _ccv_nnc_batch_norm(sycl::queue& queue, const ccv_nnc_sycl_views_t<3>& views, const T* const a, T* const b, const batch_norm_channel_t* const channels)
{
	using vector = ccv_nnc_sycl_vector_t<T>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	ccv_nnc_sycl_views_t<3> vectors;
	if (vector::is_aligned(a) && vector::is_aligned(b) && ccv_nnc_sycl_views_vectorize(views, &vectors) && vectors.stride[0][0] == 1 && vectors.stride[1][0] == 1)
	{
		const bool repeat = vectors.stride[2][0] == 0;
		ccv_nnc_sycl_for_each(queue, vectors, [=](const int64_t* const offset) {
			const typename vector::type va = vector::load(a, offset[0], false);
			typename vector::type vb;
			for (int i = 0; i < V; i++)
			{
				const batch_norm_channel_t channel = channels[repeat ? offset[2] : offset[2] * V + i];
				vector::set(vb, i, (vector::get(va, i) - channel.mean) * channel.scale + channel.bias);
			}
			vector::store(b, offset[1], vb);
		});
		return;
	}
	ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
		const batch_norm_channel_t channel = channels[offset[2]];
		b[offset[1]] = (T)(((float)a[offset[0]] - channel.mean) * channel.scale + channel.bias);
	});
}

static int _ccv_nnc_batch_norm_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 5);
	assert(output_size >= 1);
	if (!cmd.info.bnorm.is_test) // Updating the running mean and variance is only for training.
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	if (ccv_nnc_tensor_count(a->info) == 0 && ccv_nnc_tensor_count(b->info) == 0)
		return CCV_NNC_EXEC_SUCCESS;
	if (a->info.datatype != b->info.datatype || ccv_nnc_tensor_nd(b->info.dim) != nd || memcmp(a->info.dim, b->info.dim, sizeof(int) * nd) != 0)
		return CCV_NNC_EXEC_INVALID;
	// What is not reduced are the channels, whatever shape the statistics have.
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[3][CCV_NNC_MAX_DIM_ALLOC];
	bool reduce[CCV_NNC_MAX_DIM_ALLOC] = {};
	ccv_nnc_sycl_tensor_get_stride(a, stride[0]);
	ccv_nnc_sycl_tensor_get_stride(b, stride[1]);
	int i;
	for (i = 0; i < cmd.info.bnorm.count; i++)
	{
		if (cmd.info.bnorm.axis[i] < 0 || cmd.info.bnorm.axis[i] >= nd)
			return CCV_NNC_EXEC_INVALID;
		reduce[cmd.info.bnorm.axis[i]] = true;
	}
	size_t channel_count = 1;
	for (i = nd - 1; i >= 0; i--)
	{
		dim[i] = a->info.dim[i];
		stride[2][i] = reduce[i] ? 0 : (int64_t)channel_count;
		if (!reduce[i])
			channel_count *= dim[i];
	}
	int datatypes[4];
	const void* data[4];
	for (i = 0; i < 4; i++)
	{
		const ccv_nnc_tensor_t* const x = inputs[i + 1];
		if (!x || ccv_nnc_tensor_count(x->info) != channel_count || !CCV_IS_TENSOR_CONTIGUOUS(x) || (x->info.datatype != CCV_32F && x->info.datatype != CCV_16F && x->info.datatype != CCV_16BF))
			return CCV_NNC_EXEC_INVALID;
		datatypes[i] = x->info.datatype;
		data[i] = x->data.u8;
	}
	ccv_nnc_sycl_views_t<3> views;
	if (!ccv_nnc_sycl_views_from_stride(nd, dim, stride, &views))
		return CCV_NNC_EXEC_INVALID;
	const float epsilon = cmd.info.bnorm.epsilon;
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
		ccv_nnc_sycl_workspace_t workspace;
		const size_t channel_offset = workspace.reserve(sizeof(batch_norm_channel_t) * channel_count);
		workspace.commit(stream_context);
		batch_norm_channel_t* const channels = workspace.at<batch_norm_channel_t>(channel_offset);
		const int scale_datatype = datatypes[0], bias_datatype = datatypes[1], mean_datatype = datatypes[2], var_datatype = datatypes[3];
		const void* const scale = data[0];
		const void* const bias = data[1];
		const void* const mean = data[2];
		const void* const var = data[3];
		queue.parallel_for(ccv_nnc_sycl_nd_range(channel_count), [=](sycl::nd_item<1> item) {
			const size_t i = item.get_global_id(0);
			if (i >= channel_count)
				return;
			batch_norm_channel_t channel;
			channel.mean = ccv_nnc_sycl_load(mean, mean_datatype, i);
			channel.scale = ccv_nnc_sycl_load(scale, scale_datatype, i) / (sycl::sqrt(ccv_nnc_sycl_load(var, var_datatype, i)) + epsilon);
			channel.bias = ccv_nnc_sycl_load(bias, bias_datatype, i);
			channels[i] = channel;
		});
		_ccv_nnc_batch_norm(queue, views, (const T*)a->data.u8, (T*)b->data.u8, channels);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_BATCH_NORM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_batch_norm_forw;
}
