#include <nnc/sycl/ccv_nnc_sycl.hpp>

// The compares keep NaN, which sycl::min / sycl::max would replace with the limit.
struct ccv_nnc_swish_mul_t {
	float beta;
	float scale;
	float limit;
	float operator()(const float a, const float b) const
	{
		float value = a;
		float gate = b;
		if (limit > 0)
		{
			value = value > limit ? limit : (value < -limit ? -limit : value);
			gate = gate > limit ? limit : gate;
		}
		return scale * value * gate / (1.f + sycl::exp(-beta * gate));
	}
};

// The weight has one value for each run of count / weight_count elements. views are over {a, b, weight, c}.
static int _ccv_nnc_swish_mul_weighted_views(const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const b, const ccv_nnc_tensor_view_t* const weight, const ccv_nnc_tensor_view_t* const c, ccv_nnc_sycl_views_t<4>* const views)
{
	if (!CCV_IS_TENSOR_CONTIGUOUS(weight))
		return 0;
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	const int64_t weight_count = ccv_nnc_tensor_count(weight->info);
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[4][CCV_NNC_MAX_DIM_ALLOC] = {};
	ccv_nnc_sycl_tensor_get_stride(a, stride[0]);
	ccv_nnc_sycl_tensor_get_stride(b, stride[1]);
	ccv_nnc_sycl_tensor_get_stride(c, stride[3]);
	int i, j;
	int64_t count = 1;
	for (i = 0; i < nd; i++)
		dim[i] = a->info.dim[i];
	for (i = 0; i < nd && count < weight_count; i++)
		count *= dim[i];
	if (count == weight_count) // It covers whole leading dimensions, the others can have any stride.
	{
		int64_t weight_stride = 1;
		for (j = i - 1; j >= 0; j--)
		{
			stride[2][j] = weight_stride;
			weight_stride *= dim[j];
		}
		return ccv_nnc_sycl_views_from_stride<4>(nd, dim, stride, views);
	}
	if (!CCV_IS_TENSOR_CONTIGUOUS(a) || !CCV_IS_TENSOR_CONTIGUOUS(b) || !CCV_IS_TENSOR_CONTIGUOUS(c))
		return 0;
	const int64_t total_count = ccv_nnc_tensor_count(a->info);
	if (weight_count == 0 || total_count % weight_count != 0)
		return 0;
	dim[0] = weight_count;
	dim[1] = total_count / weight_count;
	stride[0][0] = stride[1][0] = stride[3][0] = dim[1];
	stride[0][1] = stride[1][1] = stride[3][1] = 1;
	stride[2][0] = 1;
	stride[2][1] = 0;
	return ccv_nnc_sycl_views_from_stride<4>(2, dim, stride, views);
}

static int _ccv_nnc_swish_mul_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const int weighted = cmd.info.swish_mul.weighted;
	assert(input_size == (weighted ? 3 : 2));
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const weight = weighted ? (const ccv_nnc_tensor_view_t*)inputs[2] : 0;
	ccv_nnc_tensor_view_t* const c = (ccv_nnc_tensor_view_t*)outputs[0];
	if (a->info.datatype != c->info.datatype || (weight && weight->info.datatype != a->info.datatype))
		return CCV_NNC_EXEC_INVALID;
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	if (nd != ccv_nnc_tensor_nd(b->info.dim) || nd != ccv_nnc_tensor_nd(c->info.dim))
		return CCV_NNC_EXEC_INVALID;
	int i;
	for (i = 0; i < nd; i++)
		if (a->info.dim[i] != b->info.dim[i] || a->info.dim[i] != c->info.dim[i])
			return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_views_t<3> views;
	ccv_nnc_sycl_views_t<4> weighted_views;
	if (weight ? !_ccv_nnc_swish_mul_weighted_views(a, b, weight, c, &weighted_views) : !ccv_nnc_sycl_views<3>({ a, b, c }, &views))
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_swish_mul_t swish_mul = {
		.beta = cmd.info.swish_mul.beta,
		.scale = cmd.info.swish_mul.scale,
		.limit = cmd.info.swish_mul.clamp,
	};
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto a_type) {
		using A = typename decltype(a_type)::type;
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(b->info.datatype, [&](const auto b_type) {
			using B = typename decltype(b_type)::type;
			const A* const ap = (const A*)a->data.u8;
			const B* const bp = (const B*)b->data.u8;
			A* const cp = (A*)c->data.u8;
			if (weight)
			{
				const A* const wp = (const A*)weight->data.u8;
				ccv_nnc_sycl_for_each(queue, weighted_views, [=](const int64_t* const offset) {
					cp[offset[3]] = (A)((float)wp[offset[2]] * swish_mul((float)ap[offset[0]], (float)bp[offset[1]]));
				});
			} else
				ccv_nnc_sycl_walk_binary(queue, views, ap, bp, cp, swish_mul);
		});
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SWISH_MUL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_swish_mul_forw;
}
