#include "_ccv_nnc_pool_sycl.h"

struct ccv_nnc_sycl_avg_pool_t {
	static float zero(void) { return 0; }
	static float add(const float x, const float y) { return x + y; }
	static float reduce(const sycl::group<1>& group, const float x) { return sycl::reduce_over_group(group, x, sycl::plus<float>()); }
	static float store(const float x, const int count) { return x / count; } // The border doesn't count.
};

REGISTER_COMMAND_BACKEND(CCV_NNC_AVERAGE_POOL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_pool_forw<ccv_nnc_sycl_avg_pool_t>;
}
