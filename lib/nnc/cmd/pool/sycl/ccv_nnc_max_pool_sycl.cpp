#include "_ccv_nnc_pool_sycl.h"
#include <limits>

// A NaN in the window has to reach b, neither a comparison nor sycl::maximum does that by itself.
struct ccv_nnc_sycl_max_pool_t {
	static float zero(void) { return -std::numeric_limits<float>::infinity(); }
	static float add(const float x, const float y) { return y > x || sycl::isnan(y) ? y : x; }
	static float reduce(const sycl::group<1>& group, const float x)
	{
		const bool is_nan = sycl::isnan(x);
		const float y = sycl::reduce_over_group(group, is_nan ? zero() : x, sycl::maximum<float>());
		return sycl::any_of_group(group, is_nan) ? std::numeric_limits<float>::quiet_NaN() : y;
	}
	static float store(const float x, const int count) { return x; }
};

REGISTER_COMMAND_BACKEND(CCV_NNC_MAX_POOL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_pool_forw<ccv_nnc_sycl_max_pool_t>;
}
