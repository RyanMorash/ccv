/**
 * Makes the tests that were written for CUDA run on the SYCL backend. The makefile force-includes this (-include) into every test
 * in this directory if ccv is configured with SYCL, nothing else should include it.
 *
 * A test names a CUDA backend either in its guard, or as the backend of a command. Both become CCV_NNC_BACKEND_GPU_SYCL. With
 * CCV_NNC_SYCL_ALIAS_MPS (make SYCL_ALIAS_MPS=1), the same happens for the tests that are only for MPS.
 */
#ifndef GUARD_ccv_nnc_sycl_backend_alias_h
#define GUARD_ccv_nnc_sycl_backend_alias_h

// The enum in here has the real names, thus, it has to come first.
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <math.h>
#include "case.h"

#define CCV_NNC_BACKEND_GPU_REF CCV_NNC_BACKEND_GPU_SYCL
#define CCV_NNC_BACKEND_GPU_CUBLAS CCV_NNC_BACKEND_GPU_SYCL
#define CCV_NNC_BACKEND_GPU_CUDNN CCV_NNC_BACKEND_GPU_SYCL
#ifdef CCV_NNC_SYCL_ALIAS_MPS
#define CCV_NNC_BACKEND_MPS CCV_NNC_BACKEND_GPU_SYCL
#endif

// mpsblas.tests asks the Metal backend for what the device can do, which doesn't exist here. It can do nothing.
#define CCV_NNC_SYCL_ALIAS_NO_MFA(name) \
int ccv_nnc_sycl_alias_##name(void) __asm__(#name); \
__attribute__((weak)) int ccv_nnc_sycl_alias_##name(void) { return 0; }
CCV_NNC_SYCL_ALIAS_NO_MFA(ccv_nnc_default_mfa_context)
CCV_NNC_SYCL_ALIAS_NO_MFA(ccv_nnc_mfa_has_neural_accelerators)
CCV_NNC_SYCL_ALIAS_NO_MFA(ccv_nnc_mfa_segmented_scaled_gemm_fuses_packed_format)

// The comparisons with a tolerance in case.h and ccv_nnc_tensor_eq accept NaN for any value. That is the most likely result of a
// kernel that is wrong, hence, both have to be NaN here.
static inline int ccv_nnc_sycl_alias_one_is_nan(const double a, const double b)
{
	return !isnan(a) != !isnan(b);
}

static inline int ccv_nnc_sycl_alias_tensor_eq(const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const b)
{
	const size_t count = ccv_nnc_tensor_count(a->info);
	size_t i;
	if (a->info.datatype == b->info.datatype && CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b) && count == ccv_nnc_tensor_count(b->info) && CCV_TENSOR_GET_MEMORY(a->info.type) == CCV_TENSOR_CPU_MEMORY && CCV_TENSOR_GET_MEMORY(b->info.type) == CCV_TENSOR_CPU_MEMORY)
		for (i = 0; i < count; i++)
			if ((a->info.datatype == CCV_32F && ccv_nnc_sycl_alias_one_is_nan(a->data.f32[i], b->data.f32[i])) ||
				(a->info.datatype == CCV_64F && ccv_nnc_sycl_alias_one_is_nan(a->data.f64[i], b->data.f64[i])))
				return -1;
	return ccv_nnc_tensor_eq(a, b);
}
#define ccv_nnc_tensor_eq(a, b) ccv_nnc_sycl_alias_tensor_eq(a, b)

#undef REQUIRE_EQ_WITH_TOLERANCE
#define REQUIRE_EQ_WITH_TOLERANCE(a, b, t, err, ...) { \
if (ccv_nnc_sycl_alias_one_is_nan((double)(a), (double)(b)) || (double)((a) - (b)) > (t) || (double)((a) - (b)) < -(t)) \
{ \
	printf("\n\tREQUIRE_EQ_WITH_TOLERANCE: %s:%d: %s(%lg) != %s(%lg) | +-%lg, " err, __FILE__, __LINE__, #a, (double)(a), #b, (double)(b), (double)(t), ##__VA_ARGS__); \
	ABORT_CASE; \
} }

#undef REQUIRE_ARRAY_EQ_WITH_TOLERANCE
#define REQUIRE_ARRAY_EQ_WITH_TOLERANCE(type, a, b, len, t, err, ...) { \
int __case_i__; \
for (__case_i__ = 0; __case_i__ < (len); __case_i__++) \
	if (ccv_nnc_sycl_alias_one_is_nan((double)((type*)(a))[__case_i__], (double)((type*)(b))[__case_i__]) || (double)(((type*)(a))[__case_i__] - ((type*)(b))[__case_i__]) > (t) || (double)(((type*)(a))[__case_i__] - ((type*)(b))[__case_i__]) < -(t)) \
	{ \
		printf("\n\tREQUIRE_ARRAY_EQ_WITH_TOLERANCE: %s:%d: %s[%d](%lg) != %s[%d](%lg) | +-%lg, " err, __FILE__, __LINE__, #a, __case_i__, (double)((type*)(a))[__case_i__], #b, __case_i__, (double)((type*)(b))[__case_i__], (double)(t), ##__VA_ARGS__); \
		ABORT_CASE; \
	} }

#endif
