#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// RANDOM_NORMAL and RANDOM_UNIFORM. The values are not the ones from CPU, thus, look at the distribution.

TEST_SETUP()
{
	ccv_nnc_init();
}

enum { COUNT = 1 << 20 };

typedef struct {
	double mean;
	double std;
	double min;
	double max;
	double correlation; // Between neighbors.
	int same; // How many neighbors are the same.
	int nonfinite;
} distribution_t;

static distribution_t _distribution(const float* const x)
{
	distribution_t d = {
		.min = x[0],
		.max = x[0],
	};
	int i;
	for (i = 0; i < COUNT; i++)
	{
		d.nonfinite += !isfinite(x[i]);
		d.mean += x[i];
		d.min = ccv_min(d.min, x[i]);
		d.max = ccv_max(d.max, x[i]);
	}
	d.mean /= COUNT;
	for (i = 0; i < COUNT; i++)
	{
		d.std += (x[i] - d.mean) * (x[i] - d.mean);
		if (i > 0)
		{
			d.correlation += (x[i] - d.mean) * (x[i - 1] - d.mean);
			d.same += x[i] == x[i - 1];
		}
	}
	d.correlation /= d.std;
	d.std = sqrt(d.std / COUNT);
	return d;
}

// Returns values that are allocated with ccmalloc.
static float* _random(ccv_nnc_cmd_t cmd, const int datatype, const int device_id, ccv_nnc_stream_context_t* const stream_context, int* const status)
{
	ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, COUNT / 64, 64);
	params.datatype = datatype;
	const parity_tensor_t t = parity_tensor_new(params, 0, device_id);
	parity_tensor_upload(t);
	cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	*status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(t.tensor), stream_context);
	ccv_nnc_stream_context_wait(stream_context);
	parity_tensor_download(t);
	float* const x = (float*)ccmalloc(sizeof(float) * COUNT);
	parity_to_float(t.host->data.u8, x, COUNT, datatype);
	parity_tensor_free(t);
	return x;
}

static const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };

static void _run(const ccv_nnc_cmd_t cmd, const int device_id, const int datatype, distribution_t* const d, int* const status, int* const is_same_seed_same, int* const is_next_same)
{
	int type = CCV_STREAM_CONTEXT_GPU, i;
	CCV_STREAM_SET_DEVICE_ID(type, device_id);
	ccv_nnc_stream_context_t* const stream_context = ccv_nnc_stream_context_new(type);
	float* x[3];
	int statuses[3];
	ccv_nnc_stream_context_set_seed(stream_context, 42);
	x[0] = _random(cmd, datatype, device_id, stream_context, statuses);
	x[1] = _random(cmd, datatype, device_id, stream_context, statuses + 1);
	ccv_nnc_stream_context_set_seed(stream_context, 42);
	x[2] = _random(cmd, datatype, device_id, stream_context, statuses + 2);
	*status = statuses[0] ? statuses[0] : (statuses[1] ? statuses[1] : statuses[2]);
	*d = _distribution(x[0]);
	*is_next_same = memcmp(x[0], x[1], sizeof(float) * COUNT) == 0;
	*is_same_seed_same = memcmp(x[0], x[2], sizeof(float) * COUNT) == 0;
	for (i = 0; i < 3; i++)
		ccfree(x[i]);
	ccv_nnc_stream_context_free(stream_context);
}

TEST_CASE("random normal has the right distribution")
{
	int i, j;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
		for (j = 0; j < 3; j++)
		{
			distribution_t d;
			int status, is_same_seed_same, is_next_same;
			_run(CMD_RANDOM_NORMAL_FORWARD(2, 1), i, datatypes[j], &d, &status, &is_same_seed_same, &is_next_same);
			REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "should run in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ(d.nonfinite, 0, "should be finite in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ_WITH_TOLERANCE(d.mean, 1, 0.02, "mean in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ_WITH_TOLERANCE(d.std, 2, 0.02, "standard deviation in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ_WITH_TOLERANCE(d.correlation, 0, 0.01, "correlation in %s", parity_datatype_name(datatypes[j]));
			REQUIRE(d.max > 1 + 2 * 4 && d.min < 1 - 2 * 4, "should have tails in %s, from %g to %g", parity_datatype_name(datatypes[j]), d.min, d.max);
			REQUIRE(d.same < COUNT / 20, "should not repeat in %s", parity_datatype_name(datatypes[j]));
			REQUIRE(is_same_seed_same, "the same seed should have the same values");
			REQUIRE(!is_next_same, "the next tensor should have other values");
		}
}

TEST_CASE("random uniform has the right distribution")
{
	int i, j;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
		for (j = 0; j < 3; j++)
		{
			distribution_t d;
			int status, is_same_seed_same, is_next_same;
			_run(CMD_RANDOM_UNIFORM_FORWARD(-1, 3), i, datatypes[j], &d, &status, &is_same_seed_same, &is_next_same);
			REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "should run in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ(d.nonfinite, 0, "should be finite in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ_WITH_TOLERANCE(d.mean, 1, 0.02, "mean in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ_WITH_TOLERANCE(d.std, 4 / sqrt(12), 0.02, "standard deviation in %s", parity_datatype_name(datatypes[j]));
			REQUIRE_EQ_WITH_TOLERANCE(d.correlation, 0, 0.01, "correlation in %s", parity_datatype_name(datatypes[j]));
			REQUIRE(d.min >= -1 && d.max <= 3 && d.min < -0.99 && d.max > 2.96, "should fill the range in %s, from %g to %g", parity_datatype_name(datatypes[j]), d.min, d.max);
			REQUIRE(d.same < COUNT / 20, "should not repeat in %s", parity_datatype_name(datatypes[j]));
			REQUIRE(is_same_seed_same, "the same seed should have the same values");
			REQUIRE(!is_next_same, "the next tensor should have other values");
		}
}

// Philox4x32-10, written from the paper.
static void _philox(uint32_t c[4], uint32_t k0, uint32_t k1)
{
	int i;
	for (i = 0; i < 10; i++, k0 += 0x9E3779B9, k1 += 0xBB67AE85)
	{
		const uint64_t p0 = (uint64_t)0xD2511F53 * c[0], p1 = (uint64_t)0xCD9E8D57 * c[2];
		const uint32_t x[4] = { (uint32_t)(p1 >> 32) ^ c[1] ^ k0, (uint32_t)p1, (uint32_t)(p0 >> 32) ^ c[3] ^ k1, (uint32_t)p0 };
		memcpy(c, x, sizeof(x));
	}
}

static uint32_t _philox_at(const uint32_t seed, const int i)
{
	uint32_t c[4] = { i / 4 };
	_philox(c, seed, 0);
	return c[i % 4];
}

// The values of a tensor in the order of its elements. If stream_context is 0, uses the seed of the thread.
static float* _random_tensor(ccv_nnc_cmd_t cmd, ccv_nnc_tensor_param_t params, const int datatype, const int is_view, const int device_id, ccv_nnc_stream_context_t* const stream_context, int* const status)
{
	const size_t count = ccv_nnc_tensor_count(params);
	params.datatype = datatype;
	const parity_tensor_t t = parity_tensor_new(params, is_view, device_id);
	uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * count);
	float* const x = (float*)ccmalloc(sizeof(float) * count);
	parity_tensor_upload(t);
	cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	*status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(t.tensor), stream_context);
	if (stream_context)
		ccv_nnc_stream_context_wait(stream_context);
	parity_tensor_download(t);
	parity_tensor_copy(t, t.host->data.u8, typed, 0);
	if (parity_tensor_damage(t) > 0)
		*status = -100;
	parity_to_float(typed, x, count, datatype);
	parity_tensor_free(t);
	ccfree(typed);
	return x;
}

TEST_CASE("Philox4x32-10 has the values of the reference implementation")
{
	// From kat_vectors of Random123.
	uint32_t x[] = { 0, 0, 0, 0 }, y[] = { 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff }, z[] = { 0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344 };
	const uint32_t xe[] = { 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8 };
	const uint32_t ye[] = { 0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd };
	const uint32_t ze[] = { 0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1 };
	_philox(x, 0, 0);
	_philox(y, 0xffffffff, 0xffffffff);
	_philox(z, 0xa4093822, 0x299f31d0);
	REQUIRE(memcmp(x, xe, sizeof(x)) == 0, "zeros");
	REQUIRE(memcmp(y, ye, sizeof(y)) == 0, "ones");
	REQUIRE(memcmp(z, ze, sizeof(z)) == 0, "pi");
}

TEST_CASE("random values only depend on the seed and the index")
{
	// Below, at and above the blocks of 4 elements and the work-groups of 256 work-items, odd sizes, views.
	const struct {
		ccv_nnc_tensor_param_t params;
		int is_view;
	} tensors[] = {
		{ NHWC(1) }, { NHWC(3) }, { NHWC(4) }, { NHWC(5) }, { NHWC(1023) }, { NHWC(1024) }, { NHWC(1025) }, { NCHW(1, 16, 37, 41) }, { NHWC(1, 128, 128, 16) },
		{ NHWC(7), 1 }, { NHWC(2, 13, 17, 5), 1 }, { NCHW(2, 4, 33, 16), 1 }, { NHWC(2, 3, 4, 5, 7), 1 },
	};
	int i, j, k, l, d;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	for (d = 0; d < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); d++)
	{
		int type = CCV_STREAM_CONTEXT_GPU;
		CCV_STREAM_SET_DEVICE_ID(type, d);
		ccv_nnc_stream_context_t* const streams[] = { ccv_nnc_stream_context_new(type), 0 };
		for (i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
			for (j = 0; j < 3; j++)
				for (l = 0; l < 2; l++)
				{
					const int count = ccv_nnc_tensor_count(tensors[i].params);
					const char* const name = parity_datatype_name(datatypes[j]);
					const double epsilon = parity_epsilon(datatypes[j]);
					int uniform_status, normal_status;
					ccv_nnc_stream_context_set_seed(streams[l], 1234 + i);
					const uint32_t uniform_seed = ccv_nnc_stream_context_genrand_uint32(streams[l]);
					const uint32_t normal_seed = ccv_nnc_stream_context_genrand_uint32(streams[l]);
					ccv_nnc_stream_context_set_seed(streams[l], 1234 + i);
					float* const x = _random_tensor(CMD_RANDOM_UNIFORM_FORWARD(-1, 3), tensors[i].params, datatypes[j], tensors[i].is_view, d, streams[l], &uniform_status);
					float* const y = _random_tensor(CMD_RANDOM_NORMAL_FORWARD(1, 0), tensors[i].params, datatypes[j], tensors[i].is_view, d, streams[l], &normal_status);
					int uniform_differ = 0, normal_differ = 0;
					for (k = 0; k < count; k++)
					{
						// Every step is exact in double, and then rounded once to float.
						const double r = ((_philox_at(uniform_seed, k) >> 8) + 1) * 0x1p-24;
						uint8_t typed[4];
						float uniform = (float)(r * 3 - (1 - r)), rounded;
						parity_from_float(&uniform, typed, 1, datatypes[j]);
						parity_to_float(typed, &rounded, 1, datatypes[j]);
						// The kernel rounds the products too.
						uniform_differ += fabs(x[k] - rounded) > (j == 0 ? 0x1p-22 : 4 * epsilon);
						// This one is a float by definition, close to 1 the logarithm would see the difference.
						const float u = (float)_philox_at(normal_seed, k & ~1) * 0x1p-32f + 0x1p-33f;
						const double angle = M_PI * (_philox_at(normal_seed, k | 1) >> 8) * 0x1p-23;
						const double normal = sqrt(-2 * log(u)) * ((k & 1) ? sin(angle) : cos(angle));
						normal_differ += !(fabs(y[k] - normal) <= 8 * epsilon * (fabs(normal) + 0.1));
					}
					ccfree(x);
					ccfree(y);
					REQUIRE_EQ(uniform_status, CCV_NNC_EXEC_SUCCESS, "uniform should run in %s", name);
					REQUIRE_EQ(normal_status, CCV_NNC_EXEC_SUCCESS, "normal should run in %s", name);
					REQUIRE_EQ(uniform_differ, 0, "uniform should have the values of the definition, tensor %d in %s on GPU %d", i, name, d);
					REQUIRE_EQ(normal_differ, 0, "normal should have the values of the definition, tensor %d in %s on GPU %d", i, name, d);
				}
		ccv_nnc_stream_context_free(streams[0]);
	}
}

TEST_CASE("random values in 16F and 16BF are the rounded ones in 32F, and the same on every GPU")
{
	const ccv_nnc_cmd_t cmds[] = { CMD_RANDOM_NORMAL_FORWARD(1.5, 0.25), CMD_RANDOM_UNIFORM_FORWARD(-1, 3), CMD_RANDOM_UNIFORM_FORWARD(3, -1) };
	const ccv_nnc_tensor_param_t params = NCHW(1, 16, 128, 129);
	const int count = 16 * 128 * 129;
	int i, j, k, d;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	for (i = 0; i < 3; i++)
	{
		float* reference = 0;
		for (d = 0; d < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); d++)
			for (j = 0; j < 3; j++)
			{
				int status, type = CCV_STREAM_CONTEXT_GPU, differ = 0;
				CCV_STREAM_SET_DEVICE_ID(type, d);
				ccv_nnc_stream_context_t* const stream_context = ccv_nnc_stream_context_new(type);
				ccv_nnc_stream_context_set_seed(stream_context, 99);
				float* const x = _random_tensor(cmds[i], params, datatypes[j], 0, d, stream_context, &status);
				ccv_nnc_stream_context_free(stream_context);
				if (!reference)
					reference = x;
				for (k = 0; k < count; k++)
				{
					uint8_t typed[4];
					float rounded;
					parity_from_float(reference + k, typed, 1, datatypes[j]);
					parity_to_float(typed, &rounded, 1, datatypes[j]);
					differ += memcmp(&rounded, x + k, sizeof(float)) != 0;
				}
				if (reference != x)
					ccfree(x);
				REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "should run in %s", parity_datatype_name(datatypes[j]));
				REQUIRE_EQ(differ, 0, "command %d should be the rounded value in %s on GPU %d", i, parity_datatype_name(datatypes[j]), d);
			}
		ccfree(reference);
	}
}

#include "case_main.h"
