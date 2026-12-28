#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// Small UNet, VAE decoder and DiT with random weights, out of the same layers that Draw Things uses, to find what only goes wrong with
// commands that run together. The same model runs on CPU in FP32 with kernels in OHWI, and on GPU with kernels in OIHW. Each block is an
// output, the first one that is off tells where to look.

TEST_SETUP()
{
	ccv_nnc_init();
}

typedef ccv_cnnp_model_io_t io_t;

typedef struct {
	int kernel_format;
	int is_reference;
} build_t;

#define APPLY(model, ...) ccv_cnnp_model_apply(model, MODEL_IO_LIST(__VA_ARGS__))
#define RESHAPE(...) ccv_cnnp_reshape(0, DIM_ALLOC(__VA_ARGS__), DIM_ALLOC(), DIM_ALLOC(), 0)

static ccv_cnnp_model_t* _conv(const build_t build, const int channels, const int size, const int stride)
{
	const int border = stride == size ? 0 : size / 2;
	return ccv_cnnp_convolution(1, channels, DIM_ALLOC(size, size), DIM_ALLOC(), 0, HINT((stride, stride), (border, border)), build.kernel_format, 1, 0);
}

static ccv_cnnp_model_t* _group_norm(void)
{
	return ccv_cnnp_group_norm(3, 16, 1e-5, DIM_ALLOC(1, 2), 2, 1, 1, 0);
}

static ccv_cnnp_model_t* _layer_norm(const int elementwise_affine)
{
	return ccv_cnnp_layer_norm(1e-6, DIM_ALLOC(2), 1, elementwise_affine, 1, 1, 0);
}

static ccv_cnnp_model_t* _dense(const int count, const int no_bias)
{
	return ccv_cnnp_dense(count, no_bias, 0, 1, 0);
}

static ccv_cnnp_model_t* _scaled_dot_product_attention(const int head_dim)
{
	return ccv_cnnp_scaled_dot_product_attention(1 / sqrtf(head_dim), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0);
}

static io_t _add(const io_t a, const io_t b)
{
	return APPLY(ccv_cnnp_add(1, 1, 0), a, b);
}

static io_t _mul(const io_t a, const io_t b)
{
	return APPLY(ccv_cnnp_mul(1, 0), a, b);
}

static io_t _swish(const io_t a)
{
	return APPLY(ccv_cnnp_swish(1, 0), a);
}

static io_t _upsample(const io_t a)
{
	return APPLY(ccv_cnnp_upsample(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0, 0), a);
}

// MARK - UNet

static io_t _resnet(const build_t build, const io_t x, const io_t embedding, const int in_channels, const int out_channels)
{
	io_t h = APPLY(_conv(build, out_channels, 3, 1), _swish(APPLY(_group_norm(), x)));
	if (embedding)
		h = _add(h, APPLY(RESHAPE(1, 1, 1, out_channels), APPLY(_dense(out_channels, 0), _swish(embedding))));
	h = APPLY(_conv(build, out_channels, 3, 1), _swish(APPLY(_group_norm(), h)));
	return _add(in_channels == out_channels ? x : APPLY(_conv(build, out_channels, 1, 1), x), h);
}

static io_t _attention(const io_t x, const io_t context, const int x_length, const int context_length, const int channels, const int heads)
{
	const int head_dim = channels / heads;
	const io_t q = APPLY(RESHAPE(1, x_length, heads, head_dim), APPLY(_dense(channels, 1), x));
	const io_t k = APPLY(RESHAPE(1, context_length, heads, head_dim), APPLY(_dense(channels, 1), context));
	const io_t v = APPLY(RESHAPE(1, context_length, heads, head_dim), APPLY(_dense(channels, 1), context));
	const io_t o = APPLY(_scaled_dot_product_attention(head_dim), q, k, v);
	return APPLY(_dense(channels, 0), APPLY(RESHAPE(1, x_length, channels), o));
}

static io_t _transformer(const build_t build, const io_t x, const io_t context, const int size, const int channels, const int context_length)
{
	const int length = size * size;
	io_t h = APPLY(RESHAPE(1, length, channels), APPLY(_conv(build, channels, 1, 1), APPLY(_group_norm(), x)));
	const io_t self = APPLY(_layer_norm(1), h);
	h = _add(h, _attention(self, self, length, length, channels, 2));
	h = _add(h, _attention(APPLY(_layer_norm(1), h), context, length, context_length, channels, 2));
	const io_t n = APPLY(_layer_norm(1), h);
	const io_t gate = APPLY(ccv_cnnp_gelu(0, 0), APPLY(_dense(channels * 4, 0), n));
	h = _add(h, APPLY(_dense(channels, 0), _mul(APPLY(_dense(channels * 4, 0), n), gate)));
	return _add(x, APPLY(_conv(build, channels, 1, 1), APPLY(RESHAPE(1, size, size, channels), h)));
}

enum { UNET_OUTPUT_SIZE = 5 };

static ccv_cnnp_model_t* _unet(const build_t build)
{
	const io_t x = ccv_cnnp_input();
	const io_t t = ccv_cnnp_input();
	const io_t context = ccv_cnnp_input();
	const io_t embedding = APPLY(_dense(128, 0), _swish(APPLY(_dense(128, 0), t)));
	const io_t down = _resnet(build, APPLY(_conv(build, 32, 3, 1), x), embedding, 32, 32);
	const io_t resnet = _resnet(build, APPLY(_conv(build, 64, 3, 2), down), embedding, 64, 64);
	const io_t middle = _transformer(build, resnet, context, 16, 64, 77);
	const io_t up = APPLY(_conv(build, 32, 3, 1), _upsample(middle));
	const io_t skip = _resnet(build, APPLY(ccv_cnnp_concat(3, 0), up, down), embedding, 64, 32);
	const io_t o = APPLY(_conv(build, 4, 3, 1), _swish(APPLY(_group_norm(), skip)));
	return ccv_cnnp_model_new(MODEL_IO_LIST(x, t, context), MODEL_IO_LIST(down, middle, up, skip, o), 1, "unet");
}

// MARK - VAE

enum { VAE_OUTPUT_SIZE = 4 };

static ccv_cnnp_model_t* _vae(const build_t build)
{
	const io_t z = ccv_cnnp_input();
	const io_t h = _resnet(build, APPLY(_conv(build, 64, 3, 1), z), 0, 64, 64);
	const io_t n = APPLY(RESHAPE(1, 256, 64), APPLY(_group_norm(), h));
	const io_t middle = _add(h, APPLY(RESHAPE(1, 16, 16, 64), _attention(n, n, 256, 256, 64, 1)));
	const io_t up0 = APPLY(_conv(build, 64, 3, 1), _upsample(_resnet(build, middle, 0, 64, 64)));
	const io_t up1 = APPLY(_conv(build, 32, 3, 1), _upsample(_resnet(build, up0, 0, 64, 32)));
	const io_t o = APPLY(_conv(build, 3, 3, 1), _swish(APPLY(_group_norm(), _resnet(build, up1, 0, 32, 32))));
	return ccv_cnnp_model_new(MODEL_IO_LIST(z), MODEL_IO_LIST(middle, up0, up1, o), 1, "vae");
}

// MARK - DiT

enum {
	DIT_OUTPUT_SIZE = 3,
	IMAGE_LENGTH = 256,
	TEXT_LENGTH = 77,
	LENGTH = IMAGE_LENGTH + TEXT_LENGTH,
	CHANNELS = 128,
	HEADS = 4,
	HEAD_DIM = CHANNELS / HEADS
};

static io_t _modulate(const io_t x, const io_t shift, const io_t scale)
{
	return _add(_add(x, _mul(x, scale)), shift);
}

static io_t _heads(const io_t x, const int length, const int is_normalized)
{
	const io_t h = APPLY(RESHAPE(1, length, HEADS, HEAD_DIM), APPLY(_dense(CHANNELS, 0), x));
	return is_normalized ? APPLY(ccv_cnnp_rmsnorm(1e-6, DIM_ALLOC(3), 1, 1, 1, 0, 1, 0), h) : h;
}

// Text and image are separate streams that share the attention, and that split its output with strided views. In the last block, the text only
// goes into the attention (an io that leads to no output is an assertion in ccv_cnnp_model_new).
static void _double_stream_block(io_t* const image, io_t* const text, const io_t vector, const io_t rotary, const int is_last)
{
	const int lengths[] = { TEXT_LENGTH, IMAGE_LENGTH };
	const int offsets[] = { 0, TEXT_LENGTH };
	io_t x[] = { *text, *image };
	io_t modulations[2][6], q[2], k[2], v[2];
	int i, j;
	for (i = 0; i < 2; i++)
	{
		for (j = 0; j < (is_last && i == 0 ? 2 : 6); j++)
			modulations[i][j] = APPLY(RESHAPE(1, 1, CHANNELS), APPLY(_dense(CHANNELS, 0), _swish(vector)));
		const io_t n = _modulate(APPLY(_layer_norm(0), x[i]), modulations[i][0], modulations[i][1]);
		q[i] = _heads(n, lengths[i], 1);
		k[i] = _heads(n, lengths[i], 1);
		v[i] = _heads(n, lengths[i], 0);
	}
	const io_t queries = APPLY(ccv_cnnp_cmul(0, 0), APPLY(ccv_cnnp_concat(1, 0), q[0], q[1]), rotary);
	const io_t keys = APPLY(ccv_cnnp_cmul(0, 0), APPLY(ccv_cnnp_concat(1, 0), k[0], k[1]), rotary);
	const io_t values = APPLY(ccv_cnnp_concat(1, 0), v[0], v[1]);
	const io_t o = APPLY(RESHAPE(1, LENGTH, CHANNELS), APPLY(_scaled_dot_product_attention(HEAD_DIM), queries, keys, values));
	for (i = is_last ? 1 : 0; i < 2; i++)
	{
		const io_t part = APPLY(ccv_cnnp_reshape(0, DIM_ALLOC(1, lengths[i], CHANNELS), DIM_ALLOC(0, offsets[i], 0), DIM_ALLOC(LENGTH * CHANNELS, CHANNELS, 1), 0), o);
		const io_t h = _add(x[i], _mul(APPLY(_dense(CHANNELS, 0), part), modulations[i][2]));
		const io_t n = _modulate(APPLY(_layer_norm(0), h), modulations[i][3], modulations[i][4]);
		const io_t mlp = APPLY(_dense(CHANNELS, 0), APPLY(ccv_cnnp_gelu(1, 0), APPLY(_dense(CHANNELS * 4, 0), n)));
		x[i] = _add(h, _mul(mlp, modulations[i][5]));
	}
	*text = x[0];
	*image = x[1];
}

static ccv_cnnp_model_t* _dit(const build_t build)
{
	const io_t x = ccv_cnnp_input();
	const io_t context = ccv_cnnp_input();
	const io_t pooled = ccv_cnnp_input();
	const io_t rotary = ccv_cnnp_input();
	io_t image = APPLY(RESHAPE(1, IMAGE_LENGTH, CHANNELS), APPLY(_conv(build, CHANNELS, 2, 2), x));
	io_t text = APPLY(_dense(CHANNELS, 0), context);
	const io_t vector = APPLY(_dense(CHANNELS, 0), _swish(APPLY(_dense(CHANNELS, 0), pooled)));
	_double_stream_block(&image, &text, vector, rotary, 0);
	const io_t block0 = image;
	_double_stream_block(&image, &text, vector, rotary, 1);
	io_t o = APPLY(_dense(16, 0), APPLY(_layer_norm(0), image));
	// Unpatchify with 6 dimensions, as the application does. On CPU, FORMAT_TRANSFORM asserts beyond 4, hence, the same thing in 4.
	if (build.is_reference)
		o = APPLY(ccv_cnnp_permute(DIM_ALLOC(0, 2, 1, 3), 0), APPLY(RESHAPE(16, 16, 2, 8), o));
	else
		o = APPLY(ccv_cnnp_permute(DIM_ALLOC(0, 1, 3, 2, 4, 5), 0), APPLY(RESHAPE(1, 16, 16, 2, 2, 4), o));
	o = APPLY(RESHAPE(1, 32, 32, 4), APPLY(ccv_cnnp_contiguous(0), o));
	return ccv_cnnp_model_new(MODEL_IO_LIST(x, context, pooled, rotary), MODEL_IO_LIST(block0, image, o), 1, "dit");
}

// MARK - Compare

// A CPU tensor in FP32 to a tensor in another data type on CPU.
static ccv_nnc_tensor_t* _tensor_from_float(const float* const values, ccv_nnc_tensor_param_t params, const int datatype)
{
	params.type = CCV_TENSOR_CPU_MEMORY;
	params.datatype = datatype;
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, params, 0);
	parity_from_float(values, tensor->data.u8, ccv_nnc_tensor_count(params), datatype);
	return tensor;
}

static void _evaluate(ccv_cnnp_model_t* const model, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	ccv_cnnp_model_evaluate(model, (ccv_cnnp_evaluate_param_t){
		.is_test = 1,
	}, inputs, input_size, outputs, output_size, 0, stream_context);
	if (stream_context)
		ccv_nnc_stream_context_wait(stream_context);
}

// Give both models the same random weights.
static void _set_parameters(ccv_cnnp_model_t* const reference, ccv_cnnp_model_t* const model, const int datatype, dsfmt_t* const dsfmt)
{
	const int count = ccv_cnnp_model_parameter_count(reference);
	int i, j;
	for (i = 0; i < count; i++)
	{
		const io_t reference_parameter = ccv_cnnp_model_parameters(reference, ALL_PARAMETERS, i);
		const io_t parameter = ccv_cnnp_model_parameters(model, ALL_PARAMETERS, i);
		const ccv_nnc_tensor_param_t params = ccv_cnnp_model_parameter_tensor_params(model, parameter);
		const size_t size = ccv_nnc_tensor_count(params);
		const int nd = ccv_nnc_tensor_nd(params.dim);
		const double fan_in = (double)size / params.dim[0];
		// The scale and the bias of a normalization are 1x1xC.
		const int is_norm = nd > 1 && params.dim[0] == 1 && fan_in == params.dim[nd - 1];
		float* const values = (float*)ccmalloc(sizeof(float) * size);
		for (j = 0; j < size; j++)
			values[j] = is_norm ? 1 + parity_random(dsfmt, 0, 0, 0.2) : (nd > 1 ? parity_random(dsfmt, 0, 0, 1 / sqrt(fan_in)) : parity_random(dsfmt, 0, 0, 0.1));
		ccv_nnc_tensor_t* const tensor = _tensor_from_float(values, params, datatype);
		parity_to_float(tensor->data.u8, values, size, datatype);
		ccv_cnnp_model_set_parameter(model, parameter, tensor);
		ccv_nnc_tensor_t* const reference_tensor = ccv_nnc_tensor_new(0, ccv_cnnp_model_parameter_tensor_params(reference, reference_parameter), 0);
		if (nd == 4 && params.format == CCV_TENSOR_FORMAT_NCHW)
			parity_oihw_to_ohwi(params.dim, values, reference_tensor->data.f32);
		else
			memcpy(reference_tensor->data.f32, values, sizeof(float) * size);
		ccv_cnnp_model_set_parameter(reference, reference_parameter, reference_tensor);
		ccv_nnc_tensor_free(tensor);
		ccv_nnc_tensor_free(reference_tensor);
		ccfree(values);
	}
}

enum { MAX_IO = 8 };

// Returns how many outputs have a relative L2 error over the tolerance.
static int _compare(const char* const name, ccv_cnnp_model_t* (*const build)(const build_t), const ccv_nnc_tensor_param_t* const input_params, const int input_size, const int output_size, const int datatype, const int device_id, const double tolerance)
{
	ccv_nnc_tensor_param_t device_params[MAX_IO];
	ccv_nnc_tensor_param_t output_params[MAX_IO] = {};
	ccv_nnc_tensor_t* reference_inputs[MAX_IO];
	ccv_nnc_tensor_t* reference_outputs[MAX_IO];
	parity_tensor_t inputs[MAX_IO];
	parity_tensor_t outputs[MAX_IO];
	ccv_nnc_tensor_t* input_tensors[MAX_IO];
	ccv_nnc_tensor_t* output_tensors[MAX_IO];
	dsfmt_t dsfmt;
	int i, j, failures = 0;
	dsfmt_init_gen_rand(&dsfmt, 11);
	for (i = 0; i < input_size; i++)
	{
		const parity_in_t in = {
			.info = input_params[i],
		};
		const ccv_nnc_tensor_param_t params = parity_input_params(&in, datatype);
		reference_inputs[i] = ccv_nnc_tensor_new(0, input_params[i], 0);
		inputs[i] = parity_tensor_new(params, 0, device_id);
		parity_input(&in, datatype, reference_inputs[i], inputs[i], &dsfmt);
		input_tensors[i] = inputs[i].tensor;
		device_params[i] = parity_device_params(params, device_id);
	}
	ccv_cnnp_model_t* const reference = build((build_t){
		.is_reference = 1,
	});
	ccv_cnnp_model_compile(reference, input_params, input_size, CMD_NOOP(), CMD_NOOP());
	ccv_cnnp_model_tensor_auto(reference, output_params, output_size);
	ccv_cnnp_model_t* const model = build((build_t){
		.kernel_format = CCV_TENSOR_FORMAT_NCHW,
	});
	ccv_cnnp_model_compile(model, device_params, input_size, CMD_NOOP(), CMD_NOOP());
	for (i = 0; i < output_size; i++)
	{
		reference_outputs[i] = ccv_nnc_tensor_new(0, output_params[i], 0);
		ccv_nnc_tensor_param_t params = output_params[i];
		params.datatype = datatype;
		outputs[i] = parity_tensor_new(params, 0, device_id);
		output_tensors[i] = outputs[i].tensor;
	}
	int stream_type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(stream_type, device_id);
	ccv_nnc_stream_context_t* const stream_context = ccv_nnc_stream_context_new(stream_type);
	// The parameters only exist after the first time.
	_evaluate(reference, reference_inputs, input_size, reference_outputs, output_size, 0);
	_evaluate(model, input_tensors, input_size, output_tensors, output_size, stream_context);
	_set_parameters(reference, model, datatype, &dsfmt);
	for (i = 0; i < output_size; i++)
		parity_tensor_upload(outputs[i]);
	_evaluate(reference, reference_inputs, input_size, reference_outputs, output_size, 0);
	_evaluate(model, input_tensors, input_size, output_tensors, output_size, stream_context);
	for (i = 0; i < output_size; i++)
	{
		const size_t count = ccv_nnc_tensor_count(output_params[i]);
		float* const values = (float*)ccmalloc(sizeof(float) * count);
		parity_tensor_download(outputs[i]);
		parity_to_float(outputs[i].host->data.u8, values, count, datatype);
		const parity_stat_t stat = parity_compare(values, reference_outputs[i]->data.f32, count, PARITY_ACCUM, 1);
		double norm = 0;
		for (j = 0; j < count; j++)
			norm += (double)reference_outputs[i]->data.f32[j] * reference_outputs[i]->data.f32[j];
		// Nothing can be wrong with an output that is 0.
		const int is_bad = stat.nonfinite > 0 || !(stat.rel_l2 <= tolerance) || !(sqrt(norm / count) > 1e-3);
		if (is_bad || getenv("PARITY_VERBOSE"))
			printf("\n\t%s: %s in %s on GPU %d, output %d: L2 %.3g, max error %.3g, %ld of %ld elements not finite", is_bad ? "failed" : "ok", name, parity_datatype_name(datatype), device_id, i, stat.rel_l2, stat.max_abs, stat.nonfinite, (long)count);
		failures += is_bad;
		ccfree(values);
	}
	ccv_nnc_stream_context_free(stream_context);
	ccv_cnnp_model_free(reference);
	ccv_cnnp_model_free(model);
	for (i = 0; i < input_size; i++)
	{
		ccv_nnc_tensor_free(reference_inputs[i]);
		parity_tensor_free(inputs[i]);
	}
	for (i = 0; i < output_size; i++)
	{
		ccv_nnc_tensor_free(reference_outputs[i]);
		parity_tensor_free(outputs[i]);
	}
	return failures;
}

static int _compare_on_all(const char* const name, ccv_cnnp_model_t* (*const build)(const build_t), const ccv_nnc_tensor_param_t* const input_params, const int input_size, const int output_size)
{
	const char* const device = getenv("PARITY_DEVICE");
	int i, failures = 0;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
	{
		if (device && atoi(device) != i)
			continue;
		failures += _compare(name, build, input_params, input_size, output_size, CCV_32F, i, 2e-5);
		failures += _compare(name, build, input_params, input_size, output_size, CCV_16F, i, 1e-2);
	}
	return failures;
}

TEST_CASE("a small unet matches the CPU reference")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	const ccv_nnc_tensor_param_t params[] = { NHWC(1, 32, 32, 4), NHWC(1, 64), NHWC(1, 77, 64) };
	const int failures = _compare_on_all("unet", _unet, params, 3, UNET_OUTPUT_SIZE);
	REQUIRE_EQ(failures, 0, "%d outputs are off", failures);
}

TEST_CASE("a small vae decoder matches the CPU reference")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	const ccv_nnc_tensor_param_t params[] = { NHWC(1, 16, 16, 4) };
	const int failures = _compare_on_all("vae", _vae, params, 1, VAE_OUTPUT_SIZE);
	REQUIRE_EQ(failures, 0, "%d outputs are off", failures);
}

TEST_CASE("a small dit matches the CPU reference")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	const ccv_nnc_tensor_param_t params[] = { NHWC(1, 32, 32, 4), NHWC(1, TEXT_LENGTH, 64), NHWC(1, 64), NHWC(1, LENGTH, 1, HEAD_DIM) };
	const int failures = _compare_on_all("dit", _dit, params, 4, DIT_OUTPUT_SIZE);
	REQUIRE_EQ(failures, 0, "%d outputs are off", failures);
}

#include "case_main.h"
