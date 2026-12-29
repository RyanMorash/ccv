#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/_ccv_nnc_stream.h>
#include <nnc/gpu/ccv_nnc_compat.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <3rdparty/sqlite3/sqlite3.h>
#include <dirent.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

// Weights in managed memory: they are in system memory, and commands read them from a copy on the GPU. There is only space for a few
// of these copies here, that is what most cases are about.
#define OFFLOAD_MB (64)

// This is read once, when there is the first managed memory.
__attribute__((constructor)) static void _offload_memory(void)
{
	setenv("CCV_SYCL_OFFLOAD_MEMORY_MB", "64", 1);
	setenv("CCV_SYCL_ACTIVATION_MEMORY_MB", "1000000", 1); // No weights fit, unless they are small.
	setenv("CCV_SYCL_OFFLOAD_POOL_SECONDS", "3", 1);
}

TEST_SETUP()
{
	ccv_nnc_init();
}

static ccv_nnc_stream_context_t* _stream_new(const int device)
{
	int type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(type, device);
	return ccv_nnc_stream_context_new(type);
}

static ccv_nnc_tensor_param_t _gpu(const int device, ccv_nnc_tensor_param_t params)
{
	params.type = CCV_TENSOR_GPU_MEMORY;
	CCV_TENSOR_SET_DEVICE_ID(params.type, device);
	return params;
}

static ccv_nnc_tensor_t* _random(const ccv_nnc_tensor_param_t params, const int seed)
{
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, params, 0);
	const size_t count = ccv_nnc_tensor_count(params);
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	size_t i;
	for (i = 0; i < count; i++)
		values[i] = dsfmt_genrand_open_close(&dsfmt) * 0.125 - 0.0625;
	if (params.datatype == CCV_16F)
		ccv_float_to_half_precision(values, (uint16_t*)tensor->data.f16, count);
	else
		memcpy(tensor->data.f32, values, sizeof(float) * count);
	ccfree(values);
	return tensor;
}

static ccv_nnc_tensor_t* _copy_to(const int device, const ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_tensor_t* const copy = ccv_nnc_tensor_new(0, _gpu(device, tensor->info), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)tensor), TENSOR_LIST(copy), 0);
	return copy;
}

static ccv_nnc_tensor_t* _copy_back(const ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_tensor_param_t params = tensor->info;
	params.type = CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* const copy = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)tensor), TENSOR_LIST(copy), 0);
	return copy;
}

// Write it to a file, and map that on demand as a model with offload does.
static ccv_nnc_tensor_t* _offload_to(const int device, const ccv_nnc_tensor_t* const tensor)
{
	char path[] = "/tmp/ccv-sycl-offload-XXXXXX";
	const int fd = mkstemp(path);
	if (fd < 0)
		return 0;
	const size_t size = ccv_nnc_tensor_data_size_without_padding(tensor->info);
	size_t offset = 0;
	while (offset < size)
	{
		const ssize_t written = write(fd, tensor->data.u8 + offset, size - offset);
		if (written <= 0)
			break;
		offset += written;
	}
	close(fd);
	ccv_nnc_tensor_t* const offloaded = offset == size ? ccv_nnc_tensor_new_from_file(_gpu(device, tensor->info), path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND) : 0;
	unlink(path);
	return offloaded;
}

static int _is_same(const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const b)
{
	ccv_nnc_tensor_t* const ha = _copy_back(a);
	ccv_nnc_tensor_t* const hb = _copy_back(b);
	const int is_same = memcmp(ha->data.u8, hb->data.u8, ccv_nnc_tensor_data_size_without_padding(ha->info)) == 0;
	ccv_nnc_tensor_free(ha);
	ccv_nnc_tensor_free(hb);
	return is_same;
}

TEST_CASE("weights that are mapped on demand give the same result as these on the GPU")
{
	int i;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
	{
		ccv_nnc_tensor_t* const ha = _random(CPU_TENSOR_NHWC(16F, 77, 1024), 1);
		ccv_nnc_tensor_t* const hw = _random(CPU_TENSOR_NHWC(16F, 2048, 1024), 2);
		ccv_nnc_tensor_t* const a = _copy_to(i, ha);
		ccv_nnc_tensor_t* const w = _copy_to(i, hw);
		ccv_nnc_tensor_t* const mapped = _offload_to(i, hw);
		REQUIRE(mapped && mapped->data.u8, "there should be system memory for this");
		REQUIRE(mapped->type & CCV_MAPPED_MEM, "it should be mapped");
		REQUIRE(_is_same(w, mapped), "it should have what is in the file");
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(16F, 77, 2048)), 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(16F, 77, 2048)), 0);
		REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), 0), "GEMM should run");
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, mapped), TENSOR_LIST(c), stream), "GEMM with mapped weights should run");
		ccv_nnc_stream_context_wait(stream);
		REQUIRE(_is_same(b, c), "the results on GPU %d should be the same", i);
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(c), 0);
		REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, mapped), TENSOR_LIST(c), 0), "GEMM with mapped weights should run without a stream");
		REQUIRE(_is_same(b, c), "the results on GPU %d without a stream should be the same", i);
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_tensor_free(ha);
		ccv_nnc_tensor_free(hw);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(mapped);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
	}
}

enum {
	LAYER_COUNT = 14,
	LAYER_WIDTH = 1024
};

// Between 2 and 28 MiB each, 210 MiB in total. The one at LAYER_COUNT is larger than all the space for copies.
static int _layer_rows(const int i)
{
	return i == LAYER_COUNT ? 80 * 512 : 1024 * (1 + (i * 5) % LAYER_COUNT);
}

typedef struct {
	int device;
	int seed;
	int layer_count;
	int is_failed;
	ccv_nnc_tensor_t* const* weights;
	ccv_nnc_tensor_t* const* mapped;
} layers_t;

// Every layer is x = tanh(y w), where y is x repeated in all the rows that w needs. So each layer depends on the one before.
static ccv_nnc_tensor_t* _layers_run(const layers_t* const layers, ccv_nnc_tensor_t* const* const weights, const int rounds)
{
	ccv_nnc_tensor_t* const hx = _random(CPU_TENSOR_NHWC(16F, 1, LAYER_WIDTH), layers->seed);
	ccv_nnc_tensor_t* const x = _copy_to(layers->device, hx);
	ccv_nnc_tensor_t* const y = ccv_nnc_tensor_new(0, _gpu(layers->device, CPU_TENSOR_NHWC(16F, 1, 80 * 512)), 0);
	ccv_nnc_stream_context_t* const stream = _stream_new(layers->device);
	int i, j;
	int status = CCV_NNC_EXEC_SUCCESS;
	for (i = 0; i < rounds && status == CCV_NNC_EXEC_SUCCESS; i++)
		for (j = 0; j < layers->layer_count && status == CCV_NNC_EXEC_SUCCESS; j++)
		{
			ccv_nnc_tensor_t output = ccv_nnc_tensor(y->data.u8, _gpu(layers->device, CPU_TENSOR_NHWC(16F, 1, _layer_rows(j))), 0);
			ccv_nnc_tensor_t head = ccv_nnc_tensor(y->data.u8, _gpu(layers->device, CPU_TENSOR_NHWC(16F, 1, LAYER_WIDTH)), 0);
			status = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(x, weights[j]), TENSOR_LIST(&output), stream);
			if (status == CCV_NNC_EXEC_SUCCESS)
				status = ccv_nnc_cmd_exec(CMD_ADD_FORWARD(2, 0.5), ccv_nnc_no_hint, 0, TENSOR_LIST(&head, x), TENSOR_LIST(x), stream);
			if (status == CCV_NNC_EXEC_SUCCESS)
				status = ccv_nnc_cmd_exec(CMD_TANH_FORWARD(0), ccv_nnc_no_hint, 0, TENSOR_LIST(x), TENSOR_LIST(x), stream);
		}
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_t* const result = status == CCV_NNC_EXEC_SUCCESS ? _copy_back(x) : 0;
	ccv_nnc_tensor_free(hx);
	ccv_nnc_tensor_free(x);
	ccv_nnc_tensor_free(y);
	return result;
}

static void* _layers_compare(void* const context)
{
	layers_t* const layers = (layers_t*)context;
	ccv_nnc_tensor_t* const reference = _layers_run(layers, layers->weights, 3);
	ccv_nnc_tensor_t* const result = _layers_run(layers, layers->mapped, 3);
	layers->is_failed = !reference || !result || memcmp(reference->data.u8, result->data.u8, sizeof(uint16_t) * LAYER_WIDTH) != 0;
	if (reference)
		ccv_nnc_tensor_free(reference);
	if (result)
		ccv_nnc_tensor_free(result);
	return 0;
}

TEST_CASE("a model with more weights than there is space for their copies")
{
	ccv_nnc_tensor_t* weights[LAYER_COUNT + 1];
	ccv_nnc_tensor_t* mapped[LAYER_COUNT + 1];
	int i, j;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
	{
		for (j = 0; j <= LAYER_COUNT; j++)
		{
			ccv_nnc_tensor_t* const hw = _random(CPU_TENSOR_NHWC(16F, _layer_rows(j), LAYER_WIDTH), 10 + j);
			weights[j] = _copy_to(i, hw);
			mapped[j] = _offload_to(i, hw);
			REQUIRE(mapped[j] && mapped[j]->data.u8 && (mapped[j]->type & CCV_MAPPED_MEM), "layer %d should be mapped", j);
			ccv_nnc_tensor_free(hw);
		}
		// The last layer doesn't fit, then the kernels read it from system memory.
		for (j = LAYER_COUNT; j <= LAYER_COUNT + 1; j++)
		{
			layers_t layers = { .device = i, .seed = 1, .layer_count = j, .weights = weights, .mapped = mapped };
			_layers_compare(&layers);
			REQUIRE(!layers.is_failed, "%d layers on GPU %d should give the same result", j, i);
		}
		// Every thread evicts the copies that the others need next.
		pthread_t threads[4];
		layers_t layers[4];
		for (j = 0; j < 4; j++)
		{
			layers[j] = (layers_t){ .device = i, .seed = 2 + j, .layer_count = LAYER_COUNT, .weights = weights, .mapped = mapped };
			pthread_create(threads + j, 0, _layers_compare, layers + j);
		}
		for (j = 0; j < 4; j++)
			pthread_join(threads[j], 0);
		for (j = 0; j < 4; j++)
			{ REQUIRE(!layers[j].is_failed, "thread %d on GPU %d should give the same result", j, i); }
		for (j = 0; j <= LAYER_COUNT; j++)
		{
			ccv_nnc_tensor_free(weights[j]);
			ccv_nnc_tensor_free(mapped[j]);
		}
	}
}

TEST_CASE("freed weights and their copies are not used for the next ones")
{
	ccv_nnc_tensor_t* const ha = _random(CPU_TENSOR_NHWC(16F, 4, 1024), 1);
	ccv_nnc_tensor_t* const a = _copy_to(0, ha);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, _gpu(0, CPU_TENSOR_NHWC(16F, 4, 4096)), 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, _gpu(0, CPU_TENSOR_NHWC(16F, 4, 4096)), 0);
	ccv_nnc_tensor_t* const hkeep = _random(CPU_TENSOR_NHWC(16F, 1024, 1024), 2);
	ccv_nnc_tensor_t* const keep = _offload_to(0, hkeep); // So the ring stays.
	ccv_nnc_stream_context_t* const stream = _stream_new(0);
	int i;
	for (i = 0; i < 24; i++)
	{
		ccv_nnc_tensor_t* const hw = _random(CPU_TENSOR_NHWC(16F, 4096, 1024), 3 + i);
		ccv_nnc_tensor_t* const w = _copy_to(0, hw);
		ccv_nnc_tensor_t* const mapped = _offload_to(0, hw);
		REQUIRE(mapped && mapped->data.u8, "there should be system memory for this");
		if (i % 3 == 0)
			ccv_nnc_tensor_prefetch_async(mapped, stream);
		if (i % 3 != 1) // Or this frees it before anything used it.
		{
			REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), stream), "GEMM should run");
			REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, mapped), TENSOR_LIST(c), stream), "GEMM with mapped weights should run");
		}
		ccv_nnc_tensor_free(mapped); // While the stream may still use it.
		ccv_nnc_stream_context_wait(stream);
		REQUIRE(i % 3 == 1 || _is_same(b, c), "the results of round %d should be the same", i);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(hw);
	}
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_free(keep);
	ccv_nnc_tensor_free(hkeep);
	ccv_nnc_tensor_free(ha);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
}

// How much system memory this process has for the GPUs, -1 if the kernel doesn't tell.
static int64_t _system_memory(void)
{
	DIR* const dir = opendir("/proc/self/fdinfo");
	if (!dir)
		return -1;
	int64_t total = -1;
	const struct dirent* entry;
	while ((entry = readdir(dir)))
	{
		char path[300];
		snprintf(path, sizeof(path), "/proc/self/fdinfo/%s", entry->d_name);
		FILE* const file = fopen(path, "r");
		if (!file)
			continue;
		char line[256];
		unsigned long long value;
		char unit[8];
		while (fgets(line, sizeof(line), file))
		{
			unit[0] = 0;
			if (sscanf(line, "drm-total-gtt: %llu %7s", &value, unit) >= 1)
				total = ccv_max(total, 0) + ((int64_t)value << (strcmp(unit, "MiB") == 0 ? 20 : strcmp(unit, "KiB") == 0 ? 10 : 0));
		}
		fclose(file);
	}
	closedir(dir);
	return total;
}

TEST_CASE("freed system memory is used again, and an idle process keeps nothing")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t mb = 1024 * 1024;
	int i;
	for (i = 0; i < device_count; i++)
	{
		void* const a = cumallocmanaged(i, 200 * mb);
		REQUIRE(a, "there should be system memory for this");
		cufree(i, a);
		void* const b = cumallocmanaged(i, 200 * mb - 12345);
		REQUIRE(b == a, "should be the same block");
		void* const c = cumallocmanaged(i, 200 * mb);
		REQUIRE(c && c != b, "the block is in use");
		cufree(i, b);
		void* const d = cumallocmanaged(i, 100 * mb);
		REQUIRE(d && d != b, "should not waste a large block");
		cufree(i, c);
		cufree(i, d);
	}
	int64_t size = _system_memory();
	if (size < 0)
		return;
	REQUIRE(size >= device_count * 500 * (int64_t)mb, "should keep the blocks for a while, has %d MiB", (int)(size >> 20));
	// The staging buffers stay, and a little that the driver needs.
	for (i = 0; i < 150 && size >= device_count * 100 * (int64_t)mb; i++)
	{
		const struct timespec duration = { .tv_nsec = 100000000 };
		nanosleep(&duration, 0);
		size = _system_memory();
	}
	REQUIRE(size < device_count * 100 * (int64_t)mb, "should give everything back in the end, still has %d MiB", (int)(size >> 20));
}

TEST_CASE("freed system memory only gets new values after the GPU has read the old ones")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	enum { COUNT = 10 * 1024 * 1024, BUSY_COUNT = 32 * 1024 * 1024 };
	const size_t size = sizeof(float) * COUNT;
	int i, j, k;
	for (i = 0; i < device_count; i++)
	{
		const ccv_nnc_tensor_param_t params = _gpu(i, CPU_TENSOR_NHWC(32F, COUNT));
		ccv_nnc_tensor_t* const busy = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(32F, BUSY_COUNT)), 0);
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(busy), 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		// There is no space for copies of both: the second one is only copied when the GPU doesn't need the first one any more.
		float* const first = (float*)cumallocmanaged(i, size);
		float* w = (float*)cumallocmanaged(i, size);
		REQUIRE(first && w, "there should be system memory for this");
		for (k = 0; k < COUNT; k++)
			first[k] = -1, w[k] = k % 1000;
		for (j = 0; j < 4; j++)
		{
			int failed = 0;
			for (k = 0; k < 60; k++)
				failed += ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(busy), TENSOR_LIST(busy), stream) != CCV_NNC_EXEC_SUCCESS;
			ccv_nnc_tensor_t first_tensor = ccv_nnc_tensor(first, params, 0);
			ccv_nnc_tensor_t w_tensor = ccv_nnc_tensor(w, params, 0);
			failed += ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(2), ccv_nnc_no_hint, 0, TENSOR_LIST(&first_tensor), TENSOR_LIST(b), stream) != CCV_NNC_EXEC_SUCCESS;
			failed += ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(2), ccv_nnc_no_hint, 0, TENSOR_LIST(&w_tensor), TENSOR_LIST(b), stream) != CCV_NNC_EXEC_SUCCESS;
			cufree(i, w);
			float* const next = (float*)cumallocmanaged(i, size);
			REQUIRE(next == w, "should be the same block");
			for (k = 0; k < COUNT; k++) // This is host memory, thus, nothing else makes this wait for the GPU.
				next[k] = k % 1000 + (j + 1) * 1000;
			ccv_nnc_stream_context_wait(stream);
			REQUIRE_EQ(failed, 0, "all commands should run on GPU %d", i);
			ccv_nnc_tensor_t* const hb = _copy_back(b);
			int wrong = 0;
			for (k = 0; k < COUNT; k++)
				wrong += hb->data.f32[k] != 2 * (k % 1000 + j * 1000);
			ccv_nnc_tensor_free(hb);
			REQUIRE_EQ(wrong, 0, "the command on GPU %d should read what was there before it was freed", i);
		}
		cufree(i, w);
		cufree(i, first);
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(busy);
	}
}

TEST_CASE("views of the same offloaded tensor, and rows out of a large one")
{
	ccv_nnc_tensor_t* const hw = _random(CPU_TENSOR_NHWC(32F, 1024, 512), 1);
	ccv_nnc_tensor_t* const w = _copy_to(0, hw);
	ccv_nnc_tensor_t* const mapped = _offload_to(0, hw);
	REQUIRE(mapped && mapped->data.u8, "there should be system memory for this");
	const ccv_nnc_tensor_param_t params = _gpu(0, CPU_TENSOR_NHWC(32F, 512, 256));
	ccv_nnc_tensor_view_t w0 = ccv_nnc_tensor_view(w, params, DIM_ALLOC(3, 0), DIM_ALLOC(512, 1));
	ccv_nnc_tensor_view_t w1 = ccv_nnc_tensor_view(w, params, DIM_ALLOC(512, 256), DIM_ALLOC(512, 1));
	ccv_nnc_tensor_view_t mapped0 = ccv_nnc_tensor_view(mapped, params, DIM_ALLOC(3, 0), DIM_ALLOC(512, 1));
	ccv_nnc_tensor_view_t mapped1 = ccv_nnc_tensor_view(mapped, params, DIM_ALLOC(512, 256), DIM_ALLOC(512, 1));
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, params, 0);
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 2), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)&w0, (ccv_nnc_tensor_t*)&w1), TENSOR_LIST(b), 0), "ADD should run");
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 2), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)&mapped0, (ccv_nnc_tensor_t*)&mapped1), TENSOR_LIST(c), 0), "ADD of offloaded views should run");
	REQUIRE(_is_same(b, c), "ADD should give the same result");
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)&w1), TENSOR_LIST(b), 0), "DATA_TRANSFER should run");
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)&mapped1), TENSOR_LIST(c), 0), "DATA_TRANSFER of an offloaded view should run");
	REQUIRE(_is_same(b, c), "DATA_TRANSFER should give the same result");
	ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 77), 0);
	int i;
	for (i = 0; i < 77; i++)
		hindices->data.i32[i] = (i * 389) % 1024;
	ccv_nnc_tensor_t* const indices = _copy_to(0, hindices);
	ccv_nnc_tensor_t* const rows0 = ccv_nnc_tensor_new(0, _gpu(0, CPU_TENSOR_NHWC(32F, 77, 512)), 0);
	ccv_nnc_tensor_t* const rows1 = ccv_nnc_tensor_new(0, _gpu(0, CPU_TENSOR_NHWC(32F, 77, 512)), 0);
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(w, indices), TENSOR_LIST(rows0), 0), "INDEX_SELECT should run");
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(mapped, indices), TENSOR_LIST(rows1), 0), "INDEX_SELECT from an offloaded table should run");
	REQUIRE(_is_same(rows0, rows1), "INDEX_SELECT should give the same result");
	ccv_nnc_tensor_free(hw);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(mapped);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(hindices);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(rows0);
	ccv_nnc_tensor_free(rows1);
}

TEST_CASE("commands read what was written to offloaded weights last")
{
	ccv_nnc_tensor_t* const h0 = _random(CPU_TENSOR_NHWC(32F, 1024, 1024), 1);
	ccv_nnc_tensor_t* const h1 = _random(CPU_TENSOR_NHWC(32F, 1024, 1024), 2);
	ccv_nnc_tensor_t* const mapped = _offload_to(0, h0);
	REQUIRE(mapped && mapped->data.u8, "there should be system memory for this");
	ccv_nnc_tensor_t* const x1 = _copy_to(0, h1);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, x1->info, 0);
	ccv_nnc_stream_context_t* const stream = _stream_new(0);
	size_t i;
	int wrong[6] = {};
	const size_t count = 1024 * 1024;
#define CHECK(k, expected) do { \
	ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(2), ccv_nnc_no_hint, 0, TENSOR_LIST(mapped), TENSOR_LIST(b), stream); \
	ccv_nnc_stream_context_wait(stream); \
	ccv_nnc_tensor_t* const hb = _copy_back(b); \
	for (i = 0; i < count; i++) \
		wrong[k] += hb->data.f32[i] != 2 * (expected); \
	ccv_nnc_tensor_free(hb); \
} while (0)
	CHECK(0, h0->data.f32[i]);
	// From the CPU, from the GPU on a stream, in place, and by a kernel.
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(h1), TENSOR_LIST(mapped), 0);
	CHECK(1, h1->data.f32[i]);
	ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(0.5), ccv_nnc_no_hint, 0, TENSOR_LIST(mapped), TENSOR_LIST(mapped), stream);
	CHECK(2, h1->data.f32[i] * 0.5f);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(x1), TENSOR_LIST(mapped), stream);
	CHECK(3, h1->data.f32[i]);
	ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(x1, x1), TENSOR_LIST(mapped), stream);
	CHECK(4, h1->data.f32[i] * 2);
	// And from a file.
	char path[] = "/tmp/sycl.offload.tests.XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0, "should be able to create a file");
	unlink(path);
	REQUIRE_EQ(write(fd, h0->data.u8, sizeof(float) * count), sizeof(float) * count, "should be able to write the file");
	cufileread(fd, 0, mapped->data.u8, sizeof(float) * count);
	close(fd);
	CHECK(5, h0->data.f32[i]);
	int k;
	for (k = 0; k < 6; k++)
		{ REQUIRE_EQ(0, wrong[k], "all values should be right after write %d", k); }
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_free(h0);
	ccv_nnc_tensor_free(h1);
	ccv_nnc_tensor_free(mapped);
	ccv_nnc_tensor_free(x1);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("commands read what was decoded to offloaded weights last")
{
	enum {
		ROWS = 1024,
		COLS = 1280,
		COUNT = ROWS * COLS,
		DECODERS = 5
	};
	const size_t capacity = sizeof(float) * COUNT;
	uint8_t* const code = (uint8_t*)ccmalloc(capacity);
	int i, j, k, l;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
	{
		ccv_nnc_tensor_t* const h = _random(CPU_TENSOR_NHWC(16F, ROWS, COLS), 1);
		ccv_nnc_tensor_t* const mapped = _offload_to(i, h);
		REQUIRE(mapped && mapped->data.u8, "there should be system memory for this");
		ccv_nnc_tensor_t* const x = _copy_to(i, h);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, x->info, 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, x->info, 0);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		for (j = 0; j < 2; j++)
			for (k = 0; k < DECODERS; k++)
			{
				ccv_nnc_stream_context_t* const s = j ? 0 : stream;
				// This makes the copy that is out of date afterwards.
				REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(2), ccv_nnc_no_hint, 0, TENSOR_LIST(mapped), TENSOR_LIST(b), s), "SCALAR_MUL should run");
				ccv_nnc_tensor_t* const values = _random(h->info, 2 + j * DECODERS + k);
				size_t length;
				if (k < 3)
					length = ccv_nnc_palettize(values->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, COUNT, 8, 1280, code, capacity);
				else if (k == 3)
					length = ccv_nnc_quantize_8i_rowwise(values->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, COUNT, COLS, 0, 0, code, capacity);
				else
					length = ccv_nnc_quantize_8i_rowwise_x(values->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, COUNT, COLS, CCV_NNC_QX_8I_ROWWISE_Q6_K, 0, 0, 0, 0, code, capacity);
				void* const a = cumalloc(i, length);
				cumemcpy(a, x->info.type, code, CCV_TENSOR_CPU_MEMORY, length);
				ccv_nnc_tensor_t* const before = _copy_back(x);
				for (l = 0; l < 2; l++)
				{
					uint8_t* const output = l ? mapped->data.u8 : x->data.u8;
					if (k == 0)
						ccv_nnc_compat_depalettize(a, CCV_16F, length, 8, 1280, output, COUNT, s);
					else if (k == 1)
						ccv_nnc_depalettize(a, CCV_16F, CCV_TENSOR_GPU_MEMORY, length, 8, 1280, output, COUNT);
					else if (k == 2)
						ccv_nnc_compat_decode_qx(a, ccv_nnc_tensor_palettize(x->info, 8, 1280), output, s);
					else if (k == 3)
						ccv_nnc_compat_dequantize_8i_rowwise(a, CCV_16F, length, COLS, output, COUNT, s);
					else
						ccv_nnc_compat_dequantize_8i_rowwise_x_fp(a, CCV_16F, length, COLS, CCV_NNC_QX_8I_ROWWISE_Q6_K, output, COUNT, s);
				}
				REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(2), ccv_nnc_no_hint, 0, TENSOR_LIST(mapped), TENSOR_LIST(b), s), "SCALAR_MUL should run");
				REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(2), ccv_nnc_no_hint, 0, TENSOR_LIST(x), TENSOR_LIST(c), s), "SCALAR_MUL should run");
				ccv_nnc_stream_context_wait(stream);
				REQUIRE(!_is_same(before, x), "decoder %d on GPU %d should write something", k, i);
				REQUIRE(_is_same(mapped, x), "decoder %d on GPU %d should write the same to system memory", k, i);
				REQUIRE(_is_same(b, c), "a command on GPU %d should read what decoder %d wrote %s a stream", i, k, j ? "without" : "on");
				cufree(i, a);
				ccv_nnc_tensor_free(before);
				ccv_nnc_tensor_free(values);
			}
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_tensor_free(h);
		ccv_nnc_tensor_free(mapped);
		ccv_nnc_tensor_free(x);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
	}
	ccfree(code);
}

TEST_CASE("move the parameters of a model to system memory")
{
	ccv_cnnp_model_t* const model = ccv_cnnp_dense(2048, 1, 0, 1, "dense");
	const ccv_nnc_tensor_param_t params = _gpu(0, CPU_TENSOR_NHWC(32F, 4, 1024));
	ccv_cnnp_model_compile(model, &params, 1, CMD_NOOP(), CMD_NOOP());
	ccv_nnc_tensor_t* const hx = _random(CPU_TENSOR_NHWC(32F, 4, 1024), 1);
	ccv_nnc_tensor_t* const x = _copy_to(0, hx);
	ccv_nnc_tensor_t* const y0 = ccv_nnc_tensor_new(0, _gpu(0, CPU_TENSOR_NHWC(32F, 4, 2048)), 0);
	ccv_nnc_tensor_t* const y1 = ccv_nnc_tensor_new(0, _gpu(0, CPU_TENSOR_NHWC(32F, 4, 2048)), 0);
	const ccv_cnnp_evaluate_param_t evaluate = { .is_test = 1 };
	ccv_cnnp_model_evaluate(model, evaluate, TENSOR_LIST(x), TENSOR_LIST(y0), 0, 0);
	// Before the first evaluation, a graph that is compiled already has the old addresses.
	ccv_cnnp_model_t* const unified = ccv_cnnp_model_copy(model, 1);
	ccv_cnnp_model_compile(unified, &params, 1, CMD_NOOP(), CMD_NOOP());
	ccv_cnnp_model_set_parameters(unified, ccv_cnnp_model_parameters(unified, ALL_PARAMETERS, ALL_PARAMETERS), model, ccv_cnnp_model_parameters(model, ALL_PARAMETERS, ALL_PARAMETERS));
	ccv_cnnp_model_parameters_to_unified_memory(unified, ccv_cnnp_model_parameters(unified, ALL_PARAMETERS, ALL_PARAMETERS), 0);
	ccv_cnnp_model_evaluate(unified, evaluate, TENSOR_LIST(x), TENSOR_LIST(y1), 0, 0);
	REQUIRE(_is_same(y0, y1), "the model should give the same result");
	ccv_cnnp_model_free(model);
	ccv_cnnp_model_free(unified);
	ccv_nnc_tensor_free(hx);
	ccv_nnc_tensor_free(x);
	ccv_nnc_tensor_free(y0);
	ccv_nnc_tensor_free(y1);
}

TEST_CASE("weights that don't fit are read from a database to system memory")
{
	int i;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
	{
		sqlite3* conn = 0;
		REQUIRE_EQ(SQLITE_OK, sqlite3_open(":memory:", &conn), "should open a database");
		ccv_nnc_tensor_t* const hw = _random(CPU_TENSOR_NHWC(32F, 1024, 768), 1);
		ccv_nnc_tensor_t* const hbias = _random(CPU_TENSOR_NHWC(32F, 1024), 2);
		ccv_nnc_tensor_t* const hx = _random(CPU_TENSOR_NHWC(32F, 16, 768), 3);
		ccv_nnc_tensor_write(hw, conn, "w", 0);
		ccv_nnc_tensor_write(hbias, conn, "bias", 0);
		const ccv_nnc_tensor_param_t w_params = _gpu(i, hw->info);
		const ccv_nnc_tensor_param_t bias_params = _gpu(i, hbias->info);
		ccv_nnc_tensor_t* w = 0;
		ccv_nnc_tensor_t* bias = 0;
		REQUIRE_EQ(CCV_IO_FINAL, ccv_nnc_tensor_read(conn, "w", 0, 0, &w_params, &w), "should read the weights");
		REQUIRE_EQ(CCV_IO_FINAL, ccv_nnc_tensor_read(conn, "bias", 0, 0, &bias_params, &bias), "should read the bias");
		REQUIRE_EQ(0, cuweightsreading(), "tensors are weights only while they are read");
		// Memory of the GPU cannot be read here.
		REQUIRE_EQ(0, memcmp(w->data.u8, hw->data.u8, sizeof(float) * 1024 * 768), "the weights should be in system memory");
		REQUIRE(_is_same(bias, hbias), "the bias should be the same");
		ccv_nnc_tensor_t* const x = _copy_to(i, hx);
		ccv_nnc_tensor_t* const gw = _copy_to(i, hw);
		ccv_nnc_tensor_t* const y0 = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(32F, 16, 1024)), 0);
		ccv_nnc_tensor_t* const y1 = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(32F, 16, 1024)), 0);
		REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(x, gw, bias), TENSOR_LIST(y0), 0), "GEMM should run");
		REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(x, w, bias), TENSOR_LIST(y1), 0), "GEMM should run with weights in system memory");
		REQUIRE(_is_same(y0, y1), "the result should be the same");
		ccv_nnc_tensor_free(hw);
		ccv_nnc_tensor_free(hbias);
		ccv_nnc_tensor_free(hx);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(bias);
		ccv_nnc_tensor_free(x);
		ccv_nnc_tensor_free(gw);
		ccv_nnc_tensor_free(y0);
		ccv_nnc_tensor_free(y1);
		sqlite3_close(conn);
	}
}

TEST_CASE("a tensor that failed to allocate is refused by commands")
{
	// 64 TiB, there is nothing in the file, and nothing reads it.
	const ccv_nnc_tensor_param_t huge = _gpu(0, CPU_TENSOR_NHWC(32F, 1 << 22, 1 << 22));
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, huge, 0);
	REQUIRE(a && !a->data.u8, "there is no GPU with this memory");
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new_from_file(huge, "/dev/null", 0, 0);
	REQUIRE(b && !b->data.u8, "there is no GPU with this memory");
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new_from_file(huge, "/dev/null", 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	REQUIRE(c && !c->data.u8, "there is no machine with this memory");
	const float zero = 0;
	ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new_from_raw(huge, &zero, sizeof(zero), 0);
	REQUIRE(d && !d->data.u8, "there is no GPU with this memory");
	const ccv_nnc_tensor_param_t params = _gpu(0, CPU_TENSOR_NHWC(32F, 16, 16));
	ccv_nnc_tensor_t* const hx = _random(CPU_TENSOR_NHWC(32F, 16, 16), 1);
	ccv_nnc_tensor_t* const x = _copy_to(0, hx);
	ccv_nnc_tensor_t* const y = ccv_nnc_tensor_new(0, params, 0);
	// Views of it are at an offset from 0, nothing should go there.
	ccv_nnc_tensor_view_t view = ccv_nnc_tensor_view(a, params, DIM_ALLOC(16, 16), DIM_ALLOC(1 << 22, 1));
	ccv_nnc_tensor_t slice = ccv_nnc_tensor((uint8_t*)0 + 4096, params, 0);
	ccv_nnc_stream_context_t* const stream = _stream_new(0);
	int i;
	for (i = 0; i < 2; i++)
	{
		ccv_nnc_stream_context_t* const s = i ? stream : 0;
		REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a), TENSOR_LIST(a), s), "ADD should fail");
		REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(x, (ccv_nnc_tensor_t*)&view), TENSOR_LIST(y), s), "ADD of a view should fail");
		REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST((ccv_nnc_tensor_t*)&view), s), "SET of a view should fail");
		REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hx), TENSOR_LIST(&slice), s), "DATA_TRANSFER to a slice should fail");
		REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(&slice), TENSOR_LIST(x), s), "DATA_TRANSFER from a slice should fail");
		REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(x), TENSOR_LIST((ccv_nnc_tensor_t*)&view), s), "DATA_TRANSFER to a view should fail");
		REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_FORMAT_TRANSFORM_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(&slice), TENSOR_LIST(x), s), "FORMAT_TRANSFORM of a slice should fail");
	}
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_tensor_t* const nan_x = _copy_back(x);
	ccv_nnc_tensor_t* const nan_y = _copy_back(y);
	int is_nan = 1;
	for (i = 0; i < 256; i++)
		is_nan = is_nan && isnan(nan_x->data.f32[i]) && isnan(nan_y->data.f32[i]);
	REQUIRE(is_nan, "what is made from a tensor without memory should be NaN");
	ccv_nnc_tensor_free(nan_x);
	ccv_nnc_tensor_free(nan_y);
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hx), TENSOR_LIST(x), stream), "should give it its values back");
	// This is what reading weights does.
	cumemcpy(a->data.u8, CCV_TENSOR_GPU_MEMORY, hx->data.u8, CCV_TENSOR_CPU_MEMORY, 1024);
	cumemcpy(slice.data.u8, CCV_TENSOR_GPU_MEMORY, hx->data.u8, CCV_TENSOR_CPU_MEMORY, 1024);
	ccv_nnc_stream_context_wait(stream);
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(x, x), TENSOR_LIST(y), stream), "the stream should still work");
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_t* const hy = _copy_back(y);
	for (i = 0; i < 256; i++)
		hx->data.f32[i] *= 2;
	REQUIRE_TENSOR_EQ(hx, hy, "and give the right result");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(d);
	ccv_nnc_tensor_free(hx);
	ccv_nnc_tensor_free(hy);
	ccv_nnc_tensor_free(x);
	ccv_nnc_tensor_free(y);
}

TEST_CASE("weights from a file that is missing or too short are refused by commands")
{
	const ccv_nnc_tensor_param_t params = _gpu(0, CPU_TENSOR_NHWC(32F, 512, 512));
	char path[] = "/tmp/sycl.offload.tests.XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0, "should be able to create a file");
	ccv_nnc_tensor_t* const h = _random(CPU_TENSOR_NHWC(32F, 512, 512), 1);
	const size_t size = sizeof(float) * 512 * 512;
	REQUIRE_EQ(write(fd, h->data.u8, size), size, "should be able to write the file");
	close(fd);
	ccv_nnc_tensor_t* const y = ccv_nnc_tensor_new(0, params, 0);
	int i;
	for (i = 0; i < 6; i++)
	{
		// The whole file, one byte too few, and no file.
		const char* const name = i / 2 == 2 ? "/tmp/sycl.offload.tests/missing" : path;
		ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new_from_file(params, name, i / 2 == 1, i % 2 ? CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND : 0);
		REQUIRE(w, "there should be a tensor in any case");
		const int status = ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(w), TENSOR_LIST(y), 0);
		REQUIRE_EQ(status, i / 2 ? CCV_NNC_EXEC_INVALID : CCV_NNC_EXEC_SUCCESS, "case %d", i);
		if (i / 2 == 0)
		{
			ccv_nnc_tensor_t* const hy = _copy_back(y);
			REQUIRE_TENSOR_EQ(h, hy, "should be the content of the file");
			ccv_nnc_tensor_free(hy);
		}
		ccv_nnc_tensor_free(w);
	}
	unlink(path);
	ccv_nnc_tensor_free(h);
	ccv_nnc_tensor_free(y);
}

TEST_CASE("commands without memory are not all reported")
{
	char path[] = "/tmp/sycl.offload.tests.XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0, "should be able to create a file");
	unlink(path);
	const ccv_nnc_tensor_param_t huge = _gpu(0, CPU_TENSOR_NHWC(32F, 1 << 22, 1 << 22));
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, huge, 0);
	fflush(stderr);
	const int saved = dup(2);
	dup2(fd, 2);
	int i, failed = 0;
	for (i = 0; i < 500; i++)
	{
		failed += ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, a), TENSOR_LIST(a), 0) != CCV_NNC_EXEC_SUCCESS;
		// Small tensors still fit, that is no reason to start again.
		void* const small = cumalloc(0, 4096);
		void* const large = cumalloc(0, (size_t)1 << 46);
		failed += small && !large;
		cufree(0, small);
	}
	fflush(stderr);
	dup2(saved, 2);
	close(saved);
	char text[8192] = {};
	const ssize_t length = pread(fd, text, sizeof(text) - 1, 0);
	close(fd);
	REQUIRE_EQ(failed, 1000, "all should fail");
	REQUIRE(length > 0 && length < sizeof(text) - 1, "should not print much");
	const char* const messages[] = { "its allocation failed", "out of memory on GPU" };
	for (i = 0; i < 2; i++)
	{
		int lines = 0;
		const char* line = text;
		for (; (line = strstr(line, messages[i])); line++)
			++lines;
		REQUIRE(lines > 0 && lines <= 5, "should print at most the first 3, the 10th and the 100th: %s", text); // The cases before this one count, too.
		REQUIRE(strstr(text, "(100 times)"), "should print how many there are: %s", text);
	}
	ccv_nnc_tensor_free(a);
}

static int _is_all_nan(const ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_tensor_t* const copy = _copy_back(tensor);
	const int count = ccv_nnc_tensor_count(copy->info);
	int i, is_nan = 1;
	for (i = 0; is_nan && i < count; i++)
		is_nan = isnan(copy->data.f32[i]);
	ccv_nnc_tensor_free(copy);
	return is_nan;
}

TEST_CASE("a command that is refused gives NaN in a graph, and changes nothing if it is called directly")
{
	int i, j;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
	{
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(16F, 4, 6)), 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(32F, 4, 6)), 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, _gpu(i, CPU_TENSOR_NHWC(32F, 4, 6)), 0);
		// A transfer doesn't convert.
		const ccv_nnc_cmd_t cmd = CMD_DATA_TRANSFER_FORWARD();
		for (j = 0; j < 4; j++)
		{
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(a, b, c), 0);
			ccv_nnc_stream_context_t* const stream = _stream_new(i);
			if (j == 0)
			{
				REQUIRE(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), stream) != CCV_NNC_EXEC_SUCCESS, "should be refused");
				ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(b, b), TENSOR_LIST(c), stream);
				ccv_nnc_stream_context_wait(stream);
				ccv_nnc_tensor_t* const hc = _copy_back(c);
				REQUIRE_EQ(hc->data.f32[23], 2, "the output should still be 1, and this 2");
				ccv_nnc_tensor_free(hc);
			} else if (j < 3) {
				ccv_nnc_graph_t* const graph = ccv_nnc_graph_new();
				const ccv_nnc_graph_exec_t refused = ccv_nnc_graph_exec_new(graph, cmd, ccv_nnc_no_hint, TENSOR_LIST(a), TENSOR_LIST(b));
				const ccv_nnc_graph_exec_t add = ccv_nnc_graph_exec_new(graph, CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, TENSOR_LIST(b, b), TENSOR_LIST(c));
				ccv_nnc_graph_exec_concat(graph, refused, add);
				ccv_nnc_graph_set_sources(graph, &refused, 1);
				ccv_nnc_graph_set_destinations(graph, &add, 1);
				int exec_cvt[2];
				ccv_nnc_graph_topsort(graph, exec_cvt, 2); // A schedule needs this.
				if (j == 2)
				{
					ccv_nnc_graph_set_default_static_schedule(graph, CCV_STREAM_CONTEXT_GPU, 0);
					ccv_nnc_graph_run_with_schedule(graph, 0, 0, 0, stream);
				} else
					ccv_nnc_graph_run(graph, 0, TRAVERSE_FULL, 0, 0);
				ccv_nnc_stream_context_wait(stream);
				REQUIRE(_is_all_nan(b) && _is_all_nan(c), "both should be NaN");
				ccv_nnc_graph_free(graph);
			} else {
				ccv_nnc_dynamic_graph_t* const graph = ccv_nnc_dynamic_graph_new();
				const ccv_nnc_tensor_variable_t va = ccv_nnc_tensor_variable_new(graph, a->info);
				const ccv_nnc_tensor_variable_t vb = ccv_nnc_tensor_variable_new(graph, b->info);
				ccv_nnc_tensor_variable_set(graph, va, a);
				ccv_nnc_tensor_variable_set(graph, vb, b);
				ccv_nnc_dynamic_graph_exec(graph, cmd, ccv_nnc_no_hint, 0, TENSOR_VARIABLE_LIST(va), TENSOR_VARIABLE_LIST(vb), 0, stream);
				ccv_nnc_stream_context_wait(stream);
				REQUIRE(_is_all_nan(b), "it should be NaN");
				ccv_nnc_dynamic_graph_free(graph);
			}
			ccv_nnc_stream_context_free(stream);
		}
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
	}
}

TEST_CASE("a graph whose activations don't fit gives NaN, and the next one works")
{
	int i, j;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
		for (j = 0; j < 2; j++)
		{
			// With the large size, this makes a matrix of 64 TiB in between.
			const int size = j ? 64 : 1 << 22;
			const ccv_nnc_tensor_param_t params = _gpu(i, CPU_TENSOR_NHWC(32F, size, 1));
			ccv_nnc_symbolic_graph_t* const symbolic_graph = ccv_nnc_symbolic_graph_new();
			const ccv_nnc_tensor_symbol_t a = ccv_nnc_tensor_symbol_new(symbolic_graph, params, "a");
			const ccv_nnc_tensor_symbol_t b = ccv_nnc_tensor_symbol_new(symbolic_graph, _gpu(i, CPU_TENSOR_NHWC(32F, size, size)), "b");
			const ccv_nnc_tensor_symbol_t c = ccv_nnc_tensor_symbol_new(symbolic_graph, params, "c");
			ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), TENSOR_SYMBOL_LIST(a, a), TENSOR_SYMBOL_LIST(b), "outer product");
			ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_REDUCE_SUM_FORWARD(1), TENSOR_SYMBOL_LIST(b), TENSOR_SYMBOL_LIST(c), "sum");
			ccv_nnc_graph_exec_symbol_autogen(symbolic_graph, 0, 0, CCV_NNC_AUTOGEN_ALL_EXECS | CCV_NNC_AUTOGEN_SOURCES_AND_DESTINATIONS);
			ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const y = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(x, y), 0);
			ccv_nnc_graph_t* graph = 0;
			ccv_nnc_tensor_arena_t* tensor_arena = 0;
			ccv_nnc_graph_exec_arena_t* graph_exec_arena = 0;
			ccv_nnc_symbolic_graph_compile(symbolic_graph, ccv_nnc_default_compile_params, TENSOR_BIND_MAP(KV(a, x), KV(c, y)), TENSOR_SYMBOL_LIST(c), SYMBOLIC_GRAPH_SOURCES(symbolic_graph), SYMBOLIC_GRAPH_DESTINATIONS(symbolic_graph), &graph, &tensor_arena, &graph_exec_arena);
			ccv_nnc_graph_run(graph, 0, TRAVERSE_FULL, 0, 0);
			if (j)
			{
				ccv_nnc_tensor_t* const hy = _copy_back(y);
				REQUIRE_EQ_WITH_TOLERANCE(hy->data.f32[size - 1], size, 1e-3, "the sum of ones should be right");
				ccv_nnc_tensor_free(hy);
			} else
				REQUIRE(_is_all_nan(y), "the output should be NaN");
			ccv_nnc_symbolic_graph_free(symbolic_graph);
			ccv_nnc_graph_free(graph);
			ccv_nnc_tensor_arena_free(tensor_arena);
			ccv_nnc_graph_exec_arena_free(graph_exec_arena);
			ccv_nnc_tensor_free(x);
			ccv_nnc_tensor_free(y);
		}
}

TEST_CASE("a variable of a dynamic graph that doesn't fit gives NaN, and the next one works")
{
	int i, j;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
	{
		ccv_nnc_dynamic_graph_t* const graph = ccv_nnc_dynamic_graph_new();
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		for (j = 0; j < 3; j++) // The memory of the first one should not be used again for the third.
		{
			const int size = j == 1 ? 64 : 1 << 22;
			const ccv_nnc_tensor_variable_t a = ccv_nnc_tensor_variable_new(graph, _gpu(i, CPU_TENSOR_NHWC(32F, size, size)));
			const ccv_nnc_tensor_variable_t b = ccv_nnc_tensor_variable_new(graph);
			ccv_nnc_dynamic_graph_exec(graph, CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, 0, TENSOR_VARIABLE_LIST(a), 0, stream);
			ccv_nnc_dynamic_graph_exec(graph, CMD_REDUCE_SUM_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_VARIABLE_LIST(a), TENSOR_VARIABLE_LIST(b), 0, stream);
			ccv_nnc_stream_context_wait(stream);
			ccv_nnc_tensor_t* const y = ccv_nnc_tensor_from_variable(graph, b);
			if (j == 1)
			{
				ccv_nnc_tensor_t* const hy = _copy_back(y);
				REQUIRE_EQ_WITH_TOLERANCE(hy->data.f32[size - 1], size, 1e-3, "the sum of ones should be right");
				ccv_nnc_tensor_free(hy);
			} else
				REQUIRE(_is_all_nan(y), "the output should be NaN");
			ccv_nnc_tensor_variable_free(graph, a);
			ccv_nnc_tensor_variable_free(graph, b);
		}
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_dynamic_graph_free(graph);
	}
}

#include "case_main.h"
