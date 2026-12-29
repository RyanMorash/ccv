#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/_ccv_nnc_stream.h>
#include <nnc/_ccv_nnc_xpu_alloc.h>
#include <nnc/gpu/ccv_nnc_compat.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define MB ((size_t)1 << 20)

// One case starts this program a second time, to have somebody else on the GPU. That process takes all but so much of the memory, says
// so, and keeps it until its standard input is closed.
static void _fill_gpu(const int device, const int leave_mb)
{
	void* blocks[1024];
	int i, count = 0;
	while (count < 1024 && (blocks[count] = cumalloc(device, 128 * MB)))
		++count;
	for (i = 0; i < leave_mb / 128 && count > 0; i++)
		cufree(device, blocks[--count]);
	char c = 1;
	if (write(STDOUT_FILENO, &c, 1) == 1)
		while (read(STDIN_FILENO, &c, 1) > 0)
			;
	for (i = 0; i < count; i++)
		cufree(device, blocks[i]);
}

TEST_SETUP()
{
	ccv_nnc_init();
	int device, leave_mb;
	const char* const fill = getenv("CCV_SYCL_TEST_FILL");
	if (fill && sscanf(fill, "%d,%d", &device, &leave_mb) == 2)
	{
		_fill_gpu(device, leave_mb);
		exit(0);
	}
}

#define GPU(device_id) (CCV_TENSOR_GPU_MEMORY | ((device_id) << 8))

static double _now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// A pattern where every 8 bytes are different.
static void _fill(uint8_t* const data, const size_t size, const uint64_t seed)
{
	size_t i;
	for (i = 0; i < size; i += 8)
	{
		const uint64_t x = (i / 8 + seed) * 0x9e3779b97f4a7c15ull;
		memcpy(data + i, &x, ccv_min(size - i, 8));
	}
}

static int _check(const uint8_t* const data, const size_t size, const uint64_t seed)
{
	size_t i;
	for (i = 0; i < size; i += 8)
	{
		const uint64_t x = (i / 8 + seed) * 0x9e3779b97f4a7c15ull;
		if (memcmp(data + i, &x, ccv_min(size - i, 8)) != 0)
			return 0;
	}
	return 1;
}

static ccv_nnc_stream_context_t* _stream_new(const int device)
{
	int type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(type, device);
	return ccv_nnc_stream_context_new(type);
}

// Work that takes a while and that has a result: b becomes a * scale.
#define BUSY_COUNT (32 * MB)
typedef struct {
	int device;
	void* a;
	void* b;
} busy_t;

static void _busy_run(const busy_t busy, ccv_nnc_stream_context_t* const stream, const int times)
{
	int i;
	for (i = 0; i < times; i++)
		ccv_nnc_compat_dequantize_8i_rowwise(busy.a, CCV_32F, BUSY_COUNT + sizeof(float), BUSY_COUNT, busy.b, BUSY_COUNT, stream);
}

static busy_t _busy_new(const int device, const float scale)
{
	const size_t size = BUSY_COUNT + 128;
	uint8_t* const h = (uint8_t*)ccmalloc(size);
	size_t i;
	for (i = 0; i < BUSY_COUNT; i++)
		h[i] = (uint8_t)(i * 7);
	((float*)(h + BUSY_COUNT))[0] = scale;
	busy_t busy = {
		.device = device,
		.a = cumalloc(device, size),
		.b = cumalloc(device, BUSY_COUNT * sizeof(float))
	};
	cumemcpy(busy.a, GPU(device), h, CCV_TENSOR_CPU_MEMORY, size);
	memset(h, 0, 4096);
	cumemcpy(busy.b, GPU(device), h, CCV_TENSOR_CPU_MEMORY, 4096);
	ccfree(h);
	// The first launch compiles the kernel, and that is not what the tests measure. b has to stay wrong until there is work.
	void* const c = cumalloc(device, BUSY_COUNT * sizeof(float));
	ccv_nnc_stream_context_t* const stream = _stream_new(device);
	_busy_run((busy_t){
		.device = device,
		.a = busy.a,
		.b = c
	}, stream, 1);
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_stream_context_free(stream);
	cufree(device, c);
	return busy;
}

static void _busy_free(const busy_t busy)
{
	cufree(busy.device, busy.a);
	cufree(busy.device, busy.b);
}

static ccv_nnc_stream_signal_t* _signal_new(const int device)
{
	int type = CCV_STREAM_CONTEXT_GPU;
	CCV_STREAM_SET_DEVICE_ID(type, device);
	return ccv_nnc_stream_signal_new(type);
}

static ccv_nnc_tensor_param_t _bytes(const int type, const size_t size)
{
	ccv_nnc_tensor_param_t params = {
		.type = type,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = CCV_8U,
		.dim = { (int)size }
	};
	return params;
}

static int _transfer(void* const dest, const int dest_type, void* const src, const int src_type, const size_t size, ccv_nnc_stream_context_t* const stream)
{
	ccv_nnc_tensor_t a = ccv_nnc_tensor(src, _bytes(src_type, size), 0);
	ccv_nnc_tensor_t b = ccv_nnc_tensor(dest, _bytes(dest_type, size), 0);
	return ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(&a), TENSOR_LIST(&b), stream);
}

TEST_CASE("find the GPUs and allocate on each")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	REQUIRE_EQ(device_count, ccv_nnc_gpu_device_count(), "should be the same count");
	const size_t sizes[] = { 1, 100, 4096, 65536 + 1, 3 * MB, 300 * MB };
	int i, j;
	uint8_t* const h = (uint8_t*)ccmalloc(300 * MB);
	for (i = 0; i < device_count; i++)
	{
		void* ptrs[sizeof(sizes) / sizeof(sizes[0])];
		for (j = 0; j < sizeof(sizes) / sizeof(sizes[0]); j++)
		{
			ptrs[j] = cumalloc(i, sizes[j]);
			REQUIRE(ptrs[j], "should allocate %zu bytes on GPU %d", sizes[j], i);
			REQUIRE_EQ((uintptr_t)ptrs[j] % 64, 0, "should be aligned");
			_fill(h, sizes[j], i + j);
			cumemcpy(ptrs[j], GPU(i), h, CCV_TENSOR_CPU_MEMORY, sizes[j]);
		}
		for (j = 0; j < sizeof(sizes) / sizeof(sizes[0]); j++)
		{
			memset(h, 0, sizes[j]);
			cumemcpy(h, CCV_TENSOR_CPU_MEMORY, ptrs[j], GPU(i), sizes[j]);
			REQUIRE(_check(h, sizes[j], i + j), "allocations should not overlap");
			cufree(i, ptrs[j]);
		}
		REQUIRE(!cumalloc(i, 0), "nothing to allocate");
		cufree(i, 0);
		REQUIRE(!cumallocmanaged(i, 4096), "small tensors are not worth to be offloaded");
	}
	ccfree(h);
}

typedef struct {
	int device_id;
	int called;
	void* reserve;
} pressure_t;

static void _pressure(const int device_id, void* const context)
{
	pressure_t* const pressure = (pressure_t*)context;
	++pressure->called;
	pressure->device_id = device_id;
	if (pressure->reserve)
		cufree(device_id, pressure->reserve);
	pressure->reserve = 0;
}

TEST_CASE("a full GPU calls the memory pressure handlers, retries, and then fails without overcommit")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	int i, j;
	for (i = 0; i < device_count; i++)
	{
		void* blocks[256];
		int count = 0;
		pressure_t none = {};
		const int none_id = curegmp(i, _pressure, &none);
		pressure_t other = {};
		const int other_id = curegmp((i + 1) % 64, _pressure, &other);
		while (count < 256 && (blocks[count] = cumalloc(i, 1024 * MB)))
			++count;
		REQUIRE(count > 1 && count < 256, "should run out of memory at some point, not page to the system memory");
		REQUIRE_EQ(none.called, 1, "should be called when it ran out of memory, once");
		REQUIRE_EQ(none.device_id, i, "should be called with the device");
		REQUIRE_EQ(other.called, 0, "the handler for another device should not be called");
		pressure_t pressure = {
			.reserve = blocks[--count]
		};
		const int id = curegmp(-1, _pressure, &pressure);
		void* const ptr = cumalloc(i, 1024 * MB);
		REQUIRE(ptr, "should succeed after the handler freed memory");
		REQUIRE_EQ(pressure.called, 1, "should be called once");
		REQUIRE_EQ(pressure.device_id, i, "the handler for any device should get the device");
		cuunregmp(id);
		REQUIRE(!cumalloc(i, 1024 * MB), "should be out of memory again");
		REQUIRE_EQ(pressure.called, 1, "should not be called after it is unregistered");
		REQUIRE_EQ(none.called, 3, "should be called every time");
		cuunregmp(none_id);
		cuunregmp(other_id);
		cufree(i, ptr);
		for (j = 0; j < count; j++)
			cufree(i, blocks[j]);
	}
}

// What a process has on all GPUs, from the kernel. What is paged out to the system memory doesn't count. -1 if the kernel doesn't tell.
static int64_t _vram(const pid_t pid)
{
	char path[PATH_MAX];
	snprintf(path, sizeof(path), "/proc/%d/fdinfo", (int)pid);
	DIR* const dir = opendir(path);
	if (!dir)
		return -1;
	int clients[256];
	int i, count = 0;
	int64_t sum = -1;
	struct dirent* entry;
	while ((entry = readdir(dir)))
	{
		snprintf(path, sizeof(path), "/proc/%d/fdinfo/%s", (int)pid, entry->d_name);
		FILE* const file = fopen(path, "r");
		if (!file)
			continue;
		char line[256], unit[8];
		int client = -1;
		long long size = -1, value;
		while (fgets(line, sizeof(line), file))
		{
			(void)sscanf(line, "drm-client-id: %d", &client);
			unit[0] = 0;
			if (sscanf(line, "drm-total-vram0: %lld %7s", &value, unit) >= 1)
				size = value << (strcmp(unit, "GiB") == 0 ? 30 : strcmp(unit, "MiB") == 0 ? 20 : strcmp(unit, "KiB") == 0 ? 10 : 0);
		}
		fclose(file);
		for (i = 0; i < count; i++)
			if (clients[i] == client) // Several files can be the same client.
				break;
		if (client < 0 || size < 0 || i < count || count == 256)
			continue;
		clients[count++] = client;
		sum = ccv_max(sum, 0) + size;
	}
	closedir(dir);
	return sum;
}

TEST_CASE("memory is free as soon as it is freed")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	void* blocks[256];
	uint8_t* const h = (uint8_t*)ccmalloc(MB);
	int i, j, k;
	for (i = 0; i < device_count; i++)
	{
		// Gives back what earlier cases left on this GPU.
		REQUIRE(!cumalloc(i, 1024 * 1024 * MB), "should not have a terabyte");
		const int64_t before = _vram(getpid());
		int most = 0;
		while (most < 256 && (blocks[most] = cumalloc(i, 1024 * MB)))
			++most;
		REQUIRE(most > 1 && most < 256, "should run out of memory");
		for (j = 0; j < most; j++)
			cufree(i, blocks[j]);
		// Of all sizes, both ccv and the driver would like to keep these.
		static const int sizes[] = { 1, 2, 5, 8, 32, 60, 128, 200, 256, 300 };
		for (k = 0; k < 10; k++)
		{
			for (j = 0; j < 12; j++)
				REQUIRE((blocks[j] = cumalloc(i, sizes[k] * MB)), "should allocate %d MiB", sizes[k]);
			for (j = 0; j < 12; j++)
				cufree(i, blocks[j]);
		}
		const int64_t kept = _vram(getpid());
		REQUIRE(kept - before <= (most + 1) * 1024 * (int64_t)MB / 8 + 256 * (int64_t)MB, "should only keep a part of the GPU, not %d MiB", (int)((kept - before) >> 20));
		const double start = _now();
		int count = 0;
		while (count < most && (blocks[count] = cumalloc(i, 1024 * MB)))
			++count;
		const double elapsed = _now() - start;
		REQUIRE_EQ(count, most, "should get the same memory again");
		REQUIRE(elapsed < 5000, "should not wait for it, this took %g ms", elapsed);
		const int64_t all = _vram(getpid());
		REQUIRE(all < 0 || all >= most * 1024 * (int64_t)MB, "should be on the GPU, only %d MiB are", (int)(all >> 20));
		for (j = 0; j < most; j++)
		{
			_fill(h, MB, i * 1000 + j);
			cumemcpy(blocks[j], GPU(i), h, CCV_TENSOR_CPU_MEMORY, MB);
			cumemcpy((uint8_t*)blocks[j] + 1023 * MB, GPU(i), h, CCV_TENSOR_CPU_MEMORY, MB);
		}
		for (j = 0; j < most; j++)
		{
			for (k = 0; k < 2; k++)
			{
				memset(h, 0, MB);
				cumemcpy(h, CCV_TENSOR_CPU_MEMORY, (uint8_t*)blocks[j] + k * 1023 * MB, GPU(i), MB);
				REQUIRE(_check(h, MB, i * 1000 + j), "block %d should have its own memory", j);
			}
			cufree(i, blocks[j]);
		}
	}
	ccfree(h);
}

TEST_CASE("a freed block is used again after the kernels that use it, and an idle process keeps nothing")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	uint8_t* const h = (uint8_t*)cuhostalloc(MB);
	REQUIRE(h, "should be able to allocate");
	const size_t size = BUSY_COUNT * sizeof(float);
	int i, j;
	for (i = 0; i < device_count; i++)
	{
		void* const a = cumalloc(i, 80 * MB);
		cufree(i, a);
		void* const b = cumalloc(i, 80 * MB - 12345);
		REQUIRE(b == a, "should be the same block");
		REQUIRE(cuhasmemory((uint8_t*)b + 80 * MB - 12346) && !cuhasmemory((uint8_t*)b + 80 * MB - 12345), "should have the size that was asked for");
		cufree(i, b);
		REQUIRE(!cuhasmemory(b), "should be freed");
		void* const c = cumalloc(i, 20 * MB);
		REQUIRE(c && c != a, "should not waste a large block");
		cufree(i, c);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		ccv_nnc_stream_context_t* const other = _stream_new(i);
		const busy_t busy = _busy_new(i, 1);
		for (j = 0; j < 5; j++)
		{
			_fill(h, MB, j);
			void* const old = cumalloc(i, size);
			REQUIRE(old, "should have memory");
			_busy_run((busy_t){
				.device = i,
				.a = busy.a,
				.b = old
			}, stream, 20);
			cufree(i, old); // The kernels still write to it.
			void* const ptr = cumalloc(i, size);
			REQUIRE(ptr == old, "should be the same block");
			// Copies from pinned memory on another stream don't wait for these kernels. cumemcpy does, and other kernels run after them too.
			REQUIRE_EQ(_transfer(ptr, GPU(i), h, CCV_TENSOR_CPU_MEMORY, MB, other), CCV_NNC_EXEC_SUCCESS, "should copy");
			REQUIRE_EQ(_transfer((uint8_t*)ptr + size - MB, GPU(i), h, CCV_TENSOR_CPU_MEMORY, MB, other), CCV_NNC_EXEC_SUCCESS, "should copy");
			ccv_nnc_stream_context_wait(other);
			ccv_nnc_stream_context_wait(stream);
			memset(h, 0, MB);
			cumemcpy(h, CCV_TENSOR_CPU_MEMORY, ptr, GPU(i), MB);
			REQUIRE(_check(h, MB, j), "nothing should write to it any more");
			memset(h, 0, MB);
			cumemcpy(h, CCV_TENSOR_CPU_MEMORY, (uint8_t*)ptr + size - MB, GPU(i), MB);
			REQUIRE(_check(h, MB, j), "nothing should write to it any more");
			cufree(i, ptr);
		}
		_busy_free(busy);
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_stream_context_free(other);
	}
	cuhostfree(h);
	const int64_t before = _vram(getpid());
	if (before < 0)
		return;
	REQUIRE(before >= (int64_t)size, "should keep the last block for a while");
	const double start = _now();
	int64_t after;
	do {
		usleep(100000);
		after = _vram(getpid());
	} while (after > before - device_count * (int64_t)size && _now() - start < 20000);
	REQUIRE(after <= before - device_count * (int64_t)size, "should give everything back in the end, still has %d of %d MiB", (int)(after >> 20), (int)(before >> 20));
}

TEST_CASE("blocks that are larger than what was asked for don't use up the GPU")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	void* large[256];
	void* blocks[1024];
	int i, j, k;
	for (i = 0; i < device_count; i++)
	{
		// Leave 7 GiB. ccv keeps nothing for itself if an eighth of the GPU is free, or less.
		int large_count = 0;
		while (large_count < 256 && (large[large_count] = cumalloc(i, 1024 * MB)))
			++large_count;
		REQUIRE(large_count > 1 && large_count < 256, "should run out of memory");
		for (j = 0; j < 7 && large_count > 0; j++)
			cufree(i, large[--large_count]);
		int counts[2] = {};
		for (k = 0; k < 2; k++)
		{
			void* const none = cumalloc(i, 1024 * 1024 * MB); // Gives back everything that is kept.
			cufree(i, none);
			if (k == 1) // What is kept of these would waste 2 MiB each.
			{
				int count = 0;
				while (count < 200 && (blocks[count] = cumalloc(i, 18 * MB)))
					++count;
				for (j = 0; j < count; j++)
					cufree(i, blocks[j]);
			}
			while (counts[k] < 1024 && (blocks[counts[k]] = cumalloc(i, 16 * MB)))
				++counts[k];
			for (j = 0; j < counts[k]; j++)
				cufree(i, blocks[j]);
		}
		for (j = 0; j < large_count; j++)
			cufree(i, large[j]);
		REQUIRE(counts[0] > 0 && counts[0] < 1024, "should run out of memory");
		REQUIRE((counts[0] - counts[1]) * 16 <= 128, "should get %d MiB, only got %d MiB", counts[0] * 16, counts[1] * 16);
	}
}

extern char** environ;

typedef struct {
	pid_t pid;
	int input;
} other_t;

// Returns after the other process has its memory.
static other_t _other_new(const int device, const int leave_mb)
{
	other_t other = {};
	int input[2], output[2];
	if (pipe(input) != 0 || pipe(output) != 0)
		return other;
	posix_spawn_file_actions_t actions;
	posix_spawn_file_actions_init(&actions);
	posix_spawn_file_actions_adddup2(&actions, input[0], STDIN_FILENO);
	posix_spawn_file_actions_adddup2(&actions, output[1], STDOUT_FILENO);
	int i, size = 0;
	for (i = 0; i < 2; i++)
	{
		posix_spawn_file_actions_addclose(&actions, input[i]);
		posix_spawn_file_actions_addclose(&actions, output[i]);
	}
	while (environ[size])
		++size;
	char** const env = (char**)ccmalloc(sizeof(char*) * (size + 3));
	memcpy(env, environ, sizeof(char*) * size);
	char fill[64];
	snprintf(fill, sizeof(fill), "CCV_SYCL_TEST_FILL=%d,%d", device, leave_mb);
	env[size] = fill;
	env[size + 1] = "CCV_SYCL_POOL_MEMORY_MB=0"; // What it leaves should be there right away.
	env[size + 2] = 0;
	char* const argv[] = { "sycl.runtime.tests", 0 };
	if (posix_spawn(&other.pid, "/proc/self/exe", &actions, 0, argv, env) != 0)
		other.pid = 0;
	posix_spawn_file_actions_destroy(&actions);
	ccfree(env);
	close(input[0]);
	close(output[1]);
	other.input = input[1];
	char c;
	const int is_ready = other.pid > 0 && read(output[0], &c, 1) == 1;
	close(output[0]);
	if (!is_ready)
	{
		close(other.input);
		if (other.pid > 0)
			waitpid(other.pid, 0, 0);
		other.pid = 0;
	}
	return other;
}

// Returns whether it ended as it should.
static int _other_free(const other_t other)
{
	int status = -1;
	close(other.input);
	waitpid(other.pid, &status, 0);
	return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

TEST_CASE("a GPU that another process has filled")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	void* blocks[256];
	int i, j, k;
	for (i = 0; i < device_count; i++)
	{
		// The other process sees that this one keeps some memory for itself, 1 GiB, after this gave back what earlier cases left.
		REQUIRE(!cumalloc(i, 1024 * 1024 * MB), "should not have a terabyte");
		for (j = 0; j < 8; j++)
			blocks[j] = cumalloc(i, 128 * MB);
		for (j = 0; j < 8; j++)
			cufree(i, blocks[j]);
		const other_t other = _other_new(i, 4096);
		REQUIRE(other.pid, "should start another process");
		// No early return, the other process has to end.
		void* const large = cumalloc(i, 8192 * MB);
		const int fits = cuweightsfit(i, 4096 * MB);
		int first = 0;
		while (first < 256 && (blocks[first] = cumalloc(i, 512 * MB)))
			++first;
		for (j = 0; j < first; j++)
			cufree(i, blocks[j]);
		// The driver would like to keep these, and doesn't give them back on its own as long as this process only has a small part of the GPU.
		static const int sizes[] = { 8, 32, 60, 128 };
		for (k = 0; k < 4; k++)
		{
			for (j = 0; j < 12; j++)
				blocks[j] = cumalloc(i, sizes[k] * MB);
			for (j = 0; j < 12; j++)
				cufree(i, blocks[j]);
		}
		int again = 0;
		while (again < 256 && (blocks[again] = cumalloc(i, 512 * MB)))
			++again;
		for (j = 0; j < again; j++)
			cufree(i, blocks[j]);
		int count = 0;
		while (count < 256 && (blocks[count] = cumalloc(i, 128 * MB)))
			++count;
		const int64_t ours = _vram(getpid());
		const int64_t theirs = _vram(other.pid);
		for (j = 0; j < count; j++)
			cufree(i, blocks[j]);
		if (large)
			cufree(i, large);
		const int is_ended = _other_free(other);
		// The kernel may take a moment to clean up after a process.
		void* after = 0;
		for (j = 0; j < 100 && !after; j++)
		{
			after = cumalloc(i, 8192 * MB);
			if (!after)
				usleep(20000);
		}
		cufree(i, after);
		REQUIRE(is_ended, "the other process should end without an error");
		REQUIRE(!large, "should not take what the other process has");
		REQUIRE(!fits, "should keep the weights in system memory");
		REQUIRE_EQ(again, first, "should get the same memory again");
		REQUIRE(first >= 8, "should get what the other process left, not only %d MiB", first * 512);
		REQUIRE(count * 128 >= first * 512, "should get as much in smaller blocks, not only %d MiB", count * 128);
		REQUIRE(count * 128 <= 4096 + 1024 + 512, "should not get more than there is, %d MiB", count * 128);
		REQUIRE(ours < 0 || ours >= count * 128 * (int64_t)MB, "should be on the GPU, only %d of %d MiB are", (int)(ours >> 20), count * 128);
		REQUIRE(theirs < 0 || theirs >= 8192 * (int64_t)MB, "should not push out the other process, it has %d MiB", (int)(theirs >> 20));
		REQUIRE(after, "should have the memory after the other process is gone");
	}
}

TEST_CASE("copy all sizes and alignments, and the memory can be reused after the copy returns")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t sizes[] = { 1, 3, 127, 128, 4096, 65537, MB / 2 + 1, MB, 2 * MB - 1, 2 * MB + 1, 16 * MB - 1, 16 * MB, 16 * MB + 1, 32 * MB + 5, 64 * MB, 256 * MB };
	const size_t offsets[] = { 0, 1, 64, 4100 };
	const size_t capacity = 256 * MB + 8192;
	uint8_t* pageable;
	REQUIRE_EQ(posix_memalign((void**)&pageable, 2 * MB, capacity), 0, "aligned to a huge page");
	uint8_t* registered;
	REQUIRE_EQ(posix_memalign((void**)&registered, 2 * MB, capacity), 0, "aligned to a huge page");
	REQUIRE(curegister(registered, capacity), "should be able to register");
	uint8_t* const pinned = (uint8_t*)cuhostalloc(capacity);
	REQUIRE(pinned, "should be able to allocate");
	uint8_t* const hosts[] = { pageable, registered, pinned };
	int i, j, k, l;
	for (i = 0; i < device_count; i++)
	{
		uint8_t* const a = (uint8_t*)cumalloc(i, capacity);
		uint8_t* const b = (uint8_t*)cumalloc(i, capacity);
		REQUIRE(a && b, "should be able to allocate");
		for (j = 0; j < 3; j++)
			for (k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
				for (l = 0; l < sizeof(offsets) / sizeof(offsets[0]); l++)
				{
					const size_t size = sizes[k];
					uint8_t* const h = hosts[j] + offsets[l];
					const size_t device_offset = offsets[(l + 1) % 4];
					const uint64_t seed = i * 1000 + j * 100 + k * 10 + l;
					_fill(h, size, seed);
					cumemcpy(a + device_offset, GPU(i), h, CCV_TENSOR_CPU_MEMORY, size);
					memset(h, 0xff, size); // If the copy is still in flight, this shows up.
					cumemcpy(b + offsets[l], GPU(i), a + device_offset, GPU(i), size);
					cumemcpy(h, CCV_TENSOR_CPU_MEMORY, b + offsets[l], GPU(i), size);
					REQUIRE(_check(h, size, seed), "GPU %d, host memory %d, size %zu, offset %zu", i, j, size, offsets[l]);
				}
		cufree(i, a);
		cufree(i, b);
	}
	_fill(pageable, 1000, 3);
	cumemcpy(pinned, CCV_TENSOR_CPU_MEMORY, pageable, CCV_TENSOR_CPU_MEMORY, 1000);
	REQUIRE(_check(pinned, 1000, 3), "copy between two host memories");
	cuunregister(registered);
	REQUIRE(curegister(registered, capacity), "should be able to register again");
	cuunregister(registered);
	cuhostfree(pinned);
	free(registered);
	free(pageable);
}

TEST_CASE("a copy from memory that is not pinned while another stream keeps the bus busy")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	// This goes through the staging buffers several times. The next part of it can only go there after the GPU has copied the one before, and
	// here, the GPU is late.
	const size_t size = 128 * MB;
	uint8_t* const pinned = (uint8_t*)cuhostalloc(size);
	REQUIRE(pinned, "should be able to allocate");
	memset(pinned, 1, size);
	uint8_t* const h = (uint8_t*)ccmalloc(size);
	uint8_t* const c = (uint8_t*)ccmalloc(size);
	int i, j, k;
	for (i = 0; i < device_count; i++)
	{
		void* const a = cumalloc(i, size);
		void* const b = cumalloc(i, size);
		REQUIRE(a && b, "should be able to allocate");
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		ccv_nnc_stream_context_t* const other = _stream_new(i);
		for (j = 0; j < 3; j++)
		{
			_fill(h, size, i * 10 + j);
			for (k = 0; k < 10; k++)
				REQUIRE_EQ(_transfer(b, GPU(i), pinned, CCV_TENSOR_CPU_MEMORY, size, other), CCV_NNC_EXEC_SUCCESS, "should copy");
			REQUIRE_EQ(_transfer(a, GPU(i), h, CCV_TENSOR_CPU_MEMORY, size, stream), CCV_NNC_EXEC_SUCCESS, "should copy");
			ccv_nnc_stream_context_wait(stream);
			ccv_nnc_stream_context_wait(other);
			memset(c, 0, size);
			cumemcpy(c, CCV_TENSOR_CPU_MEMORY, a, GPU(i), size);
			REQUIRE(_check(c, size, i * 10 + j), "GPU %d should have what was there when the copy started", i);
		}
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_stream_context_free(other);
		cufree(i, a);
		cufree(i, b);
	}
	ccfree(h);
	ccfree(c);
	cuhostfree(pinned);
}

TEST_CASE("a copy from memory that is pinned only at both ends doesn't read it later")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t size = 64 * MB;
	uint8_t* h;
	REQUIRE_EQ(posix_memalign((void**)&h, 2 * MB, size), 0, "aligned to a huge page");
	REQUIRE(curegister(h, 16 * MB), "should be able to register the start");
	REQUIRE(curegister(h + 48 * MB, 16 * MB), "should be able to register the end");
	uint8_t* const c = (uint8_t*)ccmalloc(size);
	int i;
	for (i = 0; i < device_count; i++)
	{
		const busy_t busy = _busy_new(i, 1);
		void* const a = cumalloc(i, size);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		_fill(h, size, i);
		_busy_run(busy, stream, 100);
		REQUIRE_EQ(_transfer(a, GPU(i), h, CCV_TENSOR_CPU_MEMORY, size, stream), CCV_NNC_EXEC_SUCCESS, "should copy");
		memset(h + 16 * MB, 0xff, 32 * MB); // Whoever owns what is between the two can do that.
		ccv_nnc_stream_context_wait(stream);
		cumemcpy(c, CCV_TENSOR_CPU_MEMORY, a, GPU(i), size);
		REQUIRE(_check(c, size, i), "GPU %d should have what was there when the copy returned", i);
		ccv_nnc_stream_context_free(stream);
		cufree(i, a);
		_busy_free(busy);
	}
	ccfree(c);
	cuunregister(h);
	cuunregister(h + 48 * MB);
	free(h);
	REQUIRE(!cuhostalloc((size_t)64 << 40), "should refuse to pin more than there is");
}

TEST_CASE("copy between two GPUs")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 1);
	const size_t sizes[] = { 1, 4097, 16 * MB + 1, 200 * MB + 3 };
	uint8_t* const h = (uint8_t*)ccmalloc(200 * MB + 3);
	uint8_t* const a = (uint8_t*)cumalloc(0, 200 * MB + 64);
	uint8_t* const b = (uint8_t*)cumalloc(1, 200 * MB + 64);
	uint8_t* const c = (uint8_t*)cumalloc(0, 200 * MB + 64);
	int i;
	for (i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
	{
		_fill(h, sizes[i], i);
		cumemcpy(a + 1, GPU(0), h, CCV_TENSOR_CPU_MEMORY, sizes[i]);
		cumemcpy(b + 2, GPU(1), a + 1, GPU(0), sizes[i]);
		cumemcpy(c, GPU(0), b + 2, GPU(1), sizes[i]);
		memset(h, 0, sizes[i]);
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, c, GPU(0), sizes[i]);
		REQUIRE(_check(h, sizes[i], i), "size %zu", sizes[i]);
	}
	cufree(0, a);
	cufree(1, b);
	cufree(0, c);
	ccfree(h);
}

TEST_CASE("read a file to a GPU")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t size = 40 * MB + 5;
	const off_t offset = 4099;
	uint8_t* const h = (uint8_t*)ccmalloc(size + 128);
	char path[] = "/tmp/sycl.runtime.tests.XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0, "should be able to create a file");
	unlink(path);
	_fill(h, size, 11);
	size_t written = 0;
	while (written < size)
	{
		const ssize_t ret = pwrite(fd, h + written, size - written, offset + written);
		REQUIRE(ret > 0, "should be able to write the file");
		written += ret;
	}
	int i;
	for (i = 0; i < device_count; i++)
	{
		void* const a = cumalloc(i, size + 128);
		// Tensor data on GPU is padded, therefore, the read can be a bit longer than the file.
		cufileread(fd, offset, a, size + 123);
		memset(h, 0xff, size + 128);
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, a, GPU(i), size + 123);
		REQUIRE(_check(h, size, 11), "should be the content of the file");
		int j, padding = 0;
		for (j = 0; j < 123; j++)
			padding |= h[size + j];
		REQUIRE_EQ(padding, 0, "should be zero after the end of the file");
		// More than padding is missing, in the last parts and in the ones after these.
		cufileread(fd, offset + 32 * MB, a, size);
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, a, GPU(i), size);
		size_t k;
		for (k = 0; k < size && h[k] == 0xff; k++)
			;
		REQUIRE_EQ(k, size, "should be NaN if the file is too short");
		cufree(i, a);
	}
	memset(h, 0xff, size);
	cufileread(fd, offset, h, size);
	REQUIRE(_check(h, size, 11), "should read to host memory too");
	// What is read piece by piece can end with a piece that is smaller than the padding. All of it can be missing, and some of the one before.
	const size_t end = 16 * MB + 68;
	const int missing[] = { 1, 68, 127, 128, 134, 195 };
	uint8_t* const c = (uint8_t*)ccmalloc(end);
	int j;
	for (i = -1; i < device_count; i++) // -1 is host memory.
	{
		void* const a = i >= 0 ? cumalloc(i, end) : c;
		for (j = 0; j < sizeof(missing) / sizeof(missing[0]); j++)
		{
			const size_t start = size - (end - missing[j]);
			memset(c, 0x55, end);
			cufileread(fd, offset + start, a, end);
			if (i >= 0)
				cumemcpy(c, CCV_TENSOR_CPU_MEMORY, a, GPU(i), end);
			size_t k;
			if (missing[j] < 128)
			{
				REQUIRE(memcmp(c, h + start, end - missing[j]) == 0, "should be the content of the file, without the last %d bytes on GPU %d", missing[j], i);
				for (k = end - missing[j]; k < end && c[k] == 0; k++)
					;
				REQUIRE_EQ(k, end, "should be zero after the end of the file, for %d bytes on GPU %d", missing[j], i);
			} else {
				for (k = 0; k < end && c[k] == 0xff; k++)
					;
				REQUIRE_EQ(k, end, "should be NaN if %d bytes are missing on GPU %d", missing[j], i);
			}
		}
		if (i >= 0)
			cufree(i, a);
	}
	ccfree(c);
	close(fd);
	ccfree(h);
}

#define LOAD_SIZE (64 * MB)
typedef struct {
	int device;
	int fd; // It has the same as the memory.
	const uint8_t* data;
	const uint8_t* mapped; // The same file. The kernel has to read it again and again.
	int failed;
} load_worker_t;

static void* _load_worker(void* const context)
{
	load_worker_t* const worker = (load_worker_t*)context;
	uint8_t* const h = (uint8_t*)ccmalloc(LOAD_SIZE);
	uint8_t* const a = (uint8_t*)cumalloc(worker->device, LOAD_SIZE);
	int i, j;
	for (i = 0; i < 24; i++)
	{
		const size_t offset = i * 4096;
		const size_t size = (i * 5 % 24 + 1) * MB + i * 1000;
		for (j = 0; j < 3; j++)
		{
			if (j == 0)
				cumemcpy(a, GPU(worker->device), worker->data + offset, CCV_TENSOR_CPU_MEMORY, size);
			else if (j == 1)
				cufileread(worker->fd, offset, a, size);
			else {
				posix_fadvise(worker->fd, 0, 0, POSIX_FADV_DONTNEED);
				cumemcpy(a, GPU(worker->device), worker->mapped + offset, CCV_TENSOR_CPU_MEMORY, size);
			}
			memset(h, 0, size);
			cumemcpy(h, CCV_TENSOR_CPU_MEMORY, a, GPU(worker->device), size);
			if (memcmp(h, worker->data + offset, size) != 0)
				++worker->failed;
			memset(h, 0, size); // The next one has to write all of it.
			cumemcpy(a, GPU(worker->device), h, CCV_TENSOR_CPU_MEMORY, size);
		}
	}
	cufree(worker->device, a);
	ccfree(h);
	return 0;
}

TEST_CASE("several threads load from memory and from a file at the same time")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	uint8_t* const data = (uint8_t*)ccmalloc(LOAD_SIZE);
	_fill(data, LOAD_SIZE, 5);
	char path[] = "/tmp/sycl.runtime.tests.XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0, "should be able to create a file");
	unlink(path);
	size_t written = 0;
	while (written < LOAD_SIZE)
	{
		const ssize_t ret = pwrite(fd, data + written, LOAD_SIZE - written, written);
		REQUIRE(ret > 0, "should be able to write the file");
		written += ret;
	}
	fsync(fd); // Only what is on the disk can leave the page cache.
	uint8_t* const mapped = (uint8_t*)mmap(0, LOAD_SIZE, PROT_READ, MAP_PRIVATE, fd, 0);
	REQUIRE(mapped != MAP_FAILED, "should be able to map the file");
	load_worker_t workers[6];
	pthread_t threads[6];
	int i;
	for (i = 0; i < 6; i++)
	{
		workers[i] = (load_worker_t){
			.device = i % device_count,
			.fd = fd,
			.data = data,
			.mapped = mapped
		};
		pthread_create(threads + i, 0, _load_worker, workers + i);
	}
	for (i = 0; i < 6; i++)
	{
		pthread_join(threads[i], 0);
		REQUIRE_EQ(workers[i].failed, 0, "thread %d should get what it asked for", i);
	}
	munmap(mapped, LOAD_SIZE);
	close(fd);
	ccfree(data);
}

TEST_CASE("commands on a stream are asynchronous and in order")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t size = BUSY_COUNT * sizeof(float);
	float* const h = (float*)cuhostalloc(size);
	float* const p = (float*)ccmalloc(size);
	int i, j;
	for (i = 0; i < device_count; i++)
	{
		const busy_t busy = _busy_new(i, 2.5);
		void* const c = cumalloc(i, size);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		_busy_run(busy, stream, 1); // Compile it.
		ccv_nnc_stream_context_wait(stream);
		memset(h, 0, size);
		cumemcpy(busy.b, GPU(i), h, CCV_TENSOR_CPU_MEMORY, size);
		const double start = _now();
		_busy_run(busy, stream, 200);
		REQUIRE_EQ(_transfer(c, GPU(i), busy.b, GPU(i), size, stream), CCV_NNC_EXEC_SUCCESS, "should copy on the GPU");
		REQUIRE_EQ(_transfer(h, CCV_TENSOR_CPU_MEMORY, c, GPU(i), size, stream), CCV_NNC_EXEC_SUCCESS, "should copy to the pinned memory");
		const double submitted = _now() - start;
		ccv_nnc_stream_context_wait(stream);
		const double finished = _now() - start;
		REQUIRE(submitted < finished / 2, "should not wait in between, %.1f ms to submit, %.1f ms to finish", submitted, finished);
		for (j = 0; j < BUSY_COUNT; j += 1001)
			if (h[j] != (int8_t)(j * 7) * 2.5f)
				break;
		REQUIRE(j >= BUSY_COUNT, "should be in order, %d is not", j);
		// Pageable memory on a stream, the source can be changed after this returns.
		_fill((uint8_t*)p, size, i);
		_busy_run(busy, stream, 50);
		REQUIRE_EQ(_transfer(busy.b, GPU(i), p, CCV_TENSOR_CPU_MEMORY, size, stream), CCV_NNC_EXEC_SUCCESS, "should copy from the pageable memory");
		memset(p, 0, size);
		REQUIRE_EQ(_transfer(p, CCV_TENSOR_CPU_MEMORY, busy.b, GPU(i), size, stream), CCV_NNC_EXEC_SUCCESS, "should copy to the pageable memory");
		ccv_nnc_stream_context_wait(stream);
		REQUIRE(_check((uint8_t*)p, size, i), "should be in order with pageable memory");
		// Without a stream, this has to wait for the stream, and has to be finished when it returns.
		_busy_run(busy, stream, 100);
		REQUIRE_EQ(_transfer(p, CCV_TENSOR_CPU_MEMORY, busy.b, GPU(i), size, 0), CCV_NNC_EXEC_SUCCESS, "should copy without a stream");
		for (j = 0; j < BUSY_COUNT; j += 1001)
			if (p[j] != (int8_t)(j * 7) * 2.5f)
				break;
		REQUIRE(j >= BUSY_COUNT, "should run after the stream, %d is not", j);
		ccv_nnc_stream_context_free(stream);
		cufree(i, c);
		_busy_free(busy);
	}
	ccfree(p);
	cuhostfree(h);
}

TEST_CASE("signals order streams on the same GPU and on two GPUs")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t size = BUSY_COUNT * sizeof(float);
	float* const h = (float*)cuhostalloc(size);
	int i, j, k;
	for (i = 0; i < device_count; i++)
		for (j = 0; j < device_count; j++)
		{
			const busy_t busy = _busy_new(i, -1.5);
			const busy_t other = _busy_new(j, 1);
			void* const c = cumalloc(j, size);
			ccv_nnc_stream_context_t* const stream_0 = _stream_new(i);
			ccv_nnc_stream_context_t* const stream_1 = _stream_new(j);
			ccv_nnc_stream_signal_t* const signal = _signal_new(i);
			ccv_nnc_stream_context_wait_signal(stream_1, signal); // Never emitted, this is nothing to wait for.
			for (k = 0; k < 3; k++) // A signal can be emitted again.
			{
				memset(h, 0, size);
				cumemcpy(busy.b, GPU(i), h, CCV_TENSOR_CPU_MEMORY, size);
				const double start = _now();
				_busy_run(busy, stream_0, 100);
				ccv_nnc_stream_context_emit_signal(stream_0, signal);
				ccv_nnc_stream_context_wait_signal(stream_1, signal);
				_busy_run(other, stream_1, 1);
				const double submitted = _now() - start;
				REQUIRE_EQ(_transfer(c, GPU(j), busy.b, GPU(i), size, stream_1), CCV_NNC_EXEC_SUCCESS, "should copy");
				REQUIRE_EQ(_transfer(h, CCV_TENSOR_CPU_MEMORY, c, GPU(j), size, stream_1), CCV_NNC_EXEC_SUCCESS, "should copy");
				ccv_nnc_stream_context_wait(stream_1);
				const double finished = _now() - start;
				REQUIRE(submitted < finished / 2, "should not wait for a signal on the host, %.1f ms to submit, %.1f ms to finish", submitted, finished);
				int l;
				for (l = 0; l < BUSY_COUNT; l += 1001)
					if (h[l] != (int8_t)(l * 7) * -1.5f)
						break;
				REQUIRE(l >= BUSY_COUNT, "GPU %d should wait for GPU %d, %d is not right", j, i, l);
			}
			ccv_nnc_stream_signal_free(signal);
			ccv_nnc_stream_context_free(stream_0);
			ccv_nnc_stream_context_free(stream_1);
			cufree(j, c);
			_busy_free(busy);
			_busy_free(other);
		}
	cuhostfree(h);
}

typedef struct {
	pthread_mutex_t mutex;
	pthread_cond_t cond;
	int count;
	pthread_t thread;
	double time;
	const float* check; // The memory that should be there when the callback runs.
	float expected;
	int right;
} callback_t;

static void _callback(void* const context)
{
	callback_t* const callback = (callback_t*)context;
	pthread_mutex_lock(&callback->mutex);
	++callback->count;
	callback->thread = pthread_self();
	callback->time = _now();
	if (callback->check && *callback->check == callback->expected)
		++callback->right;
	pthread_cond_broadcast(&callback->cond);
	pthread_mutex_unlock(&callback->mutex);
}

static int _callback_wait(callback_t* const callback, const int count)
{
	struct timespec timeout;
	clock_gettime(CLOCK_REALTIME, &timeout);
	timeout.tv_sec += 30;
	pthread_mutex_lock(&callback->mutex);
	int ret = 0;
	while (callback->count < count && ret == 0)
		ret = pthread_cond_timedwait(&callback->cond, &callback->mutex, &timeout);
	const int received = callback->count;
	pthread_mutex_unlock(&callback->mutex);
	return received;
}

TEST_CASE("callbacks run after the work before them, and don't wait for other streams")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t size = BUSY_COUNT * sizeof(float);
	float* const h = (float*)cuhostalloc(size);
	int i, j;
	for (i = 0; i < device_count; i++)
	{
		const busy_t busy = _busy_new(i, 3);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		ccv_nnc_stream_context_t* const other = _stream_new((i + 1) % device_count);
		callback_t callback = {
			.mutex = PTHREAD_MUTEX_INITIALIZER,
			.cond = PTHREAD_COND_INITIALIZER,
			.check = h + 1,
			.expected = 7 * 3
		};
		const busy_t other_busy = _busy_new((i + 1) % device_count, 1);
		h[1] = 0;
		_busy_run(busy, stream, 500);
		REQUIRE_EQ(_transfer(h, CCV_TENSOR_CPU_MEMORY, busy.b, GPU(i), size, stream), CCV_NNC_EXEC_SUCCESS, "should copy");
		for (j = 0; j < 20; j++)
			ccv_nnc_stream_context_add_callback(stream, _callback, &callback);
		callback_t other_callback = {
			.mutex = PTHREAD_MUTEX_INITIALIZER,
			.cond = PTHREAD_COND_INITIALIZER,
		};
		if (device_count > 1)
		{
			_busy_run(other_busy, other, 1);
			ccv_nnc_stream_context_add_callback(other, _callback, &other_callback);
			REQUIRE_EQ(_callback_wait(&other_callback, 1), 1, "should get the callback");
			REQUIRE_EQ(_callback_wait(&callback, 0), 0, "should not wait for the first stream");
		}
		REQUIRE_EQ(_callback_wait(&callback, 20), 20, "should get every callback");
		REQUIRE_EQ(callback.right, 20, "should be called after the copy");
		REQUIRE(!pthread_equal(callback.thread, pthread_self()), "should be on another thread");
		ccv_nnc_stream_context_wait(stream);
		ccv_nnc_stream_context_add_callback(stream, _callback, &callback);
		REQUIRE_EQ(_callback_wait(&callback, 21), 21, "should get the callback for an idle stream");
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_stream_context_free(other);
		_busy_free(other_busy);
		_busy_free(busy);
	}
	cuhostfree(h);
}

static co_decl_task(_await_twice, (ccv_nnc_stream_context_t* const stream, const busy_t busy, const float* const h, int* const step, int* const right), private())
{
	*CO_P(step) = 1;
	co_stream_await(CO_P(stream));
	*CO_P(step) = 2;
	if (*CO_P(h) == 7 * 0.5)
		++*CO_P(right);
	_busy_run(CO_P(busy), CO_P(stream), 100);
	co_stream_await(CO_P(stream));
	*CO_P(step) = 3;
} co_end()

TEST_CASE("a coroutine waits for a stream without blocking the thread")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t size = BUSY_COUNT * sizeof(float);
	float* const h = (float*)cuhostalloc(size);
	int i;
	for (i = 0; i < device_count; i++)
	{
		const busy_t busy = _busy_new(i, 0.5);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		volatile int step = 0;
		int right = 0;
		h[1] = 0;
		_busy_run(busy, stream, 200);
		REQUIRE_EQ(_transfer(h, CCV_TENSOR_CPU_MEMORY, busy.b, GPU(i), size, stream), CCV_NNC_EXEC_SUCCESS, "should copy");
		co_scheduler_t* const scheduler = ccv_nnc_stream_context_get_scheduler(stream);
		co_schedule(scheduler, co_new(_await_twice, (stream, busy, h + 1, (int*)&step, &right)));
		REQUIRE_EQ(step, 1, "should return at the first await");
		callback_t callback = {
			.mutex = PTHREAD_MUTEX_INITIALIZER,
			.cond = PTHREAD_COND_INITIALIZER,
		};
		// This goes through the scheduler as well.
		ccv_nnc_stream_context_add_callback(stream, _callback, &callback);
		ccv_nnc_stream_context_wait(stream);
		REQUIRE_EQ(step, 3, "should run to the end");
		REQUIRE_EQ(right, 1, "should resume after the copy");
		REQUIRE_EQ(_callback_wait(&callback, 1), 1, "should get the callback");
		ccv_nnc_stream_context_free(stream);
		_busy_free(busy);
	}
	cuhostfree(h);
}

typedef struct {
	ccv_nnc_stream_context_t* stream;
	int type;
	void* a;
	void* b;
} copy_t;

static co_decl_task(_await_many, (const copy_t* const copies, const int copy_size, const int rounds, const int id, int* const count), private(int i;))
{
	for (CO_V(i) = 0; CO_V(i) < CO_P(rounds); CO_V(i)++)
	{
		if (_transfer(CO_P(copies)[(CO_P(id) + CO_V(i)) % CO_P(copy_size)].b, CO_P(copies)[(CO_P(id) + CO_V(i)) % CO_P(copy_size)].type, CO_P(copies)[(CO_P(id) + CO_V(i)) % CO_P(copy_size)].a, CO_P(copies)[(CO_P(id) + CO_V(i)) % CO_P(copy_size)].type, 256 * 1024, CO_P(copies)[(CO_P(id) + CO_V(i)) % CO_P(copy_size)].stream) == CCV_NNC_EXEC_SUCCESS)
			++*CO_P(count);
		co_stream_await(CO_P(copies)[(CO_P(id) + CO_V(i)) % CO_P(copy_size)].stream);
	}
} co_end()

TEST_CASE("many coroutines on one scheduler wait for different streams")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	copy_t copies[8];
	int i, j;
	for (i = 0; i < 8; i++)
	{
		const int device = i % device_count;
		copies[i].stream = _stream_new(device);
		copies[i].type = GPU(device);
		copies[i].a = cumalloc(device, 256 * 1024);
		copies[i].b = cumalloc(device, 256 * 1024);
	}
	co_scheduler_t* const scheduler = ccv_nnc_stream_context_get_scheduler(copies[0].stream);
	for (i = 0; i < 50; i++)
	{
		int count = 0;
		for (j = 0; j < 8; j++)
			co_schedule(scheduler, co_new(_await_many, (copies, 8, 50, j, &count)));
		ccv_nnc_stream_context_wait(copies[0].stream);
		REQUIRE_EQ(count, 8 * 50, "every coroutine should run to the end, each step once");
	}
	for (i = 0; i < 8; i++)
	{
		const int device = i % device_count;
		ccv_nnc_stream_context_free(copies[i].stream);
		cufree(device, copies[i].a);
		cufree(device, copies[i].b);
	}
}

static int _busy_is_right(const float* const h, const float scale)
{
	int i;
	for (i = 1; i < BUSY_COUNT; i += 1001)
		if (h[i] != (int8_t)(i * 7) * scale)
			return 0;
	return 1;
}

TEST_CASE("work behind a callback or a signal is finished for cumemcpy and cufree")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const size_t size = BUSY_COUNT * sizeof(float);
	float* const h = (float*)ccmalloc(size);
	int i;
	for (i = 0; i < device_count; i++)
	{
		const int j = (i + 1) % device_count;
		const busy_t busy = _busy_new(i, 2);
		const busy_t other = _busy_new(j, 3);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		ccv_nnc_stream_context_t* const other_stream = _stream_new(j);
		ccv_nnc_stream_signal_t* const signal = _signal_new(i);
		callback_t callback = {
			.mutex = PTHREAD_MUTEX_INITIALIZER,
			.cond = PTHREAD_COND_INITIALIZER,
		};
		memset(h, 0, size);
		cumemcpy(busy.b, GPU(i), h, CCV_TENSOR_CPU_MEMORY, size);
		cumemcpy(other.b, GPU(j), h, CCV_TENSOR_CPU_MEMORY, size);
		void* const c = cumalloc(i, size);
		_busy_run((busy_t){ i, busy.a, c }, stream, 100);
		ccv_nnc_stream_context_add_callback(stream, _callback, &callback);
		_busy_run(busy, stream, 1);
		ccv_nnc_stream_context_emit_signal(stream, signal);
		ccv_nnc_stream_context_wait_signal(other_stream, signal);
		_busy_run(other, other_stream, 1);
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, other.b, GPU(j), size);
		REQUIRE(_busy_is_right(h, 3), "should wait for GPU %d, which waits for the signal from GPU %d", j, i);
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, busy.b, GPU(i), size);
		REQUIRE(_busy_is_right(h, 2), "should wait for what comes after the callback");
		REQUIRE_EQ(_callback_wait(&callback, 1), 1, "should get the callback");
		// Something else gets the memory after this. It would see the kernels that are still on the stream.
		_busy_run(busy, stream, 100);
		ccv_nnc_stream_context_add_callback(stream, _callback, &callback);
		_busy_run((busy_t){ i, busy.a, c }, stream, 1);
		cufree(i, c);
		void* const d = cumalloc(i, size);
		memset(h, 0, size);
		cumemcpy(d, GPU(i), h, CCV_TENSOR_CPU_MEMORY, size);
		ccv_nnc_stream_context_wait(stream);
		h[1] = 1;
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, d, GPU(i), size);
		REQUIRE(_busy_is_right(h, 0), "should not write to memory after it is freed");
		REQUIRE_EQ(_callback_wait(&callback, 2), 2, "should get the second callback");
		cufree(i, d);
		ccv_nnc_stream_signal_free(signal);
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_stream_context_free(other_stream);
		_busy_free(busy);
		_busy_free(other);
	}
	ccfree(h);
}

// Host tasks run on a few threads. The callbacks still need one when many streams wait for the signals behind them.
TEST_CASE("many streams wait for signals behind callbacks on the other GPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 1);
	ccv_nnc_stream_context_t* streams[12];
	ccv_nnc_stream_context_t* other_streams[12];
	ccv_nnc_stream_signal_t* signals[12];
	callback_t callback = {
		.mutex = PTHREAD_MUTEX_INITIALIZER,
		.cond = PTHREAD_COND_INITIALIZER,
	};
	const busy_t busy = _busy_new(0, 2);
	int i, j;
	for (i = 0; i < 12; i++)
		streams[i] = _stream_new(0), other_streams[i] = _stream_new(1), signals[i] = _signal_new(0);
	for (j = 0; j < 3; j++)
		for (i = 0; i < 12; i++)
		{
			_busy_run(busy, streams[i], 1);
			ccv_nnc_stream_context_add_callback(streams[i], _callback, &callback);
		}
	alarm(60); // This would never end, and every other test needs these threads.
	for (i = 0; i < 12; i++)
	{
		ccv_nnc_stream_context_emit_signal(streams[i], signals[i]);
		ccv_nnc_stream_context_wait_signal(other_streams[i], signals[i]);
	}
	for (i = 0; i < 12; i++)
		ccv_nnc_stream_context_wait(other_streams[i]);
	alarm(0);
	// Each callback has a thread of its own. It is started before the signal, but it can finish later.
	const int count = _callback_wait(&callback, 3 * 12);
	for (i = 0; i < 12; i++)
	{
		ccv_nnc_stream_context_free(streams[i]);
		ccv_nnc_stream_context_free(other_streams[i]);
		ccv_nnc_stream_signal_free(signals[i]);
	}
	_busy_free(busy);
	REQUIRE_EQ(count, 3 * 12, "should get every callback");
}

TEST_CASE("a transfer without a stream waits for the work on both GPUs")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 1);
	const size_t size = BUSY_COUNT * sizeof(float);
	float* const h = (float*)ccmalloc(size);
	float* const zero = (float*)cccalloc(1, size);
	int i;
	for (i = 0; i < 2; i++)
	{
		const int j = 1 - i;
		const busy_t busy = _busy_new(i, 2);
		const busy_t other = _busy_new(j, 3);
		void* const c = cumalloc(j, size);
		// Every run writes the same, hence, only the last one goes to where we look.
		const busy_t before = { i, busy.a, cumalloc(i, size) };
		const busy_t other_before = { j, other.a, cumalloc(j, size) };
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		ccv_nnc_stream_context_t* const other_stream = _stream_new(j);
		cumemcpy(busy.b, GPU(i), zero, CCV_TENSOR_CPU_MEMORY, size);
		_busy_run(before, stream, 100);
		_busy_run(busy, stream, 1);
		REQUIRE_EQ(_transfer(c, GPU(j), busy.b, GPU(i), size, 0), CCV_NNC_EXEC_SUCCESS, "should copy");
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, c, GPU(j), size);
		REQUIRE(_busy_is_right(h, 2), "GPU %d to %d should start after what writes to the source", i, j);
		_busy_run(other_before, other_stream, 100);
		_busy_run((busy_t){ j, other.a, c }, other_stream, 1);
		REQUIRE_EQ(_transfer(c, GPU(j), busy.b, GPU(i), size, 0), CCV_NNC_EXEC_SUCCESS, "should copy");
		ccv_nnc_stream_context_wait(other_stream);
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, c, GPU(j), size);
		REQUIRE(_busy_is_right(h, 2), "GPU %d to %d should start after what writes to the destination", i, j);
		// One tensor from each GPU in one command.
		cumemcpy(busy.b, GPU(i), zero, CCV_TENSOR_CPU_MEMORY, size);
		cumemcpy(other.b, GPU(j), zero, CCV_TENSOR_CPU_MEMORY, size);
		_busy_run(before, stream, 100);
		_busy_run(busy, stream, 1);
		_busy_run(other_before, other_stream, 300); // Still busy when the first one is done.
		_busy_run(other, other_stream, 1);
		ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, _bytes(CCV_TENSOR_CPU_MEMORY, size), 0);
		ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, _bytes(CCV_TENSOR_CPU_MEMORY, size), 0);
		ccv_nnc_tensor_t a = ccv_nnc_tensor(busy.b, _bytes(GPU(i), size), 0);
		ccv_nnc_tensor_t b = ccv_nnc_tensor(other.b, _bytes(GPU(j), size), 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(&a, &b), TENSOR_LIST(ha, hb), 0), CCV_NNC_EXEC_SUCCESS, "should copy both");
		REQUIRE(_busy_is_right(ha->data.f32, 2), "should wait for GPU %d", i);
		REQUIRE(_busy_is_right(hb->data.f32, 3), "should wait for GPU %d", j);
		ccv_nnc_tensor_free(ha);
		ccv_nnc_tensor_free(hb);
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_stream_context_free(other_stream);
		cufree(i, before.b);
		cufree(j, other_before.b);
		cufree(j, c);
		_busy_free(busy);
		_busy_free(other);
	}
	ccfree(h);
	ccfree(zero);
}

TEST_CASE("the workspace grows, is kept, and goes away with drain")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	int i;
	uint8_t* const h = (uint8_t*)ccmalloc(8 * MB);
	for (i = 0; i < device_count; i++)
	{
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		REQUIRE(!ccv_nnc_stream_context_get_workspace(stream, 0, CCV_TENSOR_GPU_MEMORY), "nothing to allocate");
		void* const a = ccv_nnc_stream_context_get_workspace(stream, 4 * MB, CCV_TENSOR_GPU_MEMORY);
		REQUIRE(a, "should have a workspace");
		REQUIRE(ccv_nnc_stream_context_get_workspace(stream, 1 * MB, CCV_TENSOR_GPU_MEMORY) == a, "should be the same if it is large enough");
		const busy_t busy = _busy_new(i, 1);
		void* const large = ccv_nnc_stream_context_get_workspace(stream, BUSY_COUNT * sizeof(float), CCV_TENSOR_GPU_MEMORY);
		REQUIRE(large, "should grow");
		// Grow it again while a kernel writes to it.
		const busy_t to_workspace = { i, busy.a, large };
		_busy_run(to_workspace, stream, 50);
		uint8_t* const b = (uint8_t*)ccv_nnc_stream_context_get_workspace(stream, BUSY_COUNT * sizeof(float) + 8 * MB, CCV_TENSOR_GPU_MEMORY);
		REQUIRE(b, "should grow again");
		_fill(h, 8 * MB, i);
		cumemcpy(b + BUSY_COUNT * sizeof(float), GPU(i), h, CCV_TENSOR_CPU_MEMORY, 8 * MB);
		memset(h, 0, 8 * MB);
		cumemcpy(h, CCV_TENSOR_CPU_MEMORY, b + BUSY_COUNT * sizeof(float), GPU(i), 8 * MB);
		REQUIRE(_check(h, 8 * MB, i), "should be usable to the end");
		uint8_t* const c = (uint8_t*)ccv_nnc_stream_context_get_workspace(stream, 1 * MB, CCV_TENSOR_CPU_MEMORY);
		REQUIRE(c, "should have a workspace on CPU");
		memset(c, 1, 1 * MB);
		ccv_nnc_stream_context_drain(stream);
		REQUIRE(ccv_nnc_stream_context_get_workspace(stream, 1 * MB, CCV_TENSOR_GPU_MEMORY), "should have a workspace after drain");
		ccv_nnc_stream_context_free(stream);
		_busy_free(busy);
		cudevice(i);
		void* const d = ccv_nnc_stream_context_get_workspace(0, 4 * MB, CCV_TENSOR_GPU_MEMORY);
		REQUIRE(d, "should have a workspace without a stream");
		REQUIRE(ccv_nnc_stream_context_get_workspace(0, 4 * MB, CCV_TENSOR_GPU_MEMORY) == d, "should be the same");
		ccv_nnc_stream_context_drain(0);
	}
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_CPU);
	REQUIRE(stream, "should have a stream on CPU");
	uint8_t* const c = (uint8_t*)ccv_nnc_stream_context_get_workspace(stream, 1 * MB, CCV_TENSOR_CPU_MEMORY);
	REQUIRE(c, "should have a workspace for a stream on CPU");
	memset(c, 1, 1 * MB);
	ccv_nnc_stream_context_drain(stream);
	ccv_nnc_stream_context_free(stream);
	ccfree(h);
}

TEST_CASE("memory pressure frees the workspace of a stream")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	int i, j;
	for (i = 0; i < device_count; i++)
	{
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		REQUIRE(ccv_nnc_stream_context_get_workspace(stream, 2048 * MB, CCV_TENSOR_GPU_MEMORY), "should have a workspace");
		pressure_t none = {};
		const int id = curegmp(i, _pressure, &none);
		void* blocks[256];
		int count = 0;
		do {
			blocks[count] = cumalloc(i, 1024 * MB);
			++count;
		} while (count < 256 && none.called == 0);
		REQUIRE_EQ(none.called, 1, "should run out of memory");
		REQUIRE(blocks[count - 1], "should get the memory of the workspace");
		cuunregmp(id);
		for (j = 0; j < count; j++)
			cufree(i, blocks[j]);
		REQUIRE(ccv_nnc_stream_context_get_workspace(stream, 4 * MB, CCV_TENSOR_GPU_MEMORY), "should have a new workspace");
		ccv_nnc_stream_context_free(stream);
	}
}

typedef struct {
	int device;
	volatile int stop;
	int failed;
	volatile int count;
	volatile int finished;
} worker_t;

// What a dynamic graph does.
static void* _xpu_worker(void* const context)
{
	worker_t* const worker = (worker_t*)context;
	const int device = worker->device;
	ccv_nnc_stream_context_t* const stream = _stream_new(device);
	ccv_nnc_xpu_alloc_t xpu_alloc = {
		.mp_hdr = -1,
		.freed = kh_init(dy_str),
		.allocd = kh_init(dy_alloc)
	};
	pthread_mutex_init(&xpu_alloc.mutex, 0);
	uint8_t* const h = (uint8_t*)ccmalloc(MB);
	uint64_t seed = device * 1000000;
	while (!worker->stop)
	{
		void* ptrs[8];
		int i;
		for (i = 0; i < 8; i++)
		{
			ptrs[i] = ccv_nnc_xpu_alloc(&xpu_alloc, device, stream, (i % 3 + 1) * MB);
			if (!ptrs[i])
				++worker->failed;
			_fill(h, MB, seed + i);
			if (_transfer(ptrs[i], GPU(device), h, CCV_TENSOR_CPU_MEMORY, MB, stream) != CCV_NNC_EXEC_SUCCESS)
				++worker->failed;
		}
		for (i = 0; i < 8; i++)
		{
			if (_transfer(h, CCV_TENSOR_CPU_MEMORY, ptrs[i], GPU(device), MB, stream) != CCV_NNC_EXEC_SUCCESS || !_check(h, MB, seed + i))
				++worker->failed;
			ccv_nnc_xpu_free(&xpu_alloc, ptrs[i]);
		}
		seed += 8;
		++worker->count;
	}
	ccfree(h);
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_xpu_alloc_destroy(&xpu_alloc);
	return 0;
}

TEST_CASE("memory pressure from one thread while others allocate, copy and free")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	worker_t workers[4] = {};
	pthread_t threads[4];
	int i;
	for (i = 0; i < 4; i++)
	{
		workers[i].device = i % device_count;
		pthread_create(threads + i, 0, _xpu_worker, workers + i);
	}
	// More than there is, therefore, it calls every handler.
	for (i = 0; i < 10; i++)
	{
		REQUIRE(!cumalloc(i % device_count, 1024 * 1024 * MB), "should not have a terabyte");
		usleep(20000);
	}
	for (i = 0; i < 4; i++)
		workers[i].stop = 1;
	for (i = 0; i < 4; i++)
	{
		pthread_join(threads[i], 0);
		REQUIRE_EQ(workers[i].failed, 0, "thread %d should not see the others", i);
		REQUIRE(workers[i].count > 0, "thread %d should make progress", i);
	}
}

static void* _null_stream_worker(void* const context)
{
	worker_t* const worker = (worker_t*)context;
	const int device = worker->device;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, _bytes(CCV_TENSOR_CPU_MEMORY, 3 * MB), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, _bytes(GPU(device), 3 * MB), 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, _bytes(GPU(device), 3 * MB), 0);
	ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new(0, _bytes(CCV_TENSOR_CPU_MEMORY, 3 * MB), 0);
	int i;
	for (i = 0; i < 5; i++)
	{
		_fill(a->data.u8, 3 * MB, (uint64_t)(intptr_t)worker + i);
		int status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0);
		status |= ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b), TENSOR_LIST(c), 0);
		status |= ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(c), TENSOR_LIST(d), 0);
		if (status != CCV_NNC_EXEC_SUCCESS || !_check(d->data.u8, 3 * MB, (uint64_t)(intptr_t)worker + i))
			++worker->failed;
		if (!ccv_nnc_stream_context_get_workspace(0, 256 * MB, CCV_TENSOR_GPU_MEMORY)) // Leave this for the end of the thread.
			++worker->failed;
	}
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(d);
	return 0;
}

TEST_CASE("many short threads without a stream don't accumulate memory")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	int i, j;
	for (i = 0; i < 20; i++)
	{
		worker_t workers[8] = {};
		pthread_t threads[8];
		for (j = 0; j < 8; j++)
		{
			workers[j].device = j % device_count;
			pthread_create(threads + j, 0, _null_stream_worker, workers + j);
		}
		for (j = 0; j < 8; j++)
		{
			pthread_join(threads[j], 0);
			REQUIRE_EQ(workers[j].failed, 0, "thread %d should not see the others", j);
		}
	}
	for (i = 0; i < device_count; i++)
	{
		void* const ptr = cumalloc(i, 14 * 1024 * MB);
		REQUIRE(ptr, "the threads should not leave anything behind");
		cufree(i, ptr);
	}
}

// Streams with a callback, and with a signal from another stream, that go away right after.
static void* _stream_worker(void* const context)
{
	worker_t* const worker = (worker_t*)context;
	const int device = worker->device;
	const int other_device = (device + 1) % ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	uint8_t* const a = (uint8_t*)cumalloc(device, 8192);
	uint8_t* const b = (uint8_t*)cumalloc(other_device, 8192);
	callback_t callback = {
		.mutex = PTHREAD_MUTEX_INITIALIZER,
		.cond = PTHREAD_COND_INITIALIZER,
	};
	while (!worker->stop)
	{
		ccv_nnc_stream_context_t* const stream = _stream_new(device);
		ccv_nnc_stream_context_t* const other_stream = _stream_new(other_device);
		ccv_nnc_stream_signal_t* const signal = _signal_new(device);
		if (_transfer(a + 4096, GPU(device), a, GPU(device), 4096, stream) != CCV_NNC_EXEC_SUCCESS)
			++worker->failed;
		ccv_nnc_stream_context_add_callback(stream, _callback, &callback);
		ccv_nnc_stream_context_emit_signal(stream, signal);
		ccv_nnc_stream_context_wait_signal(other_stream, signal);
		if (_transfer(b + 4096, GPU(other_device), b, GPU(other_device), 4096, other_stream) != CCV_NNC_EXEC_SUCCESS)
			++worker->failed;
		ccv_nnc_stream_signal_free(signal);
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_stream_context_free(other_stream);
		++worker->count;
	}
	if (_callback_wait(&callback, worker->count) != worker->count)
		++worker->failed;
	cufree(device, a);
	cufree(other_device, b);
	worker->finished = 1;
	return 0;
}

// Everything that waits for the whole GPU.
static void* _free_worker(void* const context)
{
	worker_t* const worker = (worker_t*)context;
	const int device = worker->device;
	uint8_t* const h = (uint8_t*)ccmalloc(4096);
	while (!worker->stop)
	{
		void* const ptr = cumalloc(device, 4096);
		_fill(h, 4096, worker->count);
		cumemcpy(ptr, GPU(device), h, CCV_TENSOR_CPU_MEMORY, 4096);
		memset(h, 0, 4096);
		if (_transfer(h, CCV_TENSOR_CPU_MEMORY, ptr, GPU(device), 4096, 0) != CCV_NNC_EXEC_SUCCESS || !_check(h, 4096, worker->count))
			++worker->failed;
		cufree(device, ptr);
		++worker->count;
	}
	ccfree(h);
	worker->finished = 1;
	return 0;
}

TEST_CASE("streams with callbacks and signals go away while other threads wait for the GPU")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	worker_t workers[6] = {};
	pthread_t threads[6];
	int i;
	for (i = 0; i < 6; i++)
	{
		workers[i].device = i % device_count;
		pthread_create(threads + i, 0, i < 2 ? _stream_worker : _free_worker, workers + i);
	}
	const double start = _now();
	double last_progress = start;
	int64_t last_count = -1;
	for (;;)
	{
		usleep(20000);
		int64_t count = 0;
		int finished = 0;
		const double now = _now();
		for (i = 0; i < 6; i++)
		{
			count += workers[i].count;
			finished += workers[i].finished;
			if (now - start > 10000)
				workers[i].stop = 1;
		}
		if (finished == 6)
			break;
		if (count != last_count)
			last_count = count, last_progress = now;
		if (now - last_progress > 20000)
		{
			// These threads never end, and they hold locks that all the other tests need.
			fprintf(stderr, "deadlock after %.1f seconds\n", (last_progress - start) / 1000);
			abort();
		}
	}
	for (i = 0; i < 6; i++)
	{
		pthread_join(threads[i], 0);
		REQUIRE_EQ(workers[i].failed, 0, "thread %d should not see the others", i);
		REQUIRE(workers[i].count > 0, "thread %d should make progress", i);
	}
}

// Returns how many lines there are with this text.
static int _count_lines(const int fd, const char* const text)
{
	char* const content = (char*)cccalloc(1, 65536);
	if (pread(fd, content, 65535, 0) < 0)
		content[0] = 0;
	int count = 0;
	const char* p = content;
	while ((p = strstr(p, text)))
		++count, ++p;
	ccfree(content);
	return count;
}

TEST_CASE("a command that fails on GPU is reported once for each combination of data types")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	char path[] = "/tmp/sycl.runtime.tests.XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0, "should be able to create a file");
	unlink(path);
	fflush(stderr);
	const int saved = dup(2);
	dup2(fd, 2);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NCHW(000, 32F, 1, 1, 4, 4), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NCHW(000, 32F, 1, 1, 4, 3), 0);
	ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, GPU_TENSOR_NCHW(000, 16F, 1, 1, 4, 4), 0);
	ccv_nnc_tensor_t* const d = ccv_nnc_tensor_new(0, GPU_TENSOR_NCHW(000, 16F, 1, 1, 4, 3), 0);
	int i, invalid = 0, no_kernel = 0;
	for (i = 0; i < 3; i++)
	{
		// The sizes don't match.
		invalid += ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0) == CCV_NNC_EXEC_INVALID;
		invalid += ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(c), TENSOR_LIST(d), 0) == CCV_NNC_EXEC_INVALID;
		// This is only on CPU and CUDA.
		const ccv_nnc_cmd_t cmd = ccv_nnc_cmd_autotune(CMD_COMPRESSION_LSSC_FORWARD(), 0, ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0);
		no_kernel += ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(b), 0) == CCV_NNC_EXEC_NO_KERNEL;
	}
	fflush(stderr);
	dup2(saved, 2);
	close(saved);
	REQUIRE_EQ(invalid, 6, "should fail");
	REQUIRE_EQ(no_kernel, 3, "should not have a kernel");
	REQUIRE_EQ(_count_lines(fd, "CCV_NNC_DATA_TRANSFER_FORWARD on CCV_NNC_BACKEND_GPU_SYCL returned -1"), 2, "should have one line per data type");
	REQUIRE_EQ(_count_lines(fd, "CCV_NNC_COMPRESSION_LSSC_FORWARD has no backend"), 1, "should have one line");
	REQUIRE_EQ(_count_lines(fd, "\n"), 3, "should have nothing else");
	close(fd);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(c);
	ccv_nnc_tensor_free(d);
}

TEST_CASE("device permutation maps the device ids")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 1);
	// Two of these don't fit on one GPU, this tells which one is used.
	const size_t size = 14 * 1024 * MB;
	void* const a = cumalloc(0, size);
	REQUIRE(a, "should fit");
	const int swapped[] = { 1, 0 };
	ccv_nnc_set_device_permutation(CCV_STREAM_CONTEXT_GPU, swapped, 2);
	void* const b = cumalloc(0, size);
	REQUIRE(b, "should be the other GPU");
	cufree(0, b);
	uint8_t h[1000];
	_fill(h, 1000, 5);
	void* const c = cumalloc(1, 1000);
	void* const d = cumalloc(0, 1000);
	ccv_nnc_stream_context_t* const stream = _stream_new(1);
	REQUIRE_EQ(_transfer(c, GPU(1), h, CCV_TENSOR_CPU_MEMORY, 1000, stream), CCV_NNC_EXEC_SUCCESS, "should copy to the mapped GPU");
	REQUIRE_EQ(_transfer(d, GPU(0), c, GPU(1), 1000, stream), CCV_NNC_EXEC_SUCCESS, "should copy between the mapped GPUs");
	memset(h, 0, 1000);
	REQUIRE_EQ(_transfer(h, CCV_TENSOR_CPU_MEMORY, d, GPU(0), 1000, 0), CCV_NNC_EXEC_SUCCESS, "should copy from the mapped GPU");
	REQUIRE(_check(h, 1000, 5), "should be the same data");
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_set_device_permutation(CCV_STREAM_CONTEXT_GPU, 0, 0);
	cufree(0, a);
	// The ids changed since these were allocated.
	cufree(1, c);
	cufree(0, d);
	void* const e = cumalloc(0, size);
	REQUIRE(e, "should fit again");
	cufree(0, e);
}

static size_t _random_count(dsfmt_t* const dsfmt, const size_t max)
{
	return (size_t)(dsfmt_genrand_close_open(dsfmt) * max) + 1;
}

static const int _datatypes[] = { CCV_16F, CCV_32F, CCV_16BF, CCV_64F };

TEST_CASE("depalettize is the same as on CPU")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const int block_sizes[] = { 128, 1280, 8 };
	const size_t capacity = 2 * MB;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 10);
	uint8_t* const h = (uint8_t*)ccmalloc(capacity * 8 * 4);
	uint8_t* const c = (uint8_t*)ccmalloc(capacity * 8 + 64);
	uint8_t* const g = (uint8_t*)ccmalloc(capacity * 8 + 64);
	int i, j, k, qbits, round;
	for (i = 0; i < device_count; i++)
		for (qbits = 4; qbits <= 8; qbits++)
			for (j = 0; j < 4; j++)
				for (k = 0; k < 3; k++)
					for (round = 0; round < 4; round++)
					{
						const int size = CCV_GET_DATA_TYPE_SIZE(_datatypes[j]);
						const int number_in_blocks = block_sizes[k];
						if (number_in_blocks == 8 && qbits > 5)
							continue;
						// Every remainder that can be at the end of the last block.
						const size_t count = round == 0 ? 1 : (round == 1 ? 1280 : _random_count(&dsfmt, 60000));
						const size_t block_count = (count + number_in_blocks - 1) / number_in_blocks;
						// There is a palette per block, and each value in it is a different random number.
						const size_t input_length = block_count * (((size_t)size << qbits) + number_in_blocks * qbits / 8);
						_fill(h, input_length, qbits * 1000 + j * 100 + round);
						memset(c, 0xcd, count * size + 64);
						memset(g, 0xcd, count * size + 64);
						ccv_nnc_depalettize(h, _datatypes[j], CCV_TENSOR_CPU_MEMORY, input_length, qbits, number_in_blocks, c, count);
						void* const a = cumalloc(i, input_length);
						void* const b = cumalloc(i, count * size + 64);
						cumemcpy(a, GPU(i), h, CCV_TENSOR_CPU_MEMORY, input_length);
						cumemcpy(b, GPU(i), g, CCV_TENSOR_CPU_MEMORY, count * size + 64);
						ccv_nnc_compat_depalettize(a, _datatypes[j], input_length, qbits, number_in_blocks, b, count, 0);
						cumemcpy(g, CCV_TENSOR_CPU_MEMORY, b, GPU(i), count * size + 64);
						REQUIRE(memcmp(c, g, count * size + 64) == 0, "GPU %d, %d bits, data type %x, block %d, %zu values", i, qbits, _datatypes[j], number_in_blocks, count);
						cufree(i, a);
						cufree(i, b);
					}
	ccfree(h);
	ccfree(c);
	ccfree(g);
}

static double _value(const void* const data, const int datatype, const size_t i)
{
	float f;
	switch (datatype)
	{
		case CCV_16F:
			ccv_half_precision_to_float((const uint16_t*)data + i, &f, 1);
			return f;
		case CCV_16BF:
			ccv_bfloat_to_float((const uint16_t*)data + i, &f, 1);
			return f;
		case CCV_32F:
			return ((const float*)data)[i];
		case CCV_64F:
			return ((const double*)data)[i];
	}
	return NAN;
}

static void _set_value(void* const data, const int datatype, const size_t i, const float f)
{
	switch (datatype)
	{
		case CCV_16F:
			ccv_float_to_half_precision(&f, (uint16_t*)data + i, 1);
			break;
		case CCV_16BF:
			ccv_float_to_bfloat(&f, (uint16_t*)data + i, 1);
			break;
		case CCV_32F:
			((float*)data)[i] = f;
			break;
		case CCV_64F:
			((double*)data)[i] = f + f * 1e-9;
			break;
	}
}

// The CPU decoder truncates to 16-bit, the GPU decoder rounds to the nearest. Therefore, 32-bit and 64-bit have to be the same, and
// 16-bit has to be the nearest value to the exact product, and no more than one step from the CPU decoder.
static size_t _find_mismatch(const void* const c, const void* const g, const double* const exact, const int datatype, const size_t count)
{
	size_t i;
	if (datatype == CCV_32F || datatype == CCV_64F)
	{
		const size_t size = CCV_GET_DATA_TYPE_SIZE(datatype);
		for (i = 0; i < count; i++)
			if (memcmp((const uint8_t*)c + i * size, (const uint8_t*)g + i * size, size) != 0)
				return i;
		return count;
	}
	for (i = 0; i < count; i++)
	{
		const uint16_t bits = ((const uint16_t*)g)[i];
		const int cpu_bits = ((const uint16_t*)c)[i];
		if (((bits & 0x7fff) || (cpu_bits & 0x7fff)) && abs((int)bits - cpu_bits) > 1)
			return i;
		const double error = fabs(_value(g, datatype, i) - exact[i]);
		const uint16_t up = bits + 1;
		const uint16_t down = bits - 1;
		if (error > fabs(_value(&up, datatype, 0) - exact[i]) || ((bits & 0x7fff) && error > fabs(_value(&down, datatype, 0) - exact[i])))
			return i;
	}
	return count;
}

TEST_CASE("dequantize row-wise int8 is the same as on CPU")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const int shapes[][2] = { { 1, 1 }, { 1, 4 }, { 3, 7 }, { 77, 64 }, { 320, 1280 }, { 5, 4099 }, { 1025, 6 } };
	const size_t capacity = 320 * 1280;
	uint8_t* const h = (uint8_t*)ccmalloc(capacity + 128 + 1025 * 8);
	uint8_t* const c = (uint8_t*)ccmalloc(capacity * 8);
	uint8_t* const g = (uint8_t*)ccmalloc(capacity * 8);
	double* const exact = (double*)ccmalloc(sizeof(double) * capacity);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 11);
	int i, j, k, x;
	for (i = 0; i < device_count; i++)
		for (j = 0; j < 4; j++)
			for (k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++)
			{
				const int datatype = _datatypes[j];
				const int row_count = shapes[k][0];
				const int row_length = shapes[k][1];
				const size_t count = (size_t)row_count * row_length;
				const size_t scale_offset = (count + 127) & ~(size_t)127;
				const size_t input_length = scale_offset + row_count * CCV_GET_DATA_TYPE_SIZE(datatype);
				memset(h, 0, input_length);
				for (x = 0; x < count; x++)
					h[x] = (uint8_t)(int8_t)(x < 256 ? x - 128 : dsfmt_genrand_uint32(&dsfmt));
				for (x = 0; x < row_count; x++)
					_set_value(h + scale_offset, datatype, x, (dsfmt_genrand_open_close(&dsfmt) - 0.3) * 0.02);
				for (x = 0; x < count; x++)
					exact[x] = (int8_t)h[x] * _value(h + scale_offset, datatype, x / row_length);
				ccv_nnc_dequantize_8i_rowwise(h, datatype, CCV_TENSOR_CPU_MEMORY, input_length, row_length, c, count);
				const size_t output_size = count * CCV_GET_DATA_TYPE_SIZE(datatype);
				void* const a = cumalloc(i, input_length);
				void* const b = cumalloc(i, output_size);
				cumemcpy(a, GPU(i), h, CCV_TENSOR_CPU_MEMORY, input_length);
				ccv_nnc_compat_dequantize_8i_rowwise(a, datatype, input_length, row_length, b, count, 0);
				cumemcpy(g, CCV_TENSOR_CPU_MEMORY, b, GPU(i), output_size);
				const size_t mismatch = _find_mismatch(c, g, exact, datatype, count);
				REQUIRE(mismatch == count, "GPU %d, data type %x, %d x %d, %zu is %g on GPU, %g on CPU", i, datatype, row_count, row_length, mismatch, _value(g, datatype, mismatch), _value(c, datatype, mismatch));
				cufree(i, a);
				cufree(i, b);
			}
	ccfree(h);
	ccfree(c);
	ccfree(g);
	ccfree(exact);
}

TEST_CASE("dequantize more values than an int can count")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	// An odd row length takes one work-item per value.
	const int row_length = 65537;
	const int row_count = 32800;
	const size_t count = (size_t)row_count * row_length;
	REQUIRE(count > INT_MAX, "should be too much for an int");
	const size_t scale_offset = (count + 127) & ~(size_t)127;
	const size_t input_length = scale_offset + row_count * sizeof(uint16_t);
	int8_t* const h = (int8_t*)ccmalloc(input_length);
	_fill((uint8_t*)h, scale_offset, 21);
	size_t i;
	int device;
	for (device = 0; device < row_count; device++)
		_set_value(h + scale_offset, CCV_16F, device, 1 + device % 7);
	float expected[128], actual[128];
	uint16_t half[128];
	for (device = 0; device < device_count; device++)
	{
		void* const a = cumalloc(device, input_length);
		uint16_t* const b = (uint16_t*)cumalloc(device, count * sizeof(uint16_t));
		REQUIRE(a && b, "should fit");
		cumemcpy(a, GPU(device), h, CCV_TENSOR_CPU_MEMORY, input_length);
		ccv_nnc_compat_dequantize_8i_rowwise(a, CCV_16F, input_length, row_length, b, count, 0);
		int k;
		for (i = 0; i < count; i += count / 200)
		{
			const size_t offset = ccv_min(i, count - 128);
			cumemcpy(half, CCV_TENSOR_CPU_MEMORY, b + offset, GPU(device), sizeof(half));
			ccv_half_precision_to_float(half, actual, 128);
			for (k = 0; k < 128; k++)
				expected[k] = h[offset + k] * (int)(1 + (offset + k) / row_length % 7);
			REQUIRE_ARRAY_EQ(float, expected, actual, 128, "should be the same from %zu", offset);
		}
		cufree(device, a);
		cufree(device, b);
	}
	ccfree(h);
}

TEST_CASE("dequantize packed row-wise int8 is the same as on CPU")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_Q3_K, CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K };
	const int shapes[][2] = { { 1, 8 }, { 3, 40 }, { 77, 64 }, { 320, 1280 }, { 5, 4096 + 8 } };
	const size_t capacity = 320 * 1280;
	uint8_t* const h = (uint8_t*)ccmalloc(capacity * 2);
	uint8_t* const c = (uint8_t*)ccmalloc(capacity * 8);
	uint8_t* const g = (uint8_t*)ccmalloc(capacity * 8);
	float* const values = (float*)ccmalloc(sizeof(float) * capacity);
	double* const exact = (double*)ccmalloc(sizeof(double) * capacity);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 12);
	int i, j, k, l, x;
	for (i = 0; i < device_count; i++)
		for (l = 0; l < sizeof(formats) / sizeof(formats[0]); l++)
			for (j = 0; j < 4; j++)
				for (k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++)
				{
					const int format = formats[l];
					const int datatype = _datatypes[j];
					const int row_count = shapes[k][0];
					const int row_length = shapes[k][1];
					const size_t count = (size_t)row_count * row_length;
					const size_t input_length = ccv_nnc_8i_rowwise_x_data_size(format, datatype, count, row_length);
					const size_t scale_offset = input_length - row_count * CCV_GET_DATA_TYPE_SIZE(datatype);
					// Every bit pattern, whether an encoder would write it or not.
					_fill(h, input_length, l * 100 + j * 10 + k);
					for (x = 0; x < row_count; x++)
						_set_value(h + scale_offset, CCV_32F, x, 1);
					ccv_nnc_dequantize_8i_rowwise_x(h, CCV_32F, CCV_TENSOR_CPU_MEMORY, scale_offset + row_count * sizeof(float), row_length, format, values, count);
					for (x = 0; x < row_count; x++)
						_set_value(h + scale_offset, datatype, x, (dsfmt_genrand_open_close(&dsfmt) - 0.3) * 0.02);
					for (x = 0; x < count; x++)
						exact[x] = values[x] * _value(h + scale_offset, datatype, x / row_length);
					ccv_nnc_dequantize_8i_rowwise_x(h, datatype, CCV_TENSOR_CPU_MEMORY, input_length, row_length, format, c, count);
					const size_t output_size = ccv_max(count * CCV_GET_DATA_TYPE_SIZE(datatype), ((count + 127) & ~(size_t)127) + row_count * CCV_GET_DATA_TYPE_SIZE(datatype));
					void* const a = cumalloc(i, input_length);
					void* const b = cumalloc(i, output_size);
					cumemcpy(a, GPU(i), h, CCV_TENSOR_CPU_MEMORY, input_length);
					ccv_nnc_compat_dequantize_8i_rowwise_x_fp(a, datatype, input_length, row_length, format, b, count, 0);
					cumemcpy(g, CCV_TENSOR_CPU_MEMORY, b, GPU(i), count * CCV_GET_DATA_TYPE_SIZE(datatype));
					const size_t mismatch = _find_mismatch(c, g, exact, datatype, count);
					REQUIRE(mismatch == count, "GPU %d, format %d, data type %x, %d x %d, %zu is %g on GPU, %g on CPU", i, format, datatype, row_count, row_length, mismatch, _value(g, datatype, mismatch), _value(c, datatype, mismatch));
					// To row-wise int8, which keeps the scales.
					ccv_nnc_compat_dequantize_8i_rowwise_x(a, datatype, input_length, row_length, format, b, count, 0);
					cumemcpy(g, CCV_TENSOR_CPU_MEMORY, b, GPU(i), ((count + 127) & ~(size_t)127) + row_count * CCV_GET_DATA_TYPE_SIZE(datatype));
					for (x = 0; x < count; x++)
						if ((int8_t)g[x] != (int8_t)(int)values[x])
							break;
					REQUIRE_EQ(x, count, "GPU %d, format %d, should have the same int8", i, format);
					REQUIRE(memcmp(g + ((count + 127) & ~(size_t)127), h + scale_offset, row_count * CCV_GET_DATA_TYPE_SIZE(datatype)) == 0, "should have the same scales");
					cufree(i, a);
					cufree(i, b);
				}
	ccfree(h);
	ccfree(c);
	ccfree(g);
	ccfree(values);
	ccfree(exact);
}

TEST_CASE("decode a quantized tensor by its parameters on a stream")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const int rows = 640, cols = 1280;
	const size_t count = rows * cols;
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	uint16_t* const halves = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
	uint16_t* const c = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
	uint16_t* const g = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
	uint8_t* const h = (uint8_t*)ccmalloc(sizeof(float) * count * 2);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 13);
	size_t i;
	for (i = 0; i < count; i++)
		values[i] = (dsfmt_genrand_close_open(&dsfmt) + dsfmt_genrand_close_open(&dsfmt) - 1) * 0.1;
	ccv_float_to_half_precision(values, halves, count);
	int device, j;
	for (device = 0; device < device_count; device++)
	{
		ccv_nnc_stream_context_t* const stream = _stream_new(device);
		for (j = 0; j < 4; j++)
		{
			ccv_nnc_tensor_param_t params = GPU_TENSOR_NHWC(000, 16F, rows, cols);
			CCV_TENSOR_SET_DEVICE_ID(params.type, device);
			size_t length;
			if (j < 2)
			{
				const int qbits = j == 0 ? 8 : 6;
				params.datatype = CCV_QX | (qbits << 8) | (CCV_16F >> 12);
				params.reserved = 1280;
				length = ccv_nnc_palettize(halves, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, qbits, 1280, h, sizeof(float) * count * 2);
				ccv_nnc_depalettize(h, CCV_16F, CCV_TENSOR_CPU_MEMORY, length, qbits, 1280, c, count);
			} else if (j == 2) {
				params.datatype = CCV_QX | CCV_NNC_QX_8I_ROWWISE | (CCV_16F >> 12);
				params.reserved = 0;
				length = ccv_nnc_quantize_8i_rowwise(halves, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, 0, 0, h, sizeof(float) * count * 2);
				ccv_nnc_dequantize_8i_rowwise(h, CCV_16F, CCV_TENSOR_CPU_MEMORY, length, cols, c, count);
			} else {
				params.datatype = CCV_QX | CCV_NNC_QX_8I_ROWWISE_X | (CCV_16F >> 12);
				params.reserved = CCV_NNC_QX_8I_ROWWISE_Q6_K;
				length = ccv_nnc_quantize_8i_rowwise_x(halves, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, CCV_NNC_QX_8I_ROWWISE_Q6_K, 0, 0, 0, 0, h, sizeof(float) * count * 2);
				ccv_nnc_dequantize_8i_rowwise_x(h, CCV_16F, CCV_TENSOR_CPU_MEMORY, length, cols, CCV_NNC_QX_8I_ROWWISE_Q6_K, c, count);
			}
			REQUIRE_EQ(length, ccv_nnc_tensor_data_size_without_padding(params), "should be the size of the tensor");
			REQUIRE_EQ(ccv_nnc_compat_qx_dense_data_size(params), count * sizeof(uint16_t), "should be the size of the dense tensor");
			ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_param_t host_params = params;
			host_params.type = CCV_TENSOR_CPU_MEMORY;
			ccv_nnc_tensor_t host = ccv_nnc_tensor(h, host_params, 0);
			ccv_nnc_tensor_t* const ha = &host;
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(a), stream), CCV_NNC_EXEC_SUCCESS, "should copy a quantized tensor");
			void* const b = cumalloc(device, count * sizeof(uint16_t));
			ccv_nnc_compat_decode_qx(a->data.u8, params, b, stream);
			REQUIRE_EQ(_transfer(g, CCV_TENSOR_CPU_MEMORY, b, GPU(device), count * sizeof(uint16_t), stream), CCV_NNC_EXEC_SUCCESS, "should copy");
			ccv_nnc_stream_context_wait(stream);
			for (i = 0; i < count; i++)
				if (j < 2 ? c[i] != g[i] : (abs((int)c[i] - (int)g[i]) > 1 && ((c[i] | g[i]) & 0x7fff)))
					break;
			REQUIRE_EQ(i, count, "should be the same as on CPU for %d", j);
			cufree(device, b);
			ccv_nnc_tensor_free(a);
		}
		ccv_nnc_stream_context_free(stream);
	}
	ccfree(values);
	ccfree(halves);
	ccfree(c);
	ccfree(g);
	ccfree(h);
}

// MARK - Weights that are kept

// What commands prepared of the weights is kept (see "Weight Cache" in ccv_nnc_compat_sycl.cpp), as long as nobody else needs the memory.
void ccv_nnc_sycl_weight_cache_info(const int device_id, size_t* const size, size_t* const hit_count, size_t* const new_count);
void ccv_nnc_sycl_weight_cache_set_eager(const int is_eager);

enum {
	KEPT_COUNT = 16, // 28 MiB each.
	KEPT_CHANNELS = 1280
};

typedef struct {
	ccv_nnc_tensor_t* a;
	ccv_nnc_tensor_t* w[KEPT_COUNT];
	ccv_nnc_tensor_t* expected[KEPT_COUNT];
	int device;
	int rounds;
	volatile int started;
	int failed;
	int wrong;
} kept_t;

// Uses each of the weights once, and counts the results that are not as expected. The first time, this takes them as expected.
static void _kept_run(kept_t* const kept, ccv_nnc_stream_context_t* const stream)
{
	ccv_nnc_tensor_t* b[KEPT_COUNT];
	int i;
	for (i = 0; i < KEPT_COUNT; i++)
	{
		b[i] = ccv_nnc_tensor_new(0, kept->a->info, 0);
		kept->failed += ccv_nnc_cmd_exec(CMD_CONVOLUTION_FORWARD(1, KEPT_CHANNELS, 3, 3, KEPT_CHANNELS), HINT((1, 1), (1, 1)), 0, TENSOR_LIST(kept->a, kept->w[i]), TENSOR_LIST(b[i]), stream) != CCV_NNC_EXEC_SUCCESS;
	}
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_tensor_param_t params = kept->a->info;
	params.type = CCV_TENSOR_CPU_MEMORY;
	for (i = 0; i < KEPT_COUNT; i++)
	{
		ccv_nnc_tensor_t* const h = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b[i]), TENSOR_LIST(h), 0);
		ccv_nnc_tensor_free(b[i]);
		if (kept->expected[i])
		{
			kept->wrong += memcmp(h->data.u8, kept->expected[i]->data.u8, ccv_nnc_tensor_data_size_without_padding(params)) != 0;
			ccv_nnc_tensor_free(h);
		} else
			kept->expected[i] = h;
	}
}

static void* _kept_worker(void* const context)
{
	kept_t* const kept = (kept_t*)context;
	ccv_nnc_stream_context_t* const stream = _stream_new(kept->device);
	int i;
	for (i = 0; i < kept->rounds; i++)
	{
		_kept_run(kept, stream);
		kept->started = i + 1;
	}
	ccv_nnc_stream_context_free(stream);
	return 0;
}

#define TAKER_SIZE (128 * MB) // What the kept weights are in is as large as this.
typedef struct {
	int device;
	uint8_t* pinned;
	volatile int is_started;
	int failed;
} taker_t;

// Takes the memory of the kept weights as soon as it is free, and writes to it. These copies don't wait for the kernels of other streams.
static void* _taker(void* const context)
{
	taker_t* const taker = (taker_t*)context;
	ccv_nnc_stream_context_t* const stream = _stream_new(taker->device);
	void* blocks[8];
	int i;
	while (!taker->is_started)
		usleep(100);
	for (i = 0; i < 8; i++)
	{
		usleep(2000);
		blocks[i] = cumalloc(taker->device, TAKER_SIZE);
		if (blocks[i])
			taker->failed += _transfer(blocks[i], GPU(taker->device), taker->pinned, CCV_TENSOR_CPU_MEMORY, TAKER_SIZE, stream) != CCV_NNC_EXEC_SUCCESS;
	}
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_stream_context_free(stream);
	for (i = 0; i < 8; i++)
		cufree(taker->device, blocks[i]);
	return 0;
}

TEST_CASE("the memory of kept weights is only used again after the kernels that read them")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const int is_default = !getenv("CCV_SYCL_WEIGHT_CACHE_MEMORY_MB");
	ccv_nnc_sycl_weight_cache_set_eager(1);
	uint8_t* const pinned = (uint8_t*)cuhostalloc(TAKER_SIZE);
	REQUIRE(pinned, "should be able to allocate");
	int i, j, k;
	for (i = 0; i < TAKER_SIZE / 2; i++)
		((uint16_t*)pinned)[i] = 0x5640; // 100 in half precision.
	const ccv_nnc_cmd_t cmd = CMD_CONVOLUTION_FORWARD(1, KEPT_CHANNELS, 3, 3, KEPT_CHANNELS);
	for (i = 0; i < device_count; i++)
	{
		ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(16F, 1, 8, 8, KEPT_CHANNELS);
		params.type = GPU(i);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(a), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(params);
		uint8_t* const hb = (uint8_t*)ccmalloc(size);
		uint8_t* const hc = (uint8_t*)ccmalloc(size);
		params = CPU_TENSOR_NCHW(16F, KEPT_CHANNELS, KEPT_CHANNELS, 3, 3);
		params.type = GPU(i);
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		const busy_t busy = _busy_new(i, 1);
		for (j = 0; j < 3; j++)
		{
			ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(0.001 * (j + 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(w), 0);
			int failed = 0;
			for (k = 0; k < 3; k++)
				failed += ccv_nnc_cmd_exec(cmd, HINT((1, 1), (1, 1)), 0, TENSOR_LIST(a, w), TENSOR_LIST(b), stream) != CCV_NNC_EXEC_SUCCESS;
			ccv_nnc_stream_context_wait(stream);
			taker_t taker = {
				.device = i,
				.pinned = pinned
			};
			pthread_t thread;
			pthread_create(&thread, 0, _taker, &taker);
			size_t kept_size, hit_count, last_hit_count, new_count;
			ccv_nnc_sycl_weight_cache_info(i, &kept_size, &last_hit_count, &new_count);
			_busy_run(busy, stream, 100);
			failed += ccv_nnc_cmd_exec(cmd, HINT((1, 1), (1, 1)), 0, TENSOR_LIST(a, w), TENSOR_LIST(c), stream) != CCV_NNC_EXEC_SUCCESS;
			ccv_nnc_sycl_weight_cache_info(i, &kept_size, &hit_count, &new_count);
			taker.is_started = 1;
			ccv_nnc_tensor_free(w); // The kernel didn't even start.
			pthread_join(thread, 0);
			ccv_nnc_stream_context_wait(stream);
			REQUIRE_EQ(failed + taker.failed, 0, "all commands should run on GPU %d", i);
			if (is_default)
				{ REQUIRE_EQ((int)(hit_count - last_hit_count), 1, "should use the weights that are kept on GPU %d", i); }
			cumemcpy(hb, CCV_TENSOR_CPU_MEMORY, b->data.u8, b->info.type, size);
			cumemcpy(hc, CCV_TENSOR_CPU_MEMORY, c->data.u8, c->info.type, size);
			REQUIRE(memcmp(hb, hc, size) == 0, "should be the same result on GPU %d, although the weights were freed", i);
		}
		_busy_free(busy);
		ccv_nnc_stream_context_free(stream);
		ccfree(hb);
		ccfree(hc);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
	}
	cuhostfree(pinned);
	ccv_nnc_sycl_weight_cache_set_eager(0);
}

TEST_CASE("weights that are kept give their memory back before an allocation fails")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	const int is_default = !getenv("CCV_SYCL_WEIGHT_CACHE_MEMORY_MB");
	ccv_nnc_sycl_weight_cache_set_eager(1);
	void* blocks[1024];
	int i, j, k;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	const size_t w_count = (size_t)KEPT_CHANNELS * KEPT_CHANNELS * 9;
	ccv_nnc_tensor_t* const hw = ccv_nnc_tensor_new(0, CPU_TENSOR_NCHW(32F, KEPT_CHANNELS, KEPT_CHANNELS, 3, 3), 0);
	for (i = 0; i < w_count; i++)
		hw->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 0.0625 - 0.03125;
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, 8, 8, KEPT_CHANNELS), 0);
	for (i = 0; i < 8 * 8 * KEPT_CHANNELS; i++)
		ha->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) - 0.5;
	for (i = 0; i < device_count; i++)
	{
		kept_t kept = {
			.device = i
		};
		ccv_nnc_tensor_param_t w_params = hw->info, a_params = ha->info;
		w_params.type = a_params.type = GPU(i);
		w_params.datatype = a_params.datatype = CCV_16F;
		ccv_nnc_tensor_param_t float_params = w_params;
		float_params.datatype = CCV_32F;
		ccv_nnc_tensor_t* const float_w = ccv_nnc_tensor_new(0, float_params, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hw), TENSOR_LIST(float_w), 0);
		float_params = a_params;
		float_params.datatype = CCV_32F;
		ccv_nnc_tensor_t* const float_a = ccv_nnc_tensor_new(0, float_params, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(float_a), 0);
		kept.a = ccv_nnc_tensor_new(0, a_params, 0);
		ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(float_a), TENSOR_LIST(kept.a), 0);
		kept.w[0] = ccv_nnc_tensor_new(0, w_params, 0);
		ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(float_w), TENSOR_LIST(kept.w[0]), 0);
		ccv_nnc_tensor_free(float_a);
		ccv_nnc_tensor_free(float_w);
		for (j = 1; j < KEPT_COUNT; j++)
		{
			kept.w[j] = ccv_nnc_tensor_new(0, w_params, 0);
			ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(1 + j / 16.), ccv_nnc_no_hint, 0, TENSOR_LIST(kept.w[0]), TENSOR_LIST(kept.w[j]), 0);
		}
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		_kept_run(&kept, stream);
		size_t before, size, hit_count, new_count, last_new_count;
		ccv_nnc_sycl_weight_cache_info(i, &before, &hit_count, &last_new_count);
		int most = 0, count = 0;
		while (most < 1024 && (blocks[most] = cumalloc(i, 128 * MB)))
			++most;
		for (j = 0; j < most; j++)
			cufree(i, blocks[j]);
		for (k = 0; k < 3; k++)
			_kept_run(&kept, stream);
		ccv_nnc_sycl_weight_cache_info(i, &size, &hit_count, &new_count);
		if (is_default && before == 0) // Otherwise, an earlier case had some, and this got their memory. There are no new ones for a while.
			{ REQUIRE(size >= KEPT_COUNT * (size_t)28 * MB, "all the weights should be kept, only %d MiB are", (int)(size / MB)); }
		while (count < 1024 && (blocks[count] = cumalloc(i, 128 * MB)))
			++count;
		ccv_nnc_sycl_weight_cache_info(i, &size, &hit_count, &new_count);
		for (j = 0; j < count; j++)
			cufree(i, blocks[j]);
		REQUIRE_EQ((int)(size / MB), 0, "should have given all of it back");
		REQUIRE(count >= most - 1, "should get as much memory as without kept weights, %d blocks instead of %d", count, most);
		for (k = 0; k < 2; k++)
			_kept_run(&kept, stream);
		REQUIRE(kept.failed == 0 && kept.wrong == 0, "%d commands failed and %d results are wrong on GPU %d", kept.failed, kept.wrong, i);
		// Now somebody needs the memory while other threads use the weights.
		sleep(6);
		kept_t workers[4];
		pthread_t threads[4];
		for (k = 0; k < 4; k++)
		{
			workers[k] = kept;
			workers[k].rounds = 12;
			pthread_create(threads + k, 0, _kept_worker, workers + k);
		}
		for (k = 0; k < 4; k++)
			while (workers[k].started < 4)
				usleep(100);
		ccv_nnc_sycl_weight_cache_info(i, &size, &hit_count, &new_count);
		if (is_default)
			{ REQUIRE(size > 0, "should keep the weights again"); }
		REQUIRE(!cumalloc(i, 1024 * 1024 * MB), "should not have a terabyte");
		for (k = 0; k < 4; k++)
			pthread_join(threads[k], 0);
		for (k = 0; k < 4; k++)
			{ REQUIRE(workers[k].failed == 0 && workers[k].wrong == 0, "thread %d on GPU %d: %d commands failed and %d results are wrong", k, i, workers[k].failed, workers[k].wrong); }
		ccv_nnc_stream_context_free(stream);
		for (j = 0; j < KEPT_COUNT; j++)
		{
			ccv_nnc_tensor_free(kept.w[j]);
			ccv_nnc_tensor_free(kept.expected[j]);
		}
		ccv_nnc_tensor_free(kept.a);
	}
	ccv_nnc_tensor_free(hw);
	ccv_nnc_tensor_free(ha);
	ccv_nnc_sycl_weight_cache_set_eager(0);
}

// Uses these weights once, and returns how many new copies the backend made for it.
static int _kept_use(ccv_nnc_tensor_t* const a, ccv_nnc_tensor_t* const w, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream, const int device, int* const failed)
{
	size_t size, hit_count, new_count, last_new_count;
	ccv_nnc_sycl_weight_cache_info(device, &size, &hit_count, &last_new_count);
	*failed += ccv_nnc_cmd_exec(CMD_CONVOLUTION_FORWARD(1, KEPT_CHANNELS, 3, 3, KEPT_CHANNELS), HINT((1, 1), (1, 1)), 0, TENSOR_LIST(a, w), TENSOR_LIST(b), stream) != CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_sycl_weight_cache_info(device, &size, &hit_count, &new_count);
	return (int)(new_count - last_new_count);
}

TEST_CASE("only weights that are used often are kept")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	ccv_nnc_sycl_weight_cache_set_eager(0);
	const int is_default = !getenv("CCV_SYCL_WEIGHT_CACHE_MEMORY_MB");
	enum { WARM, SELDOM, TWICE, AHEAD, OFTEN, WEIGHTS };
	int i, j;
	sleep(6); // After an earlier case had to give everything back, there are no new ones for a while.
	for (i = 0; i < device_count; i++)
	{
		ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(16F, 1, 8, 8, KEPT_CHANNELS);
		params.type = GPU(i);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(a), 0);
		params = CPU_TENSOR_NCHW(16F, KEPT_CHANNELS, KEPT_CHANNELS, 3, 3);
		params.type = GPU(i);
		ccv_nnc_tensor_t* w[WEIGHTS];
		for (j = 0; j < WEIGHTS; j++)
		{
			w[j] = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(0.001), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(w[j]), 0);
		}
		ccv_nnc_stream_context_t* const stream = _stream_new(i);
		int failed = 0;
		// The first one compiles the kernels and allocates the workspace.
		_kept_use(a, w[WARM], b, stream, i, &failed);
		ccv_nnc_stream_context_wait(stream);
		// To prepare 28 MiB takes 0.15ms, that is worth the memory if it is saved every 0.55s, not if it is every 0.7s.
		int seldom = 0, twice = 0, ahead = 0, often = 0;
		for (j = 0; j < 4; j++)
		{
			seldom += _kept_use(a, w[SELDOM], b, stream, i, &failed);
			ccv_nnc_stream_context_wait(stream);
			usleep(700000);
		}
		// Like a text encoder for the two prompts of an image, and then for the next image.
		for (j = 0; j < 6; j++)
		{
			twice += _kept_use(a, w[TWICE], b, stream, i, &failed);
			ccv_nnc_stream_context_wait(stream);
			if (j & 1)
				usleep(1200000);
		}
		// These are submitted right after each other, nobody knows how long they take on the device.
		for (j = 0; j < 6; j++)
			ahead += _kept_use(a, w[AHEAD], b, stream, i, &failed);
		ccv_nnc_stream_context_wait(stream);
		for (j = 0; j < 50 && !often; j++) // 3 are enough, unless something else keeps the machine busy for a second.
		{
			often += _kept_use(a, w[OFTEN], b, stream, i, &failed);
			ccv_nnc_stream_context_wait(stream);
		}
		REQUIRE_EQ(failed, 0, "all commands should run on GPU %d", i);
		REQUIRE_EQ(seldom, 0, "should not keep weights on GPU %d that are not used often enough", i);
		REQUIRE_EQ(twice, 0, "should not keep weights on GPU %d that are used twice, and then again much later", i);
		REQUIRE_EQ(ahead, 0, "should not keep weights on GPU %d before the device used them", i);
		if (is_default)
		{
			REQUIRE_EQ(often, 1, "should keep weights on GPU %d that are used often", i);
			REQUIRE(j >= 3, "should not keep weights on GPU %d before the third use, this was use %d", i, j);
			size_t size, hit_count, last_hit_count, new_count;
			ccv_nnc_sycl_weight_cache_info(i, &size, &last_hit_count, &new_count);
			REQUIRE_EQ(_kept_use(a, w[OFTEN], b, stream, i, &failed), 0, "should not make a second copy");
			ccv_nnc_sycl_weight_cache_info(i, &size, &hit_count, &new_count);
			REQUIRE_EQ((int)(hit_count - last_hit_count), 1, "should use the copy");
		}
		ccv_nnc_stream_context_free(stream);
		for (j = 0; j < WEIGHTS; j++)
			ccv_nnc_tensor_free(w[j]);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
	}
}

#include "case_main.h"
