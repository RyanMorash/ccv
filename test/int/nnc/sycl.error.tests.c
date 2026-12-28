#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/_ccv_nnc_stream.h>
#include <nnc/gpu/ccv_nnc_compat.h>
#include <sys/wait.h>
#include <unistd.h>

// What happens when the SYCL runtime throws. Nothing here provokes an error of the GPU, that would reset it for everybody: a child
// process throws an exception with the same text where the runtime could.

#define MB ((size_t)1 << 20)
#define LOST "level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)"

// std::__throw_runtime_error of libstdc++, this is C.
void _throw_runtime_error(const char* const what) __asm__("_ZSt21__throw_runtime_errorPKc") __attribute__((noreturn));

static void _throw_pressure(const int device_id, void* const context)
{
	_throw_runtime_error((const char*)context);
}

static void _throw_callback(ccv_nnc_async_callback_t* const async)
{
	// A process that ends right after its last kernel can reset the GPU.
	sleep(2);
	_throw_runtime_error((const char*)async->callback_context);
}

static void _tell_callback(ccv_nnc_async_callback_t* const async)
{
	fprintf(stderr, "finished\n");
}

static void _no_callback(void* const context)
{
}

static void _child(const char* const where, char* const what)
{
	const int device_id = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) - 1;
	int type = CCV_TENSOR_GPU_MEMORY;
	CCV_TENSOR_SET_DEVICE_ID(type, device_id);
	if (strcmp(where, "allocation") == 0)
	{
		curegmp(-1, _throw_pressure, what);
		if (cumalloc(device_id, (size_t)1 << 50))
			exit(3);
	} else if (strcmp(where, "command") == 0) {
		// There is no memory on the device for a copy of the input, that is when the command calls the handlers.
		void* const a_data = cumallocmanaged(device_id, 2 * MB);
		void* const b_data = cumallocmanaged(device_id, 2 * MB);
		if (!a_data || !b_data)
			exit(4);
		ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, MB / 2);
		params.type = type;
		ccv_nnc_tensor_t a = ccv_nnc_tensor(a_data, params, 0);
		ccv_nnc_tensor_t b = ccv_nnc_tensor(b_data, params, 0);
		curegmp(-1, _throw_pressure, what);
		if (ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(2), ccv_nnc_no_hint, 0, TENSOR_LIST(&a), TENSOR_LIST(&b), 0) != CCV_NNC_EXEC_INVALID)
			exit(5);
	} else if (strcmp(where, "others") == 0) {
		// The other GPU has work for a moment when this one gets lost.
		ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 64 * MB), 0);
		int i;
		for (i = 0; i < 200; i++)
			if (ccv_nnc_cmd_exec(CMD_SET_FORWARD(i), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(a), stream) != CCV_NNC_EXEC_SUCCESS)
				exit(6);
		ccv_nnc_stream_compat_add_callback(stream, _no_callback, _tell_callback, 0);
		curegmp(-1, _throw_pressure, what);
		if (cumalloc(device_id, (size_t)1 << 50))
			exit(3);
	} else {
		int stream_type = CCV_STREAM_CONTEXT_GPU;
		CCV_STREAM_SET_DEVICE_ID(stream_type, device_id);
		ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(stream_type);
		ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, 64 * MB);
		params.type = type;
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params, 0);
		int i;
		for (i = 0; i < 100; i++) // The queue must not be empty, or this thread calls the callback.
			if (ccv_nnc_cmd_exec(CMD_SET_FORWARD(i), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(a), stream) != CCV_NNC_EXEC_SUCCESS)
				exit(6);
		ccv_nnc_stream_compat_add_callback(stream, _no_callback, _throw_callback, what);
		ccv_nnc_stream_context_wait(stream);
	}
	fprintf(stderr, "went on\n");
	exit(0);
}

TEST_SETUP()
{
	ccv_nnc_init();
	const char* const where = getenv("SYCL_ERROR_TESTS_WHERE");
	if (where)
		_child(where, getenv("SYCL_ERROR_TESTS_WHAT"));
}

// Returns the status of the child, -1 if it didn't end by itself. output is what it wrote to stderr.
static int _run(const char* const where, const char* const what, const char* const is_exit, char* const output, const size_t size)
{
	int fds[2];
	if (pipe(fds) != 0)
		return -1;
	setenv("SYCL_ERROR_TESTS_WHERE", where, 1);
	setenv("SYCL_ERROR_TESTS_WHAT", what, 1);
	if (is_exit)
		setenv("CCV_SYCL_EXIT_ON_DEVICE_LOST", is_exit, 1);
	else
		unsetenv("CCV_SYCL_EXIT_ON_DEVICE_LOST");
	if (strcmp(where, "command") == 0)
		setenv("CCV_SYCL_RESERVED_MEMORY_MB", "1000000", 1);
	const pid_t pid = fork();
	if (pid == 0)
	{
		dup2(fds[1], STDERR_FILENO);
		close(fds[0]);
		close(fds[1]);
		alarm(60);
		execl("/proc/self/exe", "sycl.error.tests", (char*)0);
		_exit(127);
	}
	unsetenv("SYCL_ERROR_TESTS_WHERE");
	unsetenv("SYCL_ERROR_TESTS_WHAT");
	unsetenv("CCV_SYCL_EXIT_ON_DEVICE_LOST");
	unsetenv("CCV_SYCL_RESERVED_MEMORY_MB");
	close(fds[1]);
	size_t length = 0;
	ssize_t ret;
	while (length < size - 1 && (ret = read(fds[0], output + length, size - 1 - length)) > 0)
		length += ret;
	output[length] = 0;
	close(fds[0]);
	int status;
	if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status))
		return -1;
	return WEXITSTATUS(status);
}

static int _count_lines(const char* output)
{
	int count = 0;
	for (; *output; output++)
		count += *output == '\n';
	return count;
}

TEST_CASE("errors of the driver are classified by their text")
{
	REQUIRE_EQ(ccv_nnc_sycl_error_kind(LOST), CCV_NNC_SYCL_ERROR_DEVICE_LOST, "lost");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind("zeDeviceGetStatus returned ZE_RESULT_ERROR_DEVICE_LOST"), CCV_NNC_SYCL_ERROR_DEVICE_LOST, "lost, from Level Zero");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind("UR_RESULT_ERROR_OUT_OF_RESOURCES after UR_RESULT_ERROR_DEVICE_LOST"), CCV_NNC_SYCL_ERROR_DEVICE_LOST, "this is what matters");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind("level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)"), CCV_NNC_SYCL_ERROR_OUT_OF_DEVICE_MEMORY, "device memory");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind("level_zero backend failed with error: 38 (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY)"), CCV_NNC_SYCL_ERROR_OUT_OF_HOST_MEMORY, "host memory");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind("level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)"), CCV_NNC_SYCL_ERROR_OUT_OF_RESOURCES, "resources");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind("level_zero backend failed with error: 4 (UR_RESULT_ERROR_INVALID_VALUE)"), CCV_NNC_SYCL_ERROR_OTHER, "a mistake in the program");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind(""), CCV_NNC_SYCL_ERROR_OTHER, "no text");
	REQUIRE_EQ(ccv_nnc_sycl_error_kind(0), CCV_NNC_SYCL_ERROR_OTHER, "nothing");
}

static const char* const places[] = { "allocation", "command", "callback" };

TEST_CASE("a lost GPU ends the process with one line that has its name")
{
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	char output[4096], name[32];
	snprintf(name, sizeof(name), "[ccv_nnc] GPU %d (", device_count - 1);
	int i;
	for (i = 0; i < 3; i++)
	{
		const int status = _run(places[i], LOST, i == 1 ? "1" : 0, output, sizeof(output));
		REQUIRE_EQ(status, 75, "%s should end the process, it wrote: %s", places[i], output);
		REQUIRE(strncmp(output, name, strlen(name)) == 0, "%s should name the GPU: %s", places[i], output);
		REQUIRE(strstr(output, " is lost") && strstr(output, LOST), "%s should have the reason: %s", places[i], output);
		REQUIRE_EQ(_count_lines(output), 1, "%s should have one line: %s", places[i], output);
	}
}

TEST_CASE("the work of the other GPU is finished before a lost one ends the process")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 1);
	char output[4096];
	const int status = _run("others", LOST, 0, output, sizeof(output));
	REQUIRE_EQ(status, 75, "should end the process, it wrote: %s", output);
	REQUIRE(strstr(output, " is lost") && strstr(output, "finished\n"), "should tell, and finish: %s", output);
}

TEST_CASE("a lost GPU returns an error if it should not end the process")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	char output[4096];
	int i;
	for (i = 0; i < 3; i++)
	{
		const int status = _run(places[i], LOST, "0", output, sizeof(output));
		REQUIRE_EQ(status, 0, "%s should not end the process, it wrote: %s", places[i], output);
		REQUIRE(strstr(output, " is lost") && strstr(output, "went on\n"), "%s should tell and go on: %s", places[i], output);
	}
}

TEST_CASE("a lack of memory is an error like any other")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	static const char* const texts[][2] = {
		{ "level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)", ": out of device memory, " },
		{ "level_zero backend failed with error: 38 (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY)", ": out of host memory, " },
		{ "level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)", ": out of resources, " },
	};
	char output[4096];
	int i;
	for (i = 0; i < 3; i++)
	{
		const int status = _run(places[i], texts[i][0], 0, output, sizeof(output));
		REQUIRE_EQ(status, 0, "%s should not end the process, it wrote: %s", places[i], output);
		REQUIRE(strstr(output, texts[i][1]) && strstr(output, "went on\n") && !strstr(output, " is lost"), "%s should tell and go on: %s", places[i], output);
	}
}

#include "case_main.h"
