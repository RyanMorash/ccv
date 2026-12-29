#include "ccv_nnc_sycl.hpp"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef HAVE_ONEDNN
#include <oneapi/dnnl/dnnl_version_hash.h>
#endif

// MARK - Devices

enum {
	CCV_NNC_SYCL_MAX_DEVICE = 64,
	CCV_NNC_SYCL_STAGING_SIZE = 16 * 1024 * 1024,
	CCV_NNC_SYCL_UPLOAD_SIZE = 2 * 1024 * 1024 // A part of a staging buffer. The device copies the first one while the next are filled.
};

// Where a piece of managed memory is on the device.
struct ccv_nnc_sycl_block_t {
	uintptr_t base; // The managed memory.
	size_t size;
	int pins; // How many commands use this that are not submitted yet.
	int is_ready; // Whether the copy is known to be finished, otherwise, look at the event.
	sycl::event ready;
	std::vector<std::pair<const sycl::queue*, sycl::event>> uses; // The last one on each queue.
};

// See Managed Memory below.
struct ccv_nnc_sycl_offload_t {
	std::mutex mutex; // Nothing that is submitted to a device needs this to finish, thus, it is fine to wait for a device with it.
	sycl::queue queue; // For the copies to the device, they overlap with the kernels on the other queues.
	size_t managed_size; // The sum over all managed memory of this device.
	uint8_t* data;
	size_t size;
	size_t head;
	std::atomic<size_t> limit; // Don't try to get a ring larger than this, there was no memory for more.
	std::atomic<size_t> refused; // Don't try to get a copy of this size or more, there was no memory at all.
	std::map<size_t, ccv_nnc_sycl_block_t> blocks; // By the offset in data.
	std::unordered_map<uintptr_t, size_t> offsets; // From the managed memory to the offset.
	explicit ccv_nnc_sycl_offload_t(const sycl::queue& queue) : queue(queue), managed_size(0), data(0), size(0), head(0), limit(SIZE_MAX), refused(SIZE_MAX) {}
};

// Memory that was freed, for the next allocations. See Allocation below, all of this needs alloc_mutex.
struct ccv_nnc_sycl_pool_t {
	struct block_t {
		void* ptr;
		std::chrono::steady_clock::time_point freed;
	};
	std::multimap<size_t, block_t> blocks; // By the size.
	size_t size = 0; // The sum over all blocks.
	size_t wasted = 0; // How much larger the blocks that are in use are than what was asked for.
	size_t held = 0; // What the driver didn't give back to the device yet when it got it from us.
	std::chrono::steady_clock::time_point held_since; // The last time.
	int returned = 0; // How many blocks in a row the driver did give back right away.
};

// There is one context per device. A dependency between two devices aborts inside the driver if they share a context, while it
// works across contexts. Also see _ccv_nnc_sycl_context_new.
struct ccv_nnc_sycl_device_t {
	const int index; // In _ccv_nnc_sycl_devices.
	sycl::device device;
	sycl::context context;
	ze_device_handle_t handle; // Of the driver.
	std::string name; // With the PCI address. The driver may not answer any more when it is needed.
	sycl::queue copy_queue; // For cumemcpy and cufileread.
	sycl::queue null_queue; // The NULL stream.
	size_t memory_size;
	int has_free_memory;
	std::mutex alloc_mutex; // Checking the free memory and allocating has to be one step.
	size_t allocated; // Without what is in the pool.
	ccv_nnc_sycl_pool_t pool;
	ccv_nnc_sycl_pool_t managed_pool; // The same for the host memory of cumallocmanaged, this one needs alloc_mutex too.
	std::atomic<size_t> weights_size; // What the weight cache has. See Weight Cache below.
	std::atomic<int> weights_pins; // How many prepared weights are used by commands that are not submitted yet.
	std::atomic<std::chrono::steady_clock::time_point> finished; // When somebody last waited for this device, or for a stream on it.
	std::chrono::steady_clock::time_point weights_paused; // Prepare nothing new until then. This one needs the mutex of the cache.
	std::mutex staging_mutex;
	uint8_t* staging[2];
	ccv_nnc_sycl_offload_t offload;
	std::mutex queues_mutex;
	std::vector<sycl::queue> queues; // Every queue that can have work on this device: the three above, and one for each stream.
#ifdef HAVE_ONEDNN
	std::once_flag dnnl_once;
	std::unique_ptr<dnnl::engine> dnnl_engine;
	std::unique_ptr<dnnl::stream> dnnl_null_stream;
#endif
	ccv_nnc_sycl_device_t(const int index, const sycl::device& device);
};

static int _ccv_nnc_sycl_report(const char* const where, const std::exception& e, const int device);

static sycl::queue _ccv_nnc_sycl_queue_new(const sycl::context& context, const sycl::device& device, const int index)
{
	const auto async_handler = [index](sycl::exception_list exceptions) {
		for (const std::exception_ptr& exception : exceptions)
			try {
				std::rethrow_exception(exception);
			} catch (const std::exception& e) {
				(void)_ccv_nnc_sycl_report("asynchronous error", e, index);
			}
	};
	return sycl::queue(context, device, async_handler, sycl::property_list{sycl::property::queue::in_order()});
}

// SYCL has loaded the library already, but doesn't have everything that is in there.
static void* _ccv_nnc_sycl_driver_function(const char* const name)
{
	void* const loader = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD);
	return loader ? dlsym(loader, name) : 0;
}

// sycl::context(device) makes a Level Zero context for all the devices of the driver. The memory that sycl::malloc_host gives then
// belongs to the first card, and is shared with the second one through a dma-buf, even if only one of them is ever going to use it.
// With both cards busy, the kernel fails to map this for the second card after a while (page fault, -EIO, seen with xe in Linux 7.0
// and compute-runtime 26.48), and that card is lost for the process. A context that only knows one device doesn't share anything.
static sycl::context _ccv_nnc_sycl_context_new(const sycl::device& device)
{
	constexpr sycl::backend backend = sycl::backend::ext_oneapi_level_zero;
	const struct { // ze_context_desc_t in ze_api.h.
		uint32_t stype;
		const void* next;
		uint32_t flags;
	} desc = { 0xd, 0, 0 }; // ZE_STRUCTURE_TYPE_CONTEXT_DESC.
	typedef uint32_t (*create_f)(ze_driver_handle_t, const void*, uint32_t, ze_device_handle_t*, ze_context_handle_t*);
	const create_f create = (create_f)_ccv_nnc_sycl_driver_function("zeContextCreateEx");
	ze_device_handle_t handle = sycl::get_native<backend>(device);
	ze_context_handle_t context = 0;
	if (!create || create(sycl::get_native<backend>(device.get_platform()), &desc, 1, &handle, &context) != 0 || !context)
	{
		fprintf(stderr, "[ccv_nnc] cannot create a context for a single GPU, don't use more than one at the same time\n");
		return sycl::context(device);
	}
	return sycl::make_context<backend>({ context, { device }, sycl::ext::oneapi::level_zero::ownership::transfer });
}

static std::string _ccv_nnc_sycl_device_name(const sycl::device& device)
{
	const std::string name = device.get_info<sycl::info::device::name>();
	return device.has(sycl::aspect::ext_intel_pci_address) ? name + ", " + device.get_info<sycl::ext::intel::info::device::pci_address>() : name;
}

ccv_nnc_sycl_device_t::ccv_nnc_sycl_device_t(const int index, const sycl::device& device) : index(index), device(device), context(_ccv_nnc_sycl_context_new(device)), handle(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device)), name(_ccv_nnc_sycl_device_name(device)), copy_queue(_ccv_nnc_sycl_queue_new(context, device, index)), null_queue(_ccv_nnc_sycl_queue_new(context, device, index)), memory_size(device.get_info<sycl::info::device::global_mem_size>()), has_free_memory(device.has(sycl::aspect::ext_intel_free_memory)), allocated(0), weights_size(0), weights_pins(0), finished(std::chrono::steady_clock::now()), staging(), offload(_ccv_nnc_sycl_queue_new(context, device, index)), queues({ copy_queue, null_queue, offload.queue })
{
}

static void _ccv_nnc_sycl_add_queue(ccv_nnc_sycl_device_t& device, const sycl::queue& queue)
{
	std::lock_guard<std::mutex> lock(device.queues_mutex);
	device.queues.push_back(queue);
}

// The queue has to be finished, nothing waits for it after this.
static void _ccv_nnc_sycl_remove_queue(ccv_nnc_sycl_device_t& device, const sycl::queue& queue)
{
	std::lock_guard<std::mutex> lock(device.queues_mutex);
	const auto it = std::find(device.queues.begin(), device.queues.end(), queue);
	if (it != device.queues.end())
		device.queues.erase(it);
}

// Waits for everything that was submitted to this device before. Don't use sycl::device::ext_oneapi_wait for this: it holds a lock
// of the SYCL runtime while it waits, and the destructor of a queue needs the same lock. The runtime destroys finished host tasks,
// and with them the queue of a stream that is freed already, on whichever thread comes along, also in the middle of that wait.
static void _ccv_nnc_sycl_device_wait(ccv_nnc_sycl_device_t& device)
{
	std::vector<sycl::queue> queues;
	{
		std::lock_guard<std::mutex> lock(device.queues_mutex);
		queues = device.queues;
	}
	for (sycl::queue& queue : queues)
		if (!queue.ext_oneapi_empty())
			queue.wait();
	device.finished = std::chrono::steady_clock::now();
}

// A host task occupies a thread of the SYCL runtime from the time it is submitted to the time its dependencies finish, and there
// is only one such thread by default. Then a callback on one stream waits for the slowest stream. This has to be set before
// anything uses SYCL, and before there are other threads.
__attribute__((constructor, unused)) static void _ccv_nnc_sycl_environment(void)
{
	setenv("SYCL_QUEUE_THREAD_POOL_SIZE", "8", 0);
	// If the driver sees a single GPU, it keeps up to 8% of its memory for 10s after we freed it, and there is no call to get that
	// back. Everybody who asks how much memory is free, us included, then gets a number that is too low. We have our own pool, turn this
	// one off (SvmAllocationCache in compute-runtime). The driver only looks at the second variable because of the first one.
	setenv("NEOReadDebugKeys", "1", 0);
	setenv("ExperimentalEnableDeviceAllocationCache", "0", 0);
}

// Everything global is leaked on purpose, other threads can still use it when the process exits.
static const std::vector<ccv_nnc_sycl_device_t*>& _ccv_nnc_sycl_devices(void)
{
	static const std::vector<ccv_nnc_sycl_device_t*>* const devices = [] {
		std::vector<ccv_nnc_sycl_device_t*>* const devices = new std::vector<ccv_nnc_sycl_device_t*>();
		try {
			for (const sycl::platform& platform : sycl::platform::get_platforms())
			{
				if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero)
					continue;
				for (const sycl::device& device : platform.get_devices(sycl::info::device_type::gpu))
					if (device.get_info<sycl::info::device::vendor_id>() == 0x8086 && !device.has(sycl::aspect::ext_oneapi_is_integrated_gpu) && devices->size() < CCV_NNC_SYCL_MAX_DEVICE)
						devices->push_back(new ccv_nnc_sycl_device_t((int)devices->size(), device));
			}
		} catch (const std::exception& e) {
			fprintf(stderr, "[ccv_nnc] SYCL cannot enumerate the GPUs: %s\n", e.what());
		}
		return devices;
	}();
	return *devices;
}

// ccv talks in logical device ids, everything in this file that is called device_id is logical, and device is an index into
// _ccv_nnc_sycl_devices.
static std::atomic<int> g_device_map[CCV_NNC_SYCL_MAX_DEVICE]; // Both are 0 for the identity, otherwise the id + 1.
static std::atomic<int> g_device_rmap[CCV_NNC_SYCL_MAX_DEVICE];

static int _ccv_nnc_sycl_device_from_id(const int device_id)
{
	const int mapped = device_id >= 0 && device_id < CCV_NNC_SYCL_MAX_DEVICE ? g_device_map[device_id].load(std::memory_order_relaxed) : 0;
	return mapped ? mapped - 1 : device_id;
}

static int _ccv_nnc_sycl_id_from_device(const int device)
{
	const int mapped = device >= 0 && device < CCV_NNC_SYCL_MAX_DEVICE ? g_device_rmap[device].load(std::memory_order_relaxed) : 0;
	return mapped ? mapped - 1 : device;
}

static ccv_nnc_sycl_device_t& _ccv_nnc_sycl_device(const int device)
{
	const std::vector<ccv_nnc_sycl_device_t*>& devices = _ccv_nnc_sycl_devices();
	if (device < 0 || device >= (int)devices.size())
		throw std::out_of_range("there is no such GPU");
	return *devices[device];
}

static thread_local int g_current_device = 0;

// MARK - Errors

// EX_TEMPFAIL of sysexits.h. Not 1 or 2, programs that restart this one use these for themselves.
enum {
	CCV_NNC_SYCL_EXIT_DEVICE_LOST = 75
};

int ccv_nnc_sycl_error_kind(const char* const what)
{
	static const struct {
		const char* name;
		int kind;
	} names[] = { // In UR_RESULT_ERROR_ or ZE_RESULT_ERROR_. The first is what matters if there are several.
		{ "DEVICE_LOST", CCV_NNC_SYCL_ERROR_DEVICE_LOST },
		{ "OUT_OF_DEVICE_MEMORY", CCV_NNC_SYCL_ERROR_OUT_OF_DEVICE_MEMORY },
		{ "OUT_OF_HOST_MEMORY", CCV_NNC_SYCL_ERROR_OUT_OF_HOST_MEMORY },
		{ "OUT_OF_RESOURCES", CCV_NNC_SYCL_ERROR_OUT_OF_RESOURCES },
	};
	for (const auto& name : names)
		if (what && strstr(what, name.name))
			return name.kind;
	return CCV_NNC_SYCL_ERROR_OTHER;
}

// Whether the driver knows that this GPU is lost. It asks the kernel once for each engine that is in use, that takes 1 to 4us.
static bool _ccv_nnc_sycl_is_lost(const ccv_nnc_sycl_device_t& device)
{
	static int (*const get_status)(ze_device_handle_t) = (int (*)(ze_device_handle_t))_ccv_nnc_sycl_driver_function("zeDeviceGetStatus");
	constexpr int DEVICE_LOST = 0x70000001; // ZE_RESULT_ERROR_DEVICE_LOST in ze_api.h.
	return get_status && get_status(device.handle) == DEVICE_LOST;
}

// Set once this process is about to end because of a lost GPU. No command starts after that.
static std::atomic<int> g_is_ending(0);

// A GPU that is busy when the process ends gets a reset, too. Give the ones that are fine a second to finish what they have. An empty
// queue is not enough: the GPU goes on to poll memory of this process for new work, until a thread of the driver, which looks every
// 5ms, has found it idle a few times. That takes up to 20ms, wait for longer, since nothing tells when it is done.
static void _ccv_nnc_sycl_finish_others(const int lost_device)
{
	const auto start = std::chrono::steady_clock::now();
	const auto is_late = [&] { return std::chrono::steady_clock::now() - start > std::chrono::seconds(1); };
	try {
		bool has_others = false;
		for (ccv_nnc_sycl_device_t* const device : _ccv_nnc_sycl_devices())
		{
			if (device->index == lost_device || _ccv_nnc_sycl_is_lost(*device))
				continue;
			std::unique_lock<std::mutex> lock(device->queues_mutex, std::defer_lock);
			while (!lock.try_lock()) // This can be the thread that has it.
			{
				if (is_late())
					return;
				usleep(1000);
			}
			const std::vector<sycl::queue> queues = device->queues;
			lock.unlock();
			has_others = true;
			for (const sycl::queue& queue : queues)
				while (!queue.ext_oneapi_empty())
				{
					if (is_late())
						return;
					usleep(1000);
				}
		}
		if (has_others)
			usleep(300000);
	} catch (const std::exception&) {
	}
}

// After a page fault or a reset, nothing in this process can use the GPU again, a new context doesn't help. If it goes on, every
// result is wrong. This is not exit(), because that takes down the driver while other threads still use it.
static void _ccv_nnc_sycl_device_lost(const char* const where, const char* const what, const int device)
{
	static const bool is_exit = [] {
		const char* const value = getenv("CCV_SYCL_EXIT_ON_DEVICE_LOST");
		return !value || atoi(value) != 0;
	}();
	static std::atomic<int> reported(0);
	if (!reported.exchange(1))
	{
		const std::vector<ccv_nnc_sycl_device_t*>& devices = _ccv_nnc_sycl_devices();
		const char* const name = device >= 0 && device < (int)devices.size() ? devices[device]->name.c_str() : "unknown";
		if (is_exit)
			dprintf(STDERR_FILENO, "[ccv_nnc] GPU %d (%s) is lost, this process ends with status %d and has to start again (CCV_SYCL_EXIT_ON_DEVICE_LOST=0 turns that off). %s: %s\n", _ccv_nnc_sycl_id_from_device(device), name, CCV_NNC_SYCL_EXIT_DEVICE_LOST, where, what);
		else
			dprintf(STDERR_FILENO, "[ccv_nnc] GPU %d (%s) is lost, nothing works on it until this process starts again\n", _ccv_nnc_sycl_id_from_device(device), name);
		if (is_exit)
		{
			g_is_ending = 1;
			_ccv_nnc_sycl_finish_others(device);
		}
	} else if (is_exit) // Another thread takes care of that.
		sleep(3);
	if (is_exit)
		_exit(CCV_NNC_SYCL_EXIT_DEVICE_LOST);
}

// A tensor that doesn't fit makes thousands of allocations and commands fail after it. Only the first few of these are printed, then the
// 10th, the 100th ... It counts from 0 again once nothing has failed for a while. An allocation that succeeds is no reason to start again:
// small ones still do that between the ones that fail.
struct ccv_nnc_sycl_failures_t {
	std::mutex mutex;
	int count = 0;
	std::chrono::steady_clock::time_point last;
	// Returns whether to print this one, and what to print after it.
	bool add(char* const suffix, const size_t size)
	{
		const auto now = std::chrono::steady_clock::now();
		std::lock_guard<std::mutex> lock(mutex);
		if (count && now - last > std::chrono::seconds(10))
			count = 0;
		last = now;
		if (count < INT_MAX)
			++count;
		int power = 10;
		while (count > power && power < 1000000000)
			power *= 10;
		suffix[0] = 0;
		if (count == 3)
			snprintf(suffix, size, " (3 times, only the 10th, 100th ... are printed from here on)");
		else if (count == power)
			snprintf(suffix, size, " (%d times)", count);
		return count <= 3 || count == power;
	}
};

// Everything that goes wrong in this place for this reason counts together.
static ccv_nnc_sycl_failures_t& _ccv_nnc_sycl_failures(const std::string& reason)
{
	static std::mutex* const mutex = new std::mutex();
	static std::map<std::string, ccv_nnc_sycl_failures_t>* const failures = new std::map<std::string, ccv_nnc_sycl_failures_t>();
	std::lock_guard<std::mutex> lock(*mutex);
	const auto it = failures->find(reason);
	return it == failures->end() && failures->size() >= 256 ? (*failures)[""] : (*failures)[reason];
}

// Every error ends up here. Prints one line and returns the kind of error, unless the GPU is lost, which ends the process by default.
static int _ccv_nnc_sycl_report(const char* const where, const std::exception& e, const int device)
{
	int kind = ccv_nnc_sycl_error_kind(e.what());
	const char* const what = e.what();
	char prefix[32] = "";
	if (dynamic_cast<const std::bad_alloc*>(&e))
		kind = CCV_NNC_SYCL_ERROR_OUT_OF_HOST_MEMORY;
#ifdef HAVE_ONEDNN
	if (const dnnl::error* const error = dynamic_cast<const dnnl::error*>(&e))
	{
		snprintf(prefix, sizeof(prefix), "oneDNN error %d, ", (int)error->status);
		if (kind == CCV_NNC_SYCL_ERROR_OTHER && error->status == dnnl_out_of_memory)
			kind = CCV_NNC_SYCL_ERROR_OUT_OF_MEMORY;
	}
#endif
	// Whatever failed can be the consequence of a lost GPU without saying so, and only the driver knows which one it is.
	int lost_device = -1;
	for (const ccv_nnc_sycl_device_t* const sycl_device : _ccv_nnc_sycl_devices())
		if (lost_device != device && _ccv_nnc_sycl_is_lost(*sycl_device))
			lost_device = sycl_device->index;
	if (kind == CCV_NNC_SYCL_ERROR_DEVICE_LOST || lost_device >= 0)
	{
		kind = CCV_NNC_SYCL_ERROR_DEVICE_LOST;
		_ccv_nnc_sycl_device_lost(where, what, lost_device >= 0 ? lost_device : device);
	}
	static const char* const names[] = { "", "the GPU is lost, ", "out of memory, ", "out of device memory, ", "out of host memory, ", "out of resources, " };
	char suffix[96];
	if (_ccv_nnc_sycl_failures(std::string(where) + ": " + what).add(suffix, sizeof(suffix)))
		fprintf(stderr, "[ccv_nnc] %s: %s%s%s%s\n", where, names[kind], prefix, what, suffix);
	return kind;
}

int ccv_nnc_sycl_report(const char* const where, const std::exception& e)
{
	return _ccv_nnc_sycl_report(where, e, g_current_device);
}

// These functions return nothing, thus, this is the same as CUDA_ENFORCE: assert in debug build, carry on otherwise. A lack of memory is
// no mistake in the program, and neither is a lost GPU, hence, no assertion for these.
static void _ccv_nnc_sycl_error(const char* const function, const std::exception& e)
{
	const int kind = ccv_nnc_sycl_report(function, e);
	(void)kind;
	assert(kind != CCV_NNC_SYCL_ERROR_OTHER && "SYCL error");
}

#define SYCL_ENFORCE_BEGIN try {
#define SYCL_ENFORCE_END } catch (const std::exception& e) { _ccv_nnc_sycl_error(__func__, e); }

// MARK - Device Map

void cudevice(int device)
{
	if (device >= 0)
		g_current_device = _ccv_nnc_sycl_device_from_id(device);
}

void cusetdevicemap(const int* const device_map, const int size)
{
	assert(size <= CCV_NNC_SYCL_MAX_DEVICE);
	int i;
	for (i = 0; i < CCV_NNC_SYCL_MAX_DEVICE; i++)
		g_device_map[i] = 0, g_device_rmap[i] = 0;
	const int device_count = ccv_nnc_gpu_device_count();
	for (i = 0; i < size; i++)
	{
		if (device_map[i] < 0 || device_map[i] >= device_count)
		{
			fprintf(stderr, "[ccv_nnc] SYCL device permutation: there is no GPU %d, only %d\n", device_map[i], device_count);
			continue;
		}
		g_device_map[i] = device_map[i] + 1;
		g_device_rmap[device_map[i]] = i + 1;
	}
}

int ccv_nnc_gpu_device_count(void)
{
	return (int)_ccv_nnc_sycl_devices().size();
}

void cusetprofiler(int state)
{
	// Queues don't enable profiling, it makes every submission around 10 times slower. Use unitrace or onetrace.
}

// MARK - Memory Accounting

enum {
	CCV_NNC_SYCL_MEMORY_DEVICE,
	CCV_NNC_SYCL_MEMORY_HOST, // From cuhostalloc.
	CCV_NNC_SYCL_MEMORY_REGISTERED, // From curegister.
	CCV_NNC_SYCL_MEMORY_MANAGED, // From cumallocmanaged.
	CCV_NNC_SYCL_MEMORY_FAILED // From cumallocfailed.
};

struct ccv_nnc_sycl_memory_t {
	size_t size;
	int kind;
	int device;
	int refcount;
	uintptr_t base;
	size_t capacity; // Of the block on the device, that can be a bit more than the size.
	uint64_t version; // Changes whenever something writes to it. No two memories ever have the same one, also not one after the other.
	int is_internal; // Whether it is written without a change of the version: a workspace, or the copies of weights.
};

static std::mutex g_memory_mutex;
static uint64_t g_memory_version = 0; // The last one that was given away.

static std::map<uintptr_t, ccv_nnc_sycl_memory_t>& _ccv_nnc_sycl_memories(void)
{
	static std::map<uintptr_t, ccv_nnc_sycl_memory_t>* const memories = new std::map<uintptr_t, ccv_nnc_sycl_memory_t>();
	return *memories;
}

// SYCL cannot answer reliably which device owns a pointer (get_pointer_type also says device for memory of another context).
static bool _ccv_nnc_sycl_find_memory(const void* const ptr, ccv_nnc_sycl_memory_t* const memory)
{
	std::lock_guard<std::mutex> lock(g_memory_mutex);
	std::map<uintptr_t, ccv_nnc_sycl_memory_t>& memories = _ccv_nnc_sycl_memories();
	auto it = memories.upper_bound((uintptr_t)ptr);
	if (it == memories.begin())
		return false;
	--it;
	if ((uintptr_t)ptr - it->first >= it->second.size)
		return false;
	*memory = it->second;
	return true;
}

static void _ccv_nnc_sycl_add_memory(const void* const ptr, const size_t size, const int kind, const int device, const size_t capacity = 0)
{
	std::lock_guard<std::mutex> lock(g_memory_mutex);
	_ccv_nnc_sycl_memories()[(uintptr_t)ptr] = { size, kind, device, 1, (uintptr_t)ptr, ccv_max(size, capacity), ++g_memory_version, 0 };
}

static void _ccv_nnc_sycl_set_internal(const void* const ptr)
{
	std::lock_guard<std::mutex> lock(g_memory_mutex);
	std::map<uintptr_t, ccv_nnc_sycl_memory_t>& memories = _ccv_nnc_sycl_memories();
	const auto it = memories.find((uintptr_t)ptr);
	if (it != memories.end())
		it->second.is_internal = 1;
}

void ccv_nnc_sycl_written(const void* const ptr)
{
	std::lock_guard<std::mutex> lock(g_memory_mutex);
	std::map<uintptr_t, ccv_nnc_sycl_memory_t>& memories = _ccv_nnc_sycl_memories();
	auto it = memories.upper_bound((uintptr_t)ptr);
	if (it == memories.begin())
		return;
	--it;
	if ((uintptr_t)ptr - it->first < it->second.size)
		it->second.version = ++g_memory_version;
}

static bool _ccv_nnc_sycl_remove_memory(const void* const ptr, const int kind, ccv_nnc_sycl_memory_t* const memory)
{
	std::lock_guard<std::mutex> lock(g_memory_mutex);
	std::map<uintptr_t, ccv_nnc_sycl_memory_t>& memories = _ccv_nnc_sycl_memories();
	const auto it = memories.find((uintptr_t)ptr);
	if (it == memories.end() || it->second.kind != kind)
		return false;
	*memory = it->second;
	memories.erase(it);
	return true;
}

// MARK - Memory Pressure

struct ccv_nnc_sycl_pressure_handler_t {
	int device; // -1 for every device.
	cump_f func;
	void* context;
	int running;
	std::thread::id thread;
};

struct ccv_nnc_sycl_pressure_t {
	std::mutex mutex;
	std::condition_variable finished;
	std::vector<ccv_nnc_sycl_pressure_handler_t> handlers;
};

static ccv_nnc_sycl_pressure_t& _ccv_nnc_sycl_pressure(void)
{
	static ccv_nnc_sycl_pressure_t* const pressure = new ccv_nnc_sycl_pressure_t();
	return *pressure;
}

int curegmp(int device_id, cump_f func, void* const context)
{
	ccv_nnc_sycl_pressure_t& pressure = _ccv_nnc_sycl_pressure();
	const ccv_nnc_sycl_pressure_handler_t handler = { device_id < 0 ? -1 : _ccv_nnc_sycl_device_from_id(device_id), func, context, 0, std::thread::id() };
	std::lock_guard<std::mutex> lock(pressure.mutex);
	size_t i;
	for (i = 0; i < pressure.handlers.size(); i++)
		if (!pressure.handlers[i].func)
		{
			pressure.handlers[i] = handler;
			return (int)i;
		}
	pressure.handlers.push_back(handler);
	return (int)pressure.handlers.size() - 1;
}

// After this returns, the handler doesn't run anymore on any thread.
void cuunregmp(const int id)
{
	ccv_nnc_sycl_pressure_t& pressure = _ccv_nnc_sycl_pressure();
	std::unique_lock<std::mutex> lock(pressure.mutex);
	assert(id >= 0 && id < (int)pressure.handlers.size());
	pressure.finished.wait(lock, [&] { return !pressure.handlers[id].running || pressure.handlers[id].thread == std::this_thread::get_id(); });
	pressure.handlers[id].func = 0;
	pressure.handlers[id].context = 0;
}

// Handlers run without the mutex held. They wait for streams, and these can depend on a thread that runs out of memory too.
static void _ccv_nnc_sycl_trigger_pressure(const int device)
{
	ccv_nnc_sycl_pressure_t& pressure = _ccv_nnc_sycl_pressure();
	const std::thread::id thread = std::this_thread::get_id();
	const int device_id = _ccv_nnc_sycl_id_from_device(device);
	const int current_device = g_current_device;
	std::vector<size_t> others;
	std::unique_lock<std::mutex> lock(pressure.mutex);
	size_t i;
	for (i = 0; i < pressure.handlers.size(); i++)
	{
		const ccv_nnc_sycl_pressure_handler_t handler = pressure.handlers[i];
		if (!handler.func || (handler.device >= 0 && handler.device != device))
			continue;
		if (handler.running)
		{
			if (handler.thread != thread)
				others.push_back(i);
			continue;
		}
		pressure.handlers[i].running = 1;
		pressure.handlers[i].thread = thread;
		lock.unlock();
		handler.func(device_id, handler.context);
		lock.lock();
		pressure.handlers[i].running = 0;
		pressure.finished.notify_all();
	}
	// Another thread is about to free memory, that helps us too. This is bounded because that thread may wait for us.
	if (!others.empty())
		pressure.finished.wait_for(lock, std::chrono::seconds(2), [&] {
			for (const size_t other : others)
				if (pressure.handlers[other].running && pressure.handlers[other].thread != thread)
					return false;
			return true;
		});
	lock.unlock();
	g_current_device = current_device;
}

// MARK - Allocation

static size_t _ccv_nnc_sycl_reserved_memory(void)
{
	static const size_t reserved = [] {
		const char* const value = getenv("CCV_SYCL_RESERVED_MEMORY_MB");
		char* end = 0;
		const unsigned long long mb = value ? strtoull(value, &end, 10) : 0;
		return (size_t)(value && end != value ? mb : 256) << 20;
	}();
	return reserved;
}

// Allocating and freeing takes the driver 0.1 to 0.3ms for each block, whatever its size, and a request makes thousands of these. Hence,
// a block that is freed stays with us for a few seconds, and an allocation of about the same size gets it. This is what the pool can do:
// - It is free memory. Everything here that asks how much there is counts it, and it goes back to the driver, largest blocks first,
//   before an allocation fails.
// - Only what no kernel uses any more goes into it, cufree waits for the device before.
// - It never has more than a part of the memory of the device, and takes nothing while the device is almost full.
static constexpr size_t CCV_NNC_SYCL_DRIVER_POOL_SIZE = (size_t)4 << 20; // SYCL keeps some blocks up to this size on its own.
static constexpr std::chrono::seconds CCV_NNC_SYCL_POOL_DURATION(10); // Blocks that nobody asked for go back to the driver.
static constexpr std::chrono::seconds CCV_NNC_SYCL_HELD_DURATION(12);
static constexpr int CCV_NNC_SYCL_RETURNED_COUNT = 4;
static constexpr size_t CCV_NNC_SYCL_RETURNED_MAX_SIZE = (size_t)64 << 20;

static size_t _ccv_nnc_sycl_pool_limit(const ccv_nnc_sycl_device_t& device)
{
	static const long long limit = [] {
		const char* const value = getenv("CCV_SYCL_POOL_MEMORY_MB");
		char* end = 0;
		const long long mb = value ? strtoll(value, &end, 10) : 0;
		return value && end != value && mb >= 0 ? mb << 20 : -1;
	}();
	return limit >= 0 ? (size_t)limit : device.memory_size / 8;
}

// What nobody uses at this moment, not us, and no other process either. The functions from here on need alloc_mutex.
static size_t _ccv_nnc_sycl_unused_memory(const ccv_nnc_sycl_device_t& device)
{
	if (device.has_free_memory)
		return device.device.get_info<sycl::ext::intel::info::device::free_memory>();
	return device.memory_size - ccv_min(device.memory_size, device.allocated + device.pool.size);
}

// What an allocation can get, _ccv_nnc_sycl_malloc makes this true.
static size_t _ccv_nnc_sycl_free_memory(ccv_nnc_sycl_device_t& device)
{
	if (device.pool.held && std::chrono::steady_clock::now() - device.pool.held_since > CCV_NNC_SYCL_HELD_DURATION)
		device.pool.held = 0;
	return ccv_min(device.memory_size, _ccv_nnc_sycl_unused_memory(device) + device.pool.size + device.pool.held + device.weights_size);
}

static void _ccv_nnc_sycl_release(ccv_nnc_sycl_device_t& device, void* const ptr, const size_t capacity)
{
	// Not every driver listens to what we set in _ccv_nnc_sycl_environment. If another process allocates at the same moment, that looks as if
	// the driver kept the block. Thus, only check until it is clear that this driver gives blocks back.
	const bool is_checked = device.has_free_memory && capacity > CCV_NNC_SYCL_DRIVER_POOL_SIZE && device.pool.returned < CCV_NNC_SYCL_RETURNED_COUNT;
	const size_t before = is_checked ? _ccv_nnc_sycl_unused_memory(device) : 0;
	sycl::free(ptr, device.context);
	if (!is_checked)
		return;
	if (_ccv_nnc_sycl_unused_memory(device) < before + capacity / 2)
	{
		device.pool.held += capacity;
		device.pool.held_since = std::chrono::steady_clock::now();
		device.pool.returned = 0;
	} else if (!device.pool.held && capacity <= CCV_NNC_SYCL_RETURNED_MAX_SIZE) // It never keeps large ones, and none if it has enough.
		++device.pool.returned;
}

static void _ccv_nnc_sycl_pool_release(ccv_nnc_sycl_device_t& device, const std::multimap<size_t, ccv_nnc_sycl_pool_t::block_t>::iterator it)
{
	const size_t capacity = it->first;
	void* const ptr = it->second.ptr;
	device.pool.size -= capacity;
	device.pool.blocks.erase(it);
	_ccv_nnc_sycl_release(device, ptr, capacity);
}

// Gives the blocks back that nobody asked for in a while, an idle process shouldn't keep them.
struct ccv_nnc_sycl_trimmer_t {
	std::mutex mutex;
	std::condition_variable wake;
	bool has_blocks = false;
	std::atomic<int> is_ending{0}; // The driver goes away when the process exits, nothing can be freed after that.
	std::atomic<int> is_trimming{0}; // Whether it looks at the weight cache at this moment.
};

static ccv_nnc_sycl_trimmer_t& _ccv_nnc_sycl_trimmer(void)
{
	static ccv_nnc_sycl_trimmer_t* const trimmer = new ccv_nnc_sycl_trimmer_t();
	return *trimmer;
}

// Returns whether there are blocks left. Takes alloc_mutex on its own, and only for a few blocks at a time.
static bool _ccv_nnc_sycl_pool_trim(ccv_nnc_sycl_device_t& device)
{
	while (1)
	{
		std::lock_guard<std::mutex> lock(device.alloc_mutex);
		const auto now = std::chrono::steady_clock::now();
		int count = 0;
		auto it = device.pool.blocks.begin();
		while (it != device.pool.blocks.end() && count < 4)
		{
			const auto block = it++;
			if (now - block->second.freed < CCV_NNC_SYCL_POOL_DURATION)
				continue;
			if (_ccv_nnc_sycl_trimmer().is_ending)
				return false;
			_ccv_nnc_sycl_pool_release(device, block);
			++count;
		}
		if (it == device.pool.blocks.end())
			return !device.pool.blocks.empty();
	}
}

static bool _ccv_nnc_sycl_managed_pool_trim(ccv_nnc_sycl_device_t& device);
static bool _ccv_nnc_sycl_weights_trim(ccv_nnc_sycl_device_t& device);

static void _ccv_nnc_sycl_trimmer_run(void)
{
	ccv_nnc_sycl_trimmer_t& trimmer = _ccv_nnc_sycl_trimmer();
	while (1)
	{
		{
			std::unique_lock<std::mutex> lock(trimmer.mutex);
			trimmer.wake.wait(lock, [&] { return trimmer.has_blocks; });
			trimmer.has_blocks = false;
		}
		bool has_blocks = true;
		while (has_blocks)
		{
			std::this_thread::sleep_for(std::chrono::seconds(1));
			has_blocks = false;
			for (ccv_nnc_sycl_device_t* const device : _ccv_nnc_sycl_devices())
				try {
					has_blocks = _ccv_nnc_sycl_weights_trim(*device) || has_blocks;
					has_blocks = _ccv_nnc_sycl_pool_trim(*device) || has_blocks;
					has_blocks = _ccv_nnc_sycl_managed_pool_trim(*device) || has_blocks;
				} catch (const std::exception&) { // The device is lost. The next command finds out, and says so.
				}
		}
	}
}

static void _ccv_nnc_sycl_trimmer_start(void)
{
	(void)_ccv_nnc_sycl_trimmer();
	std::thread(_ccv_nnc_sycl_trimmer_run).detach();
	// This comes after the driver was loaded, thus, it runs before the driver goes away.
	atexit([] {
		_ccv_nnc_sycl_trimmer().is_ending = 1;
		int i;
		for (i = 0; i < 1000 && _ccv_nnc_sycl_trimmer().is_trimming; i++)
			usleep(1000);
		for (ccv_nnc_sycl_device_t* const device : _ccv_nnc_sycl_devices())
			for (i = 0; i < 1000; i++) // If it is about to free something, let it finish.
			{
				if (device->alloc_mutex.try_lock())
				{
					device->alloc_mutex.unlock();
					break;
				}
				usleep(1000);
			}
	});
}

static void _ccv_nnc_sycl_trimmer_wake(void)
{
	static std::once_flag once;
	std::call_once(once, _ccv_nnc_sycl_trimmer_start);
	ccv_nnc_sycl_trimmer_t& trimmer = _ccv_nnc_sycl_trimmer();
	std::lock_guard<std::mutex> lock(trimmer.mutex);
	trimmer.has_blocks = true;
	trimmer.wake.notify_one();
}

// Returns false if this block should go back to the driver.
static bool _ccv_nnc_sycl_pool_put(ccv_nnc_sycl_device_t& device, void* const ptr, const size_t capacity)
{
	const size_t limit = _ccv_nnc_sycl_pool_limit(device);
	// If the device is almost full, somebody may wait for this memory, that can be another process.
	if (capacity > limit || _ccv_nnc_sycl_unused_memory(device) < device.memory_size / 8)
		return false;
	// Many small blocks save more time than a few large ones.
	while (device.pool.size + capacity > limit)
	{
		const auto largest = std::prev(device.pool.blocks.end());
		if (largest->first <= capacity)
			return false;
		_ccv_nnc_sycl_pool_release(device, largest);
	}
	const bool was_empty = device.pool.blocks.empty();
	device.pool.blocks.insert({ capacity, { ptr, std::chrono::steady_clock::now() } });
	device.pool.size += capacity;
	if (was_empty)
		_ccv_nnc_sycl_trimmer_wake();
	return true;
}

// The smallest block that is large enough, unless that wastes more than an eighth of what was asked for. Nobody can use what is wasted as
// long as the block is in use, thus, all of them together don't waste more than 1/256 of the device. Of several blocks, take the last one
// that was freed, the others can go back to the driver then.
static void* _ccv_nnc_sycl_pool_take(ccv_nnc_sycl_device_t& device, const size_t size, size_t* const capacity)
{
	auto it = device.pool.blocks.lower_bound(size);
	if (it == device.pool.blocks.end() || it->first - size > size / 8 || (it->first > size && device.pool.wasted + it->first - size > device.memory_size / 256))
		return 0;
	device.pool.wasted += it->first - size;
	it = std::prev(device.pool.blocks.upper_bound(it->first));
	void* const ptr = it->second.ptr;
	*capacity = it->first;
	device.pool.size -= it->first;
	device.pool.blocks.erase(it);
	return ptr;
}

// The driver happily allocates more than the device has. Everything then pages through system memory and runs around 70 times
// slower, therefore, we have to say no. This only says no after the pool and the weight cache are empty.
static bool _ccv_nnc_sycl_weights_evict(ccv_nnc_sycl_device_t& device, const std::chrono::steady_clock::duration unused);

static void* _ccv_nnc_sycl_malloc(const int device, const size_t size, size_t* const free_size, const bool is_weights = false)
{
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	const size_t reserved = _ccv_nnc_sycl_reserved_memory();
	const auto is_enough = [&](const size_t available) { return available >= size && available - size >= reserved; };
	bool has_weights = !is_weights; // Whether the weight cache can give something back. It must not do that for itself.
	void* ptr = 0;
	size_t capacity = size;
	{
		std::unique_lock<std::mutex> lock(sycl_device.alloc_mutex);
		if (is_enough(_ccv_nnc_sycl_free_memory(sycl_device)))
			ptr = _ccv_nnc_sycl_pool_take(sycl_device, size, &capacity);
		if (!ptr)
		{
			while (1)
			{
				if (!is_enough(*free_size = _ccv_nnc_sycl_unused_memory(sycl_device)))
				{
					if (!sycl_device.pool.blocks.empty())
					{
						_ccv_nnc_sycl_pool_release(sycl_device, std::prev(sycl_device.pool.blocks.end()));
						continue;
					}
					if (has_weights && sycl_device.weights_size)
					{
						lock.unlock(); // This waits for the device.
						has_weights = _ccv_nnc_sycl_weights_evict(sycl_device, std::chrono::steady_clock::duration::zero());
						lock.lock();
						continue;
					}
					const size_t with_held = _ccv_nnc_sycl_free_memory(sycl_device); // The weight cache has nothing more to give.
					if (is_weights || !sycl_device.pool.held || !is_enough(with_held - ccv_min(with_held, sycl_device.weights_size.load())))
						return 0;
					static std::atomic<int> reported(0);
					if (!reported.exchange(1))
						fprintf(stderr, "[ccv_nnc] the driver keeps %.1f MiB that are freed already, waiting for these (NEOReadDebugKeys=1 ExperimentalEnableDeviceAllocationCache=0 turns that off)\n", sycl_device.pool.held / 1048576.);
					lock.unlock();
					usleep(5000);
					lock.lock();
					continue;
				}
				try {
					ptr = sycl::malloc_device(size, sycl_device.device, sycl_device.context);
				} catch (const sycl::exception& e) {
					if (ccv_nnc_sycl_error_kind(e.what()) == CCV_NNC_SYCL_ERROR_DEVICE_LOST)
						throw;
				}
				if (ptr)
				{
					if (sycl_device.pool.held && _ccv_nnc_sycl_unused_memory(sycl_device) + size / 2 > *free_size) // We got what it held.
						sycl_device.pool.held -= ccv_min(sycl_device.pool.held, size);
					break;
				}
				// The driver says no although there is enough. Try again with everything that can be freed. This starts over with how much
				// is free, since other threads allocate while the mutex is not held.
				if (sycl_device.pool.blocks.empty())
				{
					if (!has_weights || !sycl_device.weights_size)
						return 0;
					lock.unlock();
					has_weights = _ccv_nnc_sycl_weights_evict(sycl_device, std::chrono::steady_clock::duration::zero());
					lock.lock();
				}
				while (!sycl_device.pool.blocks.empty())
					_ccv_nnc_sycl_pool_release(sycl_device, sycl_device.pool.blocks.begin());
			}
		}
		sycl_device.allocated += capacity;
	}
	_ccv_nnc_sycl_add_memory(ptr, size, CCV_NNC_SYCL_MEMORY_DEVICE, device, capacity);
	return ptr;
}

// Call this when the device doesn't use the memory any more.
static void _ccv_nnc_sycl_free(ccv_nnc_sycl_device_t& device, void* const ptr, const ccv_nnc_sycl_memory_t& memory)
{
	std::lock_guard<std::mutex> lock(device.alloc_mutex);
	device.allocated -= memory.capacity;
	device.pool.wasted -= memory.capacity - memory.size;
	if (!_ccv_nnc_sycl_pool_put(device, ptr, memory.capacity))
		_ccv_nnc_sycl_release(device, ptr, memory.capacity);
}

// MARK - Weight Cache

// Not every kernel can use the weights as they are: palettized ones have to be decoded, and most convolutions want another layout. This
// keeps the result, so the next command with the same weights doesn't have to do that again. Nothing tells which tensor is a weight, and
// when it changes. But everything that writes to a device goes through a few places: the outputs of commands, the copies, the reads from
// files, the decoders for C, and cufree. Thus, this is what makes sure that a copy is current:
// - Each memory has a version, and whatever writes to any part of it gives it a new one, see ccv_nnc_sycl_written. A copy is for one
//   version. New memory has a new version too, hence, it can have the address of one that is freed.
// - If a write and a read are in order on the device, then they are submitted in this order, otherwise nothing could wait for the first
//   one. This is why the version can change on the host, while the write is still in a queue.
// - A workspace, or the ring for the managed memory, is written all the time without a new version. Nothing in there gets a copy.
// Only what is used again and again without a write in between gets a copy, see _ccv_nnc_sycl_weights_is_worth. Activations are written
// before each use. The copies are free memory: everything that asks how much there is counts them, they go away before an allocation fails,
// and there are no new ones unless enough is left for the activations.
// A kernel may still use a copy that nobody can find any more, therefore, its place is only free after the device was waited for.

enum {
	CCV_NNC_SYCL_WEIGHTS_ALIGNMENT = 4096
};

static constexpr size_t CCV_NNC_SYCL_WEIGHTS_SLAB_SIZE = (size_t)128 << 20; // To allocate each copy takes longer than to prepare it.
static constexpr std::chrono::seconds CCV_NNC_SYCL_WEIGHTS_DURATION(30); // Copies that nobody used go away.
static constexpr std::chrono::seconds CCV_NNC_SYCL_WEIGHTS_OLD_DURATION(10); // These go if there is no space for others.
static constexpr std::chrono::seconds CCV_NNC_SYCL_WEIGHTS_PAUSE(5); // After all of them had to go.

struct ccv_nnc_sycl_slab_t {
	ccv_nnc_sycl_device_t* device;
	uint8_t* data;
	size_t size;
	std::map<size_t, size_t> used; // The size of each copy, by the offset.
};

struct ccv_nnc_sycl_copy_t {
	ccv_nnc_sycl_slab_t* slab;
	size_t offset;
	int pins; // How many commands use this that are not submitted yet.
	int is_written; // Whether everything that prepares it is submitted. Only the one that does that can use it before.
	int is_ready; // Whether that is known to be finished, otherwise, look at the event.
	const sycl::queue* queue;
	sycl::event ready;
	std::chrono::steady_clock::time_point used; // The last time.
	int is_retired; // Whether nobody can find it any more.
	uint64_t retired; // Nothing that uses it is submitted after this point of the sequence.
};

// Something that commands read as a weight.
struct ccv_nnc_sycl_source_t {
	uintptr_t data;
	std::string key;
	uint64_t version;
	std::chrono::steady_clock::time_point uses[2]; // When the last two uses of this version were submitted, 0 if there were none.
	ccv_nnc_sycl_copy_t* copy; // 0 if there is none.
};

struct ccv_nnc_sycl_weights_t {
	std::mutex mutex; // Of the other ones, alloc_mutex and g_memory_mutex can be locked while this is held, but not the other way around.
	std::unordered_map<uintptr_t, std::vector<ccv_nnc_sycl_source_t>> sources; // By the memory they are in.
	std::vector<ccv_nnc_sycl_slab_t*> slabs;
	std::vector<ccv_nnc_sycl_copy_t*> retired;
	uint64_t sequence = 0;
	size_t hit_count = 0;
	size_t new_count = 0;
};

static thread_local int g_weights_pins = 0; // Of the command on this thread.

static ccv_nnc_sycl_weights_t& _ccv_nnc_sycl_weights(void)
{
	static ccv_nnc_sycl_weights_t* const weights = new ccv_nnc_sycl_weights_t();
	return *weights;
}

static size_t _ccv_nnc_sycl_weights_limit(const ccv_nnc_sycl_device_t& device)
{
	static const long long limit = [] {
		const char* const value = getenv("CCV_SYCL_WEIGHT_CACHE_MEMORY_MB");
		char* end = 0;
		const long long mb = value ? strtoll(value, &end, 10) : 0;
		return value && end != value && mb >= 0 ? mb << 20 : -1;
	}();
	return limit >= 0 ? (size_t)limit : device.memory_size / 3;
}

static std::atomic<int> g_weights_is_eager(0);

// Whether these weights should get a copy at this use. It saves the time to prepare them at every use from here on, and takes memory all the
// time. To prepare them is about as fast as the memory of the device, whatever the format is: 3.4 to 5.6ms for each GiB of the result for a
// palette, 4 to 6.5ms for row-wise int8, 6 to 9ms for a convolution, plus 1.5 to 3us (measured on Arc Pro B60). Thus, what matters is how
// often they are used. A copy has to save 1% of the time for each GiB, with that, 1 GiB is worth it if it is used every 0.54s: the steps of
// SD 1.5 and SDXL are faster than that. A text encoder runs once or twice for an image, and the weights of a large model that takes a second
// for a step would need a third of the device to save 2%. With 0.75% or 2%, the same models have copies.
// This looks at the last three uses, since two of them can be the two prompts of an image. The host can be some steps ahead of the device, how
// far they are apart then tells nothing. Hence, nothing is decided before somebody waited after the last one. With several streams, that may
// have been for another one: this is a guess about time, the results don't depend on it.
static bool _ccv_nnc_sycl_weights_is_worth(const ccv_nnc_sycl_device_t& device, const ccv_nnc_sycl_source_t& source, const std::chrono::steady_clock::time_point now, const size_t size)
{
	const std::chrono::steady_clock::time_point never;
	if (g_weights_is_eager.load(std::memory_order_relaxed))
		return source.uses[1] != never;
	const double saved = 2.5e-6 + size / 200e9;
	const std::chrono::duration<double> interval(saved / (0.01 * size / (1 << 30)));
	return source.uses[0] != never && device.finished.load() > source.uses[1] && now - source.uses[0] <= 2 * interval;
}

// These all need the mutex of the cache.
static void _ccv_nnc_sycl_weights_retire(ccv_nnc_sycl_weights_t& weights, ccv_nnc_sycl_copy_t* const copy)
{
	weights.retired.push_back(copy);
	copy->is_retired = 1;
	copy->retired = copy->pins ? UINT64_MAX : ++weights.sequence;
}

// Returns whether there are any that nobody used for this long.
static bool _ccv_nnc_sycl_weights_retire_unused(ccv_nnc_sycl_weights_t& weights, const ccv_nnc_sycl_device_t& device, const std::chrono::steady_clock::duration unused)
{
	const auto now = std::chrono::steady_clock::now();
	bool is_found = false;
	for (auto& sources : weights.sources)
		for (ccv_nnc_sycl_source_t& source : sources.second)
			if (source.copy && source.copy->slab->device == &device && !source.copy->pins && now - source.copy->used >= unused)
			{
				_ccv_nnc_sycl_weights_retire(weights, source.copy);
				source.copy = 0;
				is_found = true;
			}
	return is_found;
}

// Somebody waited for the device after this point of the sequence.
static void _ccv_nnc_sycl_weights_collect(ccv_nnc_sycl_weights_t& weights, ccv_nnc_sycl_device_t& device, const uint64_t sequence)
{
	size_t i = 0;
	while (i < weights.retired.size())
	{
		ccv_nnc_sycl_copy_t* const copy = weights.retired[i];
		ccv_nnc_sycl_slab_t* const slab = copy->slab;
		if (slab->device != &device || copy->retired > sequence)
		{
			++i;
			continue;
		}
		weights.retired[i] = weights.retired.back();
		weights.retired.pop_back();
		slab->used.erase(copy->offset);
		delete copy;
		if (!slab->used.empty())
			continue;
		weights.slabs.erase(std::find(weights.slabs.begin(), weights.slabs.end(), slab));
		device.weights_size -= slab->size;
		uint8_t* const data = slab->data;
		delete slab;
		ccv_nnc_sycl_memory_t memory;
		if (_ccv_nnc_sycl_remove_memory(data, CCV_NNC_SYCL_MEMORY_DEVICE, &memory))
			_ccv_nnc_sycl_free(device, data, memory);
	}
}

static size_t _ccv_nnc_sycl_activation_memory(void);

// Returns 0 if there is no space.
static ccv_nnc_sycl_copy_t* _ccv_nnc_sycl_weights_reserve(ccv_nnc_sycl_weights_t& weights, ccv_nnc_sycl_device_t& device, const size_t copy_size)
{
	const size_t size = (copy_size + CCV_NNC_SYCL_WEIGHTS_ALIGNMENT - 1) & ~(size_t)(CCV_NNC_SYCL_WEIGHTS_ALIGNMENT - 1);
	ccv_nnc_sycl_slab_t* slab = 0;
	size_t offset = 0;
	for (ccv_nnc_sycl_slab_t* const other : weights.slabs)
	{
		if (other->device != &device)
			continue;
		offset = 0;
		for (const auto& used : other->used)
		{
			if (used.first - offset >= size)
				break;
			offset = used.first + used.second;
		}
		if (offset + size <= other->size)
		{
			slab = other;
			break;
		}
	}
	if (!slab)
	{
		const size_t limit = _ccv_nnc_sycl_weights_limit(device);
		const size_t weights_size = device.weights_size;
		if (weights_size >= limit || limit - weights_size < size)
			return 0;
		const size_t slab_size = ccv_max(size, ccv_min(limit - weights_size, CCV_NNC_SYCL_WEIGHTS_SLAB_SIZE));
		{
			std::lock_guard<std::mutex> lock(device.alloc_mutex);
			if (_ccv_nnc_sycl_unused_memory(device) + device.pool.size < slab_size + _ccv_nnc_sycl_reserved_memory() + _ccv_nnc_sycl_activation_memory())
				return 0;
		}
		size_t free_size;
		uint8_t* const data = (uint8_t*)_ccv_nnc_sycl_malloc(device.index, slab_size, &free_size, true);
		if (!data)
			return 0;
		_ccv_nnc_sycl_set_internal(data);
		slab = new ccv_nnc_sycl_slab_t{ &device, data, slab_size, {} };
		weights.slabs.push_back(slab);
		device.weights_size += slab_size;
		offset = 0;
		_ccv_nnc_sycl_trimmer_wake();
	}
	slab->used[offset] = size;
	ccv_nnc_sycl_copy_t* const copy = new ccv_nnc_sycl_copy_t();
	copy->slab = slab;
	copy->offset = offset;
	return copy;
}

// The ones that nobody used for this long go back to the device, 0 for all of them. Returns whether it got something. This waits for the
// device, call it without any mutex.
static bool _ccv_nnc_sycl_weights_evict(ccv_nnc_sycl_device_t& device, const std::chrono::steady_clock::duration unused)
{
	ccv_nnc_sycl_weights_t& weights = _ccv_nnc_sycl_weights();
	const size_t size = device.weights_size;
	const bool is_all = unused == std::chrono::steady_clock::duration::zero();
	int i;
	for (i = 0; device.weights_size && i < 500; i++)
	{
		if (i > 0) // Another thread is about to submit a command that uses some of them.
			usleep(1000);
		uint64_t sequence;
		{
			std::lock_guard<std::mutex> lock(weights.mutex);
			if (is_all)
				device.weights_paused = std::chrono::steady_clock::now() + CCV_NNC_SYCL_WEIGHTS_PAUSE;
			(void)_ccv_nnc_sycl_weights_retire_unused(weights, device, unused);
			sequence = weights.sequence;
		}
		_ccv_nnc_sycl_device_wait(device);
		{
			std::lock_guard<std::mutex> lock(weights.mutex);
			_ccv_nnc_sycl_weights_collect(weights, device, sequence);
		}
		if (!is_all || device.weights_pins <= g_weights_pins)
			break;
	}
	return device.weights_size < size;
}

// Returns whether there is still something in the cache. This is on the thread of the trimmer, and doesn't wait for the device.
static bool _ccv_nnc_sycl_weights_trim(ccv_nnc_sycl_device_t& device)
{
	ccv_nnc_sycl_trimmer_t& trimmer = _ccv_nnc_sycl_trimmer();
	const struct trimming_t {
		std::atomic<int>& is_trimming;
		explicit trimming_t(std::atomic<int>& is_trimming) : is_trimming(is_trimming) { is_trimming = 1; }
		~trimming_t() { is_trimming = 0; }
	} trimming(trimmer.is_trimming);
	if (trimmer.is_ending || !device.weights_size)
		return false;
	ccv_nnc_sycl_weights_t& weights = _ccv_nnc_sycl_weights();
	uint64_t sequence;
	{
		std::lock_guard<std::mutex> lock(weights.mutex);
		(void)_ccv_nnc_sycl_weights_retire_unused(weights, device, CCV_NNC_SYCL_WEIGHTS_DURATION);
		if (weights.retired.empty())
			return true;
		sequence = weights.sequence;
	}
	std::vector<sycl::queue> queues;
	{
		std::lock_guard<std::mutex> lock(device.queues_mutex);
		queues = device.queues;
	}
	for (const sycl::queue& queue : queues)
		if (!queue.ext_oneapi_empty())
			return true;
	std::lock_guard<std::mutex> lock(weights.mutex);
	_ccv_nnc_sycl_weights_collect(weights, device, sequence);
	return device.weights_size > 0;
}

// Before this memory is freed. Wait for the device after this, then call the one below.
static uint64_t _ccv_nnc_sycl_weights_remove(const uintptr_t base)
{
	ccv_nnc_sycl_weights_t& weights = _ccv_nnc_sycl_weights();
	std::lock_guard<std::mutex> lock(weights.mutex);
	const auto found = weights.sources.find(base);
	if (found != weights.sources.end())
	{
		for (const ccv_nnc_sycl_source_t& source : found->second)
			if (source.copy)
				_ccv_nnc_sycl_weights_retire(weights, source.copy);
		weights.sources.erase(found);
	}
	return weights.sequence;
}

static void _ccv_nnc_sycl_weights_finish(ccv_nnc_sycl_device_t& device, const uint64_t sequence)
{
	ccv_nnc_sycl_weights_t& weights = _ccv_nnc_sycl_weights();
	std::lock_guard<std::mutex> lock(weights.mutex);
	_ccv_nnc_sycl_weights_collect(weights, device, sequence);
}

uint8_t* ccv_nnc_sycl_weight_t::find(const ccv_nnc_stream_context_t* const stream_context, const void* const source, const std::string& key, const size_t size)
{
	assert(!copy);
	ccv_nnc_sycl_memory_t memory;
	if (!size || !_ccv_nnc_sycl_find_memory(source, &memory) || memory.kind != CCV_NNC_SYCL_MEMORY_DEVICE || memory.is_internal)
		return 0;
	ccv_nnc_sycl_device_t& device = _ccv_nnc_sycl_device(memory.device);
	if (!_ccv_nnc_sycl_weights_limit(device))
		return 0;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	ccv_nnc_sycl_weights_t& weights = _ccv_nnc_sycl_weights();
	std::unique_lock<std::mutex> lock(weights.mutex);
	const auto now = std::chrono::steady_clock::now();
	std::vector<ccv_nnc_sycl_source_t>& sources = weights.sources[memory.base];
	auto it = std::find_if(sources.begin(), sources.end(), [&](const ccv_nnc_sycl_source_t& other) { return other.data == (uintptr_t)source && other.key == key; });
	if (it == sources.end())
		it = sources.insert(it, { (uintptr_t)source, key, memory.version, {}, 0 });
	if (it->version != memory.version)
	{
		if (it->copy)
			_ccv_nnc_sycl_weights_retire(weights, it->copy);
		*it = { (uintptr_t)source, key, memory.version, {}, 0 };
	}
	const bool is_worth = _ccv_nnc_sycl_weights_is_worth(device, *it, now, size);
	it->uses[0] = it->uses[1];
	it->uses[1] = now;
	sycl::event ready;
	bool has_to_wait = false;
	if (it->copy)
	{
		if (!it->copy->is_written) // Another thread is about to do that.
			return 0;
		if (!it->copy->is_ready)
			it->copy->is_ready = it->copy->ready.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
		if (!it->copy->is_ready && it->copy->queue != &queue) // If this is a new queue at the address of an old one, then the old one was finished.
			has_to_wait = true, ready = it->copy->ready;
		++weights.hit_count;
	} else {
		if (!is_worth || now < device.weights_paused)
			return 0;
		it->copy = _ccv_nnc_sycl_weights_reserve(weights, device, size);
		if (!it->copy)
		{
			device.weights_paused = now + std::chrono::seconds(1); // Don't try this for every command.
			for (const auto& others : weights.sources)
				for (const ccv_nnc_sycl_source_t& other : others.second)
					if (other.copy && other.copy->slab->device == &device && now - other.copy->used >= CCV_NNC_SYCL_WEIGHTS_OLD_DURATION)
					{
						device.weights_paused = now;
						lock.unlock();
						(void)_ccv_nnc_sycl_weights_evict(device, CCV_NNC_SYCL_WEIGHTS_OLD_DURATION);
						return 0; // There is space the next time.
					}
			return 0;
		}
		is_new = true;
		++weights.new_count;
	}
	copy = it->copy;
	copy->used = now;
	++copy->pins;
	++device.weights_pins;
	++g_weights_pins;
	uint8_t* const data = copy->slab->data + copy->offset;
	lock.unlock();
	if (has_to_wait)
		(void)queue.ext_oneapi_submit_barrier({ ready });
	return data;
}

void ccv_nnc_sycl_weight_t::set_ready(const ccv_nnc_stream_context_t* const stream_context)
{
	if (!copy || !is_new)
		return;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	const sycl::event ready = queue.ext_oneapi_submit_barrier();
	std::lock_guard<std::mutex> lock(_ccv_nnc_sycl_weights().mutex);
	copy->queue = &queue;
	copy->ready = ready;
	copy->is_written = 1;
	is_new = false;
}

ccv_nnc_sycl_weight_t::~ccv_nnc_sycl_weight_t()
{
	if (!copy)
		return;
	ccv_nnc_sycl_weights_t& weights = _ccv_nnc_sycl_weights();
	std::lock_guard<std::mutex> lock(weights.mutex);
	--copy->pins;
	--copy->slab->device->weights_pins;
	--g_weights_pins;
	if (copy->is_retired)
	{
		if (!copy->pins)
			copy->retired = ++weights.sequence;
	} else if (is_new) { // The command failed before it was prepared.
		for (auto& sources : weights.sources)
			for (ccv_nnc_sycl_source_t& source : sources.second)
				if (source.copy == copy)
					source.copy = 0;
		_ccv_nnc_sycl_weights_retire(weights, copy);
	}
}

// For tests: the memory it takes, and how often something was found or prepared since the process started (on all devices).
extern "C" void ccv_nnc_sycl_weight_cache_info(const int device_id, size_t* const size, size_t* const hit_count, size_t* const new_count)
{
	const int device = _ccv_nnc_sycl_device_from_id(device_id);
	*size = device >= 0 && device < (int)_ccv_nnc_sycl_devices().size() ? _ccv_nnc_sycl_devices()[device]->weights_size.load() : 0;
	ccv_nnc_sycl_weights_t& weights = _ccv_nnc_sycl_weights();
	std::lock_guard<std::mutex> lock(weights.mutex);
	*hit_count = weights.hit_count;
	*new_count = weights.new_count;
}

// For tests: whether everything that is used for the second time gets a copy, whatever it saves, and without waiting for the device.
extern "C" void ccv_nnc_sycl_weight_cache_set_eager(const int is_eager)
{
	g_weights_is_eager = is_eager;
}

// MARK - Host Copies

// One thread copies 13 to 18GB/s from the page cache, and the device can take 26GB/s (measured on Arc Pro B60 with PCIe 5.0 x8). 4 threads
// are enough to keep it busy, more only take the processors from somebody else. The helpers never call SYCL, thus, they are no problem when
// the process exits, and they go away when nobody needed them for a second.
enum {
	CCV_NNC_SYCL_HOST_COPY_THREADS = 4, // With the one that calls.
	CCV_NNC_SYCL_HOST_COPY_SIZE = 512 * 1024 // What a thread takes at a time.
};

struct ccv_nnc_sycl_host_copy_t {
	const std::function<void(const size_t)>& run;
	const size_t count;
	size_t next; // The first one that nobody has started.
	size_t finished;
	std::exception_ptr error; // The first one.
};

struct ccv_nnc_sycl_host_copies_t {
	std::mutex mutex;
	std::condition_variable work;
	std::condition_variable finished;
	std::vector<ccv_nnc_sycl_host_copy_t*> copies; // The ones that have something left to start.
	int helpers = 0;
};

static ccv_nnc_sycl_host_copies_t& _ccv_nnc_sycl_host_copies(void)
{
	static ccv_nnc_sycl_host_copies_t* const copies = new ccv_nnc_sycl_host_copies_t();
	return *copies;
}

// Works on this copy until everything is started. It can be gone once all of it is finished and the mutex is not held.
static void _ccv_nnc_sycl_host_copy_run(ccv_nnc_sycl_host_copies_t& copies, ccv_nnc_sycl_host_copy_t& copy, std::unique_lock<std::mutex>& lock)
{
	while (copy.next < copy.count)
	{
		const size_t i = copy.next++;
		if (copy.next == copy.count)
			copies.copies.erase(std::find(copies.copies.begin(), copies.copies.end(), &copy));
		lock.unlock();
		std::exception_ptr error;
		try {
			copy.run(i);
		} catch (...) {
			error = std::current_exception();
		}
		lock.lock();
		if (error && !copy.error)
			copy.error = error;
		if (++copy.finished == copy.count)
			copies.finished.notify_all();
	}
}

static void _ccv_nnc_sycl_host_copy_help(void)
{
	ccv_nnc_sycl_host_copies_t& copies = _ccv_nnc_sycl_host_copies();
	std::unique_lock<std::mutex> lock(copies.mutex);
	while (copies.work.wait_for(lock, std::chrono::seconds(1), [&] { return !copies.copies.empty(); }))
		_ccv_nnc_sycl_host_copy_run(copies, *copies.copies.front(), lock);
	--copies.helpers;
}

// Calls copy(offset, size) for all parts of this size, on several threads and in any order. Returns when all of them did.
template<typename Copy>
static void _ccv_nnc_sycl_host_copy(const size_t size, const Copy copy)
{
	const size_t count = (size + CCV_NNC_SYCL_HOST_COPY_SIZE - 1) / CCV_NNC_SYCL_HOST_COPY_SIZE;
	if (count <= 1)
	{
		copy(0, size);
		return;
	}
	const std::function<void(const size_t)> run = [&](const size_t i) {
		const size_t offset = i * CCV_NNC_SYCL_HOST_COPY_SIZE;
		copy(offset, ccv_min(size - offset, (size_t)CCV_NNC_SYCL_HOST_COPY_SIZE));
	};
	static const int max_helpers = ccv_min((int)CCV_NNC_SYCL_HOST_COPY_THREADS, ccv_max((int)std::thread::hardware_concurrency() / 2, 1)) - 1;
	ccv_nnc_sycl_host_copies_t& copies = _ccv_nnc_sycl_host_copies();
	ccv_nnc_sycl_host_copy_t host_copy = { run, count, 0, 0, 0 };
	std::unique_lock<std::mutex> lock(copies.mutex);
	copies.copies.push_back(&host_copy);
	try {
		for (; copies.helpers < ccv_min(max_helpers, (int)ccv_min(count, (size_t)INT_MAX) - 1); ++copies.helpers)
			std::thread(_ccv_nnc_sycl_host_copy_help).detach();
	} catch (const std::system_error&) { // There can be no more threads, it works with fewer.
	}
	copies.work.notify_all();
	_ccv_nnc_sycl_host_copy_run(copies, host_copy, lock);
	copies.finished.wait(lock, [&] { return host_copy.finished == count; });
	lock.unlock();
	if (host_copy.error)
		std::rethrow_exception(host_copy.error);
}

// MARK - Managed Memory

// The weights of a model that doesn't fit, or shouldn't take all the memory of the device. This is pinned host memory, and each
// command that reads it does so from a copy on the device, see ccv_nnc_sycl_managed_scope_t. The copies share one allocation on the
// device that is used as a ring: a new one replaces the oldest ones. No thread waits for this. The copy starts once the last kernel
// that reads what was there before is done, and the kernel that needs it starts once the copy is done. As the host submits far ahead,
// the device computes with the weights of one layer while these for the next layers arrive.
//
// Shared memory from SYCL is no alternative: it migrates page by page when a kernel touches it, a prefetch does nothing, and there
// cannot be more of it than the device has memory. The host memory can be read by the kernels too, at the speed of PCIe, that is what
// happens when there is no space for a copy.

enum {
	CCV_NNC_SYCL_MANAGED_ALIGNMENT = 4096,
	CCV_NNC_SYCL_MANAGED_MIN_SIZE = 1024 * 1024, // Smaller ones are better off on the device.
	CCV_NNC_SYCL_HOST_POOL_SIZE = 2 * 1024 * 1024 // Up to this size, the driver takes host memory from a pool that all devices share.
};

static constexpr size_t CCV_NNC_SYCL_MANAGED_HOST_RESERVED_SIZE = (size_t)4 << 30; // Leave this to everybody else on this machine.
static constexpr size_t CCV_NNC_SYCL_MANAGED_DEVICE_RESERVED_SIZE = (size_t)1 << 30; // For the workspaces of the commands to come.

static std::atomic<int> g_managed_count(0);

static size_t _ccv_nnc_sycl_managed_align(const size_t size)
{
	return (size + CCV_NNC_SYCL_MANAGED_ALIGNMENT - 1) & ~(size_t)(CCV_NNC_SYCL_MANAGED_ALIGNMENT - 1);
}

// How much memory of the device the copies can take. There is no managed memory if this is 0.
static size_t _ccv_nnc_sycl_offload_budget(void)
{
	static const size_t budget = [] {
		const char* const value = getenv("CCV_SYCL_OFFLOAD_MEMORY_MB");
		char* end = 0;
		const unsigned long long mb = value ? strtoull(value, &end, 10) : 0;
		return (size_t)(value && end != value ? mb : 1024) << 20;
	}();
	return budget;
}

static size_t _ccv_nnc_sycl_available_host_memory(void)
{
	FILE* const file = fopen("/proc/meminfo", "r");
	if (!file)
		return SIZE_MAX;
	size_t available = SIZE_MAX;
	char line[256];
	unsigned long long kb;
	while (fgets(line, sizeof(line), file))
		if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
		{
			available = (size_t)kb << 10;
			break;
		}
	fclose(file);
	return available;
}

// Allocating managed memory costs more than its own time. The driver wants pages of 4MiB from the kernel, which drops the page cache until
// there are enough of them: up to 30GiB for a model with 6GiB. That can be the file of the model, and then each request reads it from the
// disk again. Hence, managed memory that is freed also stays in a pool, for the same weights of the next request.
static std::chrono::seconds _ccv_nnc_sycl_managed_pool_duration(void)
{
	static const long long seconds = [] {
		const char* const value = getenv("CCV_SYCL_OFFLOAD_POOL_SECONDS");
		char* end = 0;
		const long long seconds = value ? strtoll(value, &end, 10) : 0;
		return value && end != value && seconds >= 0 ? ccv_min(seconds, 86400ll) : 300ll; // Somebody looks at the image before the next request.
	}();
	return std::chrono::seconds(seconds);
}

static void _ccv_nnc_sycl_managed_pool_release(ccv_nnc_sycl_device_t& device, const std::multimap<size_t, ccv_nnc_sycl_pool_t::block_t>::iterator it)
{
	void* const ptr = it->second.ptr;
	device.managed_pool.size -= it->first;
	device.managed_pool.blocks.erase(it);
	sycl::free(ptr, device.context);
}

static bool _ccv_nnc_sycl_managed_pool_trim(ccv_nnc_sycl_device_t& device)
{
	const auto now = std::chrono::steady_clock::now();
	while (1)
	{
		std::lock_guard<std::mutex> lock(device.alloc_mutex); // Only for one of them, others want to allocate too.
		std::multimap<size_t, ccv_nnc_sycl_pool_t::block_t>& blocks = device.managed_pool.blocks;
		if (blocks.empty() || _ccv_nnc_sycl_trimmer().is_ending)
			return false;
		const bool is_needed = _ccv_nnc_sycl_available_host_memory() < CCV_NNC_SYCL_MANAGED_HOST_RESERVED_SIZE; // By somebody else.
		const auto it = std::find_if(blocks.begin(), blocks.end(), [&](const auto& block) { return is_needed || now - block.second.freed >= _ccv_nnc_sycl_managed_pool_duration(); });
		if (it == blocks.end())
			return true;
		_ccv_nnc_sycl_managed_pool_release(device, it);
	}
}

// What is available after the pools gave back what they have to for this much.
static size_t _ccv_nnc_sycl_available_host_memory(const size_t size)
{
	size_t available = _ccv_nnc_sycl_available_host_memory();
	for (ccv_nnc_sycl_device_t* const device : _ccv_nnc_sycl_devices())
	{
		std::lock_guard<std::mutex> lock(device->alloc_mutex);
		while (available < size && !device->managed_pool.blocks.empty())
		{
			_ccv_nnc_sycl_managed_pool_release(*device, std::prev(device->managed_pool.blocks.end()));
			available = _ccv_nnc_sycl_available_host_memory();
		}
	}
	return available;
}

static void* _ccv_nnc_sycl_managed_pool_take(ccv_nnc_sycl_device_t& device, const size_t size, size_t* const capacity)
{
	std::lock_guard<std::mutex> lock(device.alloc_mutex);
	auto it = device.managed_pool.blocks.lower_bound(size);
	if (it == device.managed_pool.blocks.end() || it->first - size > size / 8)
		return 0;
	it = std::prev(device.managed_pool.blocks.upper_bound(it->first)); // The last one that was freed, as in _ccv_nnc_sycl_pool_take.
	void* const ptr = it->second.ptr;
	*capacity = it->first;
	device.managed_pool.size -= it->first;
	device.managed_pool.blocks.erase(it);
	return ptr;
}

// Keeps no more than half of what would be free without the pool, and nothing if others need the memory.
static void _ccv_nnc_sycl_managed_pool_put(ccv_nnc_sycl_device_t& device, void* const ptr, const size_t capacity)
{
	const size_t available = _ccv_nnc_sycl_available_host_memory();
	std::lock_guard<std::mutex> lock(device.alloc_mutex);
	if (available < CCV_NNC_SYCL_MANAGED_HOST_RESERVED_SIZE || device.managed_pool.size + capacity > available)
	{
		sycl::free(ptr, device.context);
		return;
	}
	const bool was_empty = device.managed_pool.blocks.empty();
	device.managed_pool.blocks.insert({ capacity, { ptr, std::chrono::steady_clock::now() } });
	device.managed_pool.size += capacity;
	if (was_empty)
		_ccv_nnc_sycl_trimmer_wake();
}

// These all need the mutex of the offload.
static bool _ccv_nnc_sycl_offload_is_pinned(const ccv_nnc_sycl_offload_t& offload)
{
	for (const auto& block : offload.blocks)
		if (block.second.pins)
			return true;
	return false;
}

static void _ccv_nnc_sycl_offload_free(ccv_nnc_sycl_device_t& device)
{
	ccv_nnc_sycl_offload_t& offload = device.offload;
	if (!offload.data)
		return;
	_ccv_nnc_sycl_device_wait(device);
	ccv_nnc_sycl_memory_t memory;
	if (_ccv_nnc_sycl_remove_memory(offload.data, CCV_NNC_SYCL_MEMORY_DEVICE, &memory))
		_ccv_nnc_sycl_free(device, offload.data, memory);
	offload.blocks.clear();
	offload.offsets.clear();
	offload.data = 0;
	offload.size = offload.head = 0;
}

// Make the ring large enough for all the managed memory if possible, and for this size in any case. Returns false if it cannot.
static bool _ccv_nnc_sycl_offload_grow(const int device, const size_t size)
{
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	ccv_nnc_sycl_offload_t& offload = sycl_device.offload;
	if (size > _ccv_nnc_sycl_offload_budget() || size >= offload.refused)
		return false;
	const size_t wanted = ccv_max(size, ccv_min(ccv_min(_ccv_nnc_sycl_offload_budget(), offload.limit.load()), offload.managed_size));
	if (offload.size >= wanted || _ccv_nnc_sycl_offload_is_pinned(offload))
		return offload.size >= size;
	size_t available;
	{
		std::lock_guard<std::mutex> lock(sycl_device.alloc_mutex);
		available = _ccv_nnc_sycl_free_memory(sycl_device) + offload.size;
	}
	available -= ccv_min(available, _ccv_nnc_sycl_reserved_memory());
	if (available < size)
		return offload.size >= size;
	available -= ccv_min(available / 2, CCV_NNC_SYCL_MANAGED_DEVICE_RESERVED_SIZE);
	const size_t target = ccv_max(size, ccv_min(wanted, available));
	// Everything has to be copied again, that has to be worth it.
	if (offload.size >= size && target / 2 < offload.size)
	{
		offload.limit = offload.size;
		return true;
	}
	_ccv_nnc_sycl_offload_free(sycl_device);
	size_t free_size;
	offload.data = (uint8_t*)_ccv_nnc_sycl_malloc(device, target, &free_size);
	if (!offload.data)
		return false;
	_ccv_nnc_sycl_set_internal(offload.data);
	offload.size = target;
	if (target < wanted)
		offload.limit = target;
	return true;
}

// Find a place that no copy uses. If there is none, evict the oldest copies until there is, and give the events that have to finish
// before it can be written. What was evicted partially needs no events later: the copies are on an in-order queue.
static bool _ccv_nnc_sycl_offload_reserve(ccv_nnc_sycl_offload_t& offload, const size_t size, size_t* const offset, std::vector<sycl::event>* const events)
{
	size_t start = 0;
	for (const auto& block : offload.blocks)
	{
		if (block.first - start >= size)
			break;
		start = block.first + block.second.size;
	}
	if (start + size <= offload.size)
	{
		*offset = start;
		return true;
	}
	start = offload.head;
	bool wrapped = false;
	while (1)
	{
		if (start + size > offload.size)
		{
			if (wrapped)
				return false;
			wrapped = true;
			start = 0;
			continue;
		}
		auto first = offload.blocks.upper_bound(start);
		if (first != offload.blocks.begin() && std::prev(first)->first + std::prev(first)->second.size > start)
			--first;
		auto last = first;
		while (last != offload.blocks.end() && last->first < start + size && !last->second.pins)
			++last;
		if (last != offload.blocks.end() && last->first < start + size) // Somebody needs this one, continue after it.
		{
			start = last->first + last->second.size;
			continue;
		}
		for (auto block = first; block != last; ++block)
		{
			for (const auto& use : block->second.uses)
				events->push_back(use.second);
			offload.offsets.erase(block->second.base);
		}
		offload.blocks.erase(first, last);
		*offset = start;
		offload.head = start + size;
		return true;
	}
}

// Gives the copy of this managed memory on the device, it stays there until the same number of calls to unpin. If it is not ready,
// there is an event to wait for. Returns 0 if there is no space for it.
static uint8_t* _ccv_nnc_sycl_offload_pin(const ccv_nnc_sycl_memory_t& memory, bool* const is_ready, sycl::event* const ready)
{
	ccv_nnc_sycl_offload_t& offload = _ccv_nnc_sycl_device(memory.device).offload;
	const size_t size = _ccv_nnc_sycl_managed_align(memory.size);
	std::unique_lock<std::mutex> lock(offload.mutex);
	auto found = offload.offsets.find(memory.base);
	size_t offset;
	if (found == offload.offsets.end())
	{
		std::vector<sycl::event> events;
		if (!_ccv_nnc_sycl_offload_grow(memory.device, size))
		{
			if (size > _ccv_nnc_sycl_offload_budget() || size >= offload.refused)
				return 0;
			lock.unlock();
			_ccv_nnc_sycl_trigger_pressure(memory.device);
			lock.lock();
			found = offload.offsets.find(memory.base); // Another thread was faster.
			if (found == offload.offsets.end() && !_ccv_nnc_sycl_offload_grow(memory.device, size))
			{
				if (!_ccv_nnc_sycl_offload_is_pinned(offload))
					offload.refused = size; // Don't try this for every command.
				return 0;
			}
		}
		if (found == offload.offsets.end())
		{
			if (!_ccv_nnc_sycl_offload_reserve(offload, size, &offset, &events))
				return 0;
			ccv_nnc_sycl_block_t block = { memory.base, size, 0, 0 };
			try {
				block.ready = offload.queue.submit([&](sycl::handler& handler) {
					handler.depends_on(events);
					handler.memcpy(offload.data + offset, (const void*)memory.base, memory.size);
				});
			} catch (...) { // Nobody knows about these events any more.
				_ccv_nnc_sycl_device_wait(_ccv_nnc_sycl_device(memory.device));
				throw;
			}
			offload.blocks[offset] = block;
			offload.offsets[memory.base] = offset;
		}
	}
	if (found != offload.offsets.end())
		offset = found->second;
	ccv_nnc_sycl_block_t& block = offload.blocks[offset];
	if (!block.is_ready)
		block.is_ready = block.ready.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
	++block.pins;
	*is_ready = block.is_ready;
	if (!block.is_ready)
		*ready = block.ready;
	return offload.data + offset;
}

// The event is for everything on this queue that used it, there is no queue if nothing did.
static void _ccv_nnc_sycl_offload_unpin(const int device, const uintptr_t base, const sycl::queue* const queue, const sycl::event& event)
{
	ccv_nnc_sycl_offload_t& offload = _ccv_nnc_sycl_device(device).offload;
	std::lock_guard<std::mutex> lock(offload.mutex);
	const auto found = offload.offsets.find(base);
	if (found == offload.offsets.end())
		return;
	ccv_nnc_sycl_block_t& block = offload.blocks[found->second];
	--block.pins;
	if (!queue)
		return;
	for (auto& use : block.uses)
		if (use.first == queue) // If this is a new queue at the address of an old one, then the old one was finished.
		{
			use.second = event;
			return;
		}
	// A block can stay for as long as the process, while the streams come and go.
	block.uses.erase(std::remove_if(block.uses.begin(), block.uses.end(), [](const std::pair<const sycl::queue*, sycl::event>& use) {
		return use.second.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
	}), block.uses.end());
	block.uses.push_back({ queue, event });
}

// Before and after something writes managed memory, and before it is freed.
static void _ccv_nnc_sycl_offload_remove(const int device, const uintptr_t base)
{
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	ccv_nnc_sycl_offload_t& offload = sycl_device.offload;
	std::lock_guard<std::mutex> lock(offload.mutex);
	const auto found = offload.offsets.find(base);
	if (found == offload.offsets.end())
		return;
	_ccv_nnc_sycl_device_wait(sycl_device);
	offload.blocks.erase(found->second);
	offload.offsets.erase(found);
}

// Returns whether this gave memory back to the device.
static bool _ccv_nnc_sycl_offload_drain(const int device)
{
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	ccv_nnc_sycl_offload_t& offload = sycl_device.offload;
	std::lock_guard<std::mutex> lock(offload.mutex);
	if (!offload.data || _ccv_nnc_sycl_offload_is_pinned(offload))
		return false;
	_ccv_nnc_sycl_offload_free(sycl_device);
	return true;
}

// MARK - Allocate and Free

void* cumalloc(int device_id, size_t size)
{
	cudevice(device_id);
	if (size == 0)
		return 0;
	const int device = g_current_device;
	SYCL_ENFORCE_BEGIN
	size_t free_size;
	void* ptr = _ccv_nnc_sycl_malloc(device, size, &free_size);
	if (ptr)
		return ptr;
	_ccv_nnc_sycl_trigger_pressure(device);
	ptr = _ccv_nnc_sycl_malloc(device, size, &free_size);
	if (!ptr && _ccv_nnc_sycl_offload_drain(device))
		ptr = _ccv_nnc_sycl_malloc(device, size, &free_size);
	if (ptr)
		return ptr;
	char suffix[96];
	if (_ccv_nnc_sycl_failures("out of memory").add(suffix, sizeof(suffix)))
		fprintf(stderr, "[ccv_nnc] out of memory on GPU %d: requested %.1f MiB, free %.1f MiB of which %.1f MiB are reserved, see CCV_SYCL_RESERVED_MEMORY_MB%s\n", _ccv_nnc_sycl_id_from_device(device), size / 1048576., free_size / 1048576., _ccv_nnc_sycl_reserved_memory() / 1048576., suffix);
	SYCL_ENFORCE_END
	return 0;
}

static std::atomic<int> g_failed_count(0);

void* cumallocfailed(int device_id, size_t size)
{
	cudevice(device_id);
	if (size == 0)
		return 0;
	SYCL_ENFORCE_BEGIN
	// These addresses are not used for anything else, and stay different when somebody adds an offset.
	void* const ptr = mmap(0, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (ptr == MAP_FAILED)
		return 0;
	_ccv_nnc_sycl_add_memory(ptr, size, CCV_NNC_SYCL_MEMORY_FAILED, g_current_device);
	++g_failed_count;
	return ptr;
	SYCL_ENFORCE_END
	return 0;
}

int cuisfailed(const void* const ptr)
{
	ccv_nnc_sycl_memory_t memory;
	return g_failed_count.load(std::memory_order_relaxed) && _ccv_nnc_sycl_find_memory(ptr, &memory) && memory.kind == CCV_NNC_SYCL_MEMORY_FAILED;
}

int cuhasmemory(const void* const ptr)
{
	ccv_nnc_sycl_memory_t memory;
	return ptr && _ccv_nnc_sycl_find_memory(ptr, &memory) && memory.kind != CCV_NNC_SYCL_MEMORY_FAILED;
}

// How much the weights from a file leave for everything else that a model needs.
static size_t _ccv_nnc_sycl_activation_memory(void)
{
	static const size_t reserved = [] {
		const char* const value = getenv("CCV_SYCL_ACTIVATION_MEMORY_MB");
		char* end = 0;
		const unsigned long long mb = value ? strtoull(value, &end, 10) : 0;
		return (size_t)(value && end != value ? mb : 3072) << 20;
	}();
	return reserved;
}

// If this returns 0, try cumallocmanaged for these weights. When there is no memory left for the activations, nothing runs at all.
int cuweightsfit(int device_id, size_t size)
{
	cudevice(device_id);
	const int device = g_current_device;
	if (size < CCV_NNC_SYCL_MANAGED_MIN_SIZE || !_ccv_nnc_sycl_offload_budget())
		return 1;
	SYCL_ENFORCE_BEGIN
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	int i;
	for (i = 0; i < 2; i++)
	{
		size_t free_size;
		{
			std::lock_guard<std::mutex> lock(sycl_device.alloc_mutex);
			free_size = _ccv_nnc_sycl_free_memory(sycl_device);
		}
		if (free_size >= size && free_size - size >= _ccv_nnc_sycl_reserved_memory() + _ccv_nnc_sycl_activation_memory())
			return 1;
		if (i == 0) // This may be what a previous model left.
			_ccv_nnc_sycl_trigger_pressure(device);
	}
	static std::atomic<int> reported(0);
	if (!reported.exchange(1))
		fprintf(stderr, "[ccv_nnc] the weights don't fit on GPU %d together with %.1f MiB for the activations (CCV_SYCL_ACTIVATION_MEMORY_MB), the rest of them stays in system memory\n", _ccv_nnc_sycl_id_from_device(device), _ccv_nnc_sycl_activation_memory() / 1048576.);
	return 0;
	SYCL_ENFORCE_END
	return 1;
}

static thread_local int g_weights_depth = 0;

int cuweightsbegin(void)
{
	return ++g_weights_depth;
}

void cuweightsend(const int* const depth)
{
	g_weights_depth = *depth - 1;
}

int cuweightsreading(void)
{
	return g_weights_depth > 0;
}

// The callers fall back to cumalloc if this returns 0.
void* cumallocmanaged(int device_id, size_t size)
{
	cudevice(device_id);
	const int device = g_current_device;
	if (size < CCV_NNC_SYCL_MANAGED_MIN_SIZE || !_ccv_nnc_sycl_offload_budget())
		return 0;
	SYCL_ENFORCE_BEGIN
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	size_t capacity = ccv_max(size, (size_t)CCV_NNC_SYCL_HOST_POOL_SIZE + 1);
	void* ptr = _ccv_nnc_sycl_managed_pool_take(sycl_device, capacity, &capacity);
	const size_t needed = capacity + CCV_NNC_SYCL_MANAGED_HOST_RESERVED_SIZE;
	const size_t available = ptr ? needed : _ccv_nnc_sycl_available_host_memory(needed);
	if (!ptr && available >= needed)
		ptr = sycl::malloc_host(capacity, sycl_device.context); // For this device only.
	if (!ptr)
	{
		static std::atomic<int> reported(0);
		if (!reported.exchange(1))
			fprintf(stderr, "[ccv_nnc] cannot offload to system memory: requested %.1f MiB, available %.1f MiB of which %.1f MiB are reserved\n", size / 1048576., available / 1048576., CCV_NNC_SYCL_MANAGED_HOST_RESERVED_SIZE / 1048576.);
		return 0;
	}
	_ccv_nnc_sycl_add_memory(ptr, size, CCV_NNC_SYCL_MEMORY_MANAGED, device, capacity);
	++g_managed_count;
	std::lock_guard<std::mutex> lock(sycl_device.offload.mutex);
	sycl_device.offload.managed_size += _ccv_nnc_sycl_managed_align(size);
	return ptr;
	SYCL_ENFORCE_END
	return 0;
}

void cumemadvisereadmostly(int device_id, void* ptr, size_t size)
{
}

void cufree(int device_id, void* ptr)
{
	cudevice(device_id);
	if (!ptr)
		return;
	SYCL_ENFORCE_BEGIN
	ccv_nnc_sycl_memory_t memory;
	if (g_failed_count.load(std::memory_order_relaxed) && _ccv_nnc_sycl_remove_memory(ptr, CCV_NNC_SYCL_MEMORY_FAILED, &memory))
	{
		--g_failed_count;
		munmap(ptr, memory.size);
		return;
	}
	const bool is_managed = _ccv_nnc_sycl_remove_memory(ptr, CCV_NNC_SYCL_MEMORY_MANAGED, &memory);
	if (!is_managed && !_ccv_nnc_sycl_remove_memory(ptr, CCV_NNC_SYCL_MEMORY_DEVICE, &memory))
		throw std::invalid_argument("this pointer is not from cumalloc or already freed");
	ccv_nnc_sycl_device_t& device = _ccv_nnc_sycl_device(memory.device);
	const uint64_t sequence = is_managed ? 0 : _ccv_nnc_sycl_weights_remove(memory.base);
	// sycl::free puts small blocks back to a pool right away, whether a kernel still uses them or not.
	_ccv_nnc_sycl_device_wait(device);
	if (!is_managed)
	{
		_ccv_nnc_sycl_weights_finish(device, sequence);
		_ccv_nnc_sycl_free(device, ptr, memory);
		if (memory.size >= CCV_NNC_SYCL_MANAGED_MIN_SIZE)
			device.offload.limit = device.offload.refused = SIZE_MAX; // It may work now.
		return;
	}
	--g_managed_count;
	_ccv_nnc_sycl_offload_remove(memory.device, memory.base);
	{
		std::lock_guard<std::mutex> lock(device.offload.mutex);
		device.offload.managed_size -= _ccv_nnc_sycl_managed_align(memory.size);
		if (!device.offload.managed_size)
		{
			_ccv_nnc_sycl_offload_free(device);
			device.offload.limit = device.offload.refused = SIZE_MAX;
		}
	}
	_ccv_nnc_sycl_managed_pool_put(device, ptr, memory.capacity);
	SYCL_ENFORCE_END
}

// Lets every device copy from and to this memory at full speed. sycl::ext::oneapi::experimental::register_host_memory is what gives a
// USM pointer, but only the first device can use it.
static bool _ccv_nnc_sycl_register(void* const ptr, const size_t size)
{
	const std::vector<ccv_nnc_sycl_device_t*>& devices = _ccv_nnc_sycl_devices();
	size_t i = 0;
	try {
		for (; i < devices.size(); i++)
			sycl::ext::oneapi::experimental::prepare_for_device_copy(ptr, size, devices[i]->context);
	} catch (const sycl::exception& e) {
		while (i-- > 0)
			try {
				sycl::ext::oneapi::experimental::release_from_device_copy(ptr, devices[i]->context);
			} catch (const sycl::exception&) {
			}
		return false;
	}
	return true;
}

// No device can use it any more when this is called.
static void _ccv_nnc_sycl_unregister(void* const ptr)
{
	for (ccv_nnc_sycl_device_t* const device : _ccv_nnc_sycl_devices())
		sycl::ext::oneapi::experimental::release_from_device_copy(ptr, device->context);
}

void* cuhostalloc(size_t size)
{
	if (size == 0)
		return 0;
	SYCL_ENFORCE_BEGIN
	const size_t available = _ccv_nnc_sycl_available_host_memory(size);
	// Not from sycl::malloc_host: this has to work for all devices, see _ccv_nnc_sycl_context_new why these don't share such memory.
	void* ptr = size <= available ? mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : MAP_FAILED;
	if (ptr != MAP_FAILED)
	{
		(void)madvise(ptr, size, MADV_HUGEPAGE);
		if (_ccv_nnc_sycl_register(ptr, size))
		{
			_ccv_nnc_sycl_add_memory(ptr, size, CCV_NNC_SYCL_MEMORY_HOST, -1);
			return ptr;
		}
		munmap(ptr, size);
	}
	fprintf(stderr, "[ccv_nnc] cannot allocate %.1f MiB of pinned host memory, %.1f MiB are available\n", size / 1048576., available / 1048576.);
	SYCL_ENFORCE_END
	return 0;
}

static void _ccv_nnc_sycl_wait_all_devices(void)
{
	for (ccv_nnc_sycl_device_t* const device : _ccv_nnc_sycl_devices())
		_ccv_nnc_sycl_device_wait(*device);
}

void cuhostfree(void* ptr)
{
	if (!ptr)
		return;
	SYCL_ENFORCE_BEGIN
	ccv_nnc_sycl_memory_t memory;
	if (!_ccv_nnc_sycl_remove_memory(ptr, CCV_NNC_SYCL_MEMORY_HOST, &memory))
		throw std::invalid_argument("this pointer is not from cuhostalloc or already freed");
	_ccv_nnc_sycl_wait_all_devices();
	_ccv_nnc_sycl_unregister(ptr);
	munmap(ptr, memory.size);
	SYCL_ENFORCE_END
}

int curegister(void* ptr, size_t size)
{
	if (!ptr || !size || _ccv_nnc_sycl_devices().empty())
		return 0;
	{
		std::lock_guard<std::mutex> lock(g_memory_mutex);
		std::map<uintptr_t, ccv_nnc_sycl_memory_t>& memories = _ccv_nnc_sycl_memories();
		const auto it = memories.find((uintptr_t)ptr);
		if (it != memories.end())
		{
			if (it->second.kind != CCV_NNC_SYCL_MEMORY_REGISTERED || it->second.size < size)
				return 0;
			++it->second.refcount;
			return 1;
		}
	}
	if (!_ccv_nnc_sycl_register(ptr, size))
		return 0;
	_ccv_nnc_sycl_add_memory(ptr, size, CCV_NNC_SYCL_MEMORY_REGISTERED, -1);
	return 1;
}

void cuunregister(void* ptr)
{
	SYCL_ENFORCE_BEGIN
	{
		std::lock_guard<std::mutex> lock(g_memory_mutex);
		std::map<uintptr_t, ccv_nnc_sycl_memory_t>& memories = _ccv_nnc_sycl_memories();
		const auto it = memories.find((uintptr_t)ptr);
		if (it == memories.end() || it->second.kind != CCV_NNC_SYCL_MEMORY_REGISTERED)
			throw std::invalid_argument("this pointer is not registered");
		if (--it->second.refcount > 0)
			return;
		memories.erase(it);
	}
	_ccv_nnc_sycl_wait_all_devices();
	_ccv_nnc_sycl_unregister(ptr);
	SYCL_ENFORCE_END
}

// MARK - Copy

// Whether the device can copy from / to this host memory by itself. A copy with any other host memory is slow, and may or may not
// have finished when it returns (depends on size and alignment), hence, these go through the staging buffers and we wait. One
// allocation has to cover all of it, there can be memory of any kind between two of them.
static bool _ccv_nnc_sycl_is_pinned(const void* const ptr, const size_t size, const int device)
{
	ccv_nnc_sycl_memory_t memory;
	if (!_ccv_nnc_sycl_find_memory(ptr, &memory) || size > memory.size - ((uintptr_t)ptr - memory.base))
		return false;
	return memory.kind == CCV_NNC_SYCL_MEMORY_HOST || memory.kind == CCV_NNC_SYCL_MEMORY_REGISTERED || (memory.kind == CCV_NNC_SYCL_MEMORY_MANAGED && memory.device == device);
}

// Call this with staging_mutex held.
static bool _ccv_nnc_sycl_staging(ccv_nnc_sycl_device_t& device)
{
	int i;
	for (i = 0; i < 2; i++)
		if (!device.staging[i])
			device.staging[i] = (uint8_t*)sycl::malloc_host(CCV_NNC_SYCL_STAGING_SIZE, device.context);
	return device.staging[0] && device.staging[1];
}

// A file that is mapped may have to come from the disk first. The kernel reads ahead for one thread that goes through it in order, and several
// threads only disturb that: 2.5 instead of 2.8GB/s.
static bool _ccv_nnc_sycl_is_resident(const uint8_t* const ptr)
{
	unsigned char resident = 0;
	return mincore((void*)((uintptr_t)ptr & ~(uintptr_t)4095), 1, &resident) != 0 || (resident & 1);
}

// Fill gives the size bytes at offset, several threads call it for different ones. Src is where it takes them from, if that is memory.
template<typename Fill>
static void _ccv_nnc_sycl_upload(ccv_nnc_sycl_device_t& device, sycl::queue& queue, uint8_t* const dest, const uint8_t* const src, const size_t size, const Fill fill)
{
	std::lock_guard<std::mutex> lock(device.staging_mutex);
	if (!_ccv_nnc_sycl_staging(device))
		throw std::runtime_error("cannot allocate the staging buffers");
	constexpr int parts = CCV_NNC_SYCL_STAGING_SIZE / CCV_NNC_SYCL_UPLOAD_SIZE; // Of each staging buffer.
	sycl::event events[2 * parts];
	size_t offset;
	int i = 0;
	try {
		for (offset = 0; offset < size; offset += CCV_NNC_SYCL_UPLOAD_SIZE, i = (i + 1) % (2 * parts))
		{
			const size_t chunk_size = ccv_min(size - offset, (size_t)CCV_NNC_SYCL_UPLOAD_SIZE);
			uint8_t* const staging = device.staging[i / parts] + (size_t)(i % parts) * CCV_NNC_SYCL_UPLOAD_SIZE;
			events[i].wait();
			if (src && !_ccv_nnc_sycl_is_resident(src + offset + chunk_size - 1))
				fill(staging, offset, chunk_size);
			else
				_ccv_nnc_sycl_host_copy(chunk_size, [&](const size_t copy_offset, const size_t copy_size) {
					fill(staging + copy_offset, offset + copy_offset, copy_size);
				});
			events[i] = queue.memcpy(dest + offset, staging, chunk_size);
		}
	} catch (...) { // The staging buffers are for the next one once we return.
		for (sycl::event& event : events)
			event.wait();
		throw;
	}
	for (sycl::event& event : events)
		event.wait_and_throw();
}

// Drain takes the next size bytes at offset, in order.
template<typename Drain>
static void _ccv_nnc_sycl_download(ccv_nnc_sycl_device_t& device, sycl::queue& queue, const uint8_t* const src, const size_t size, const Drain drain)
{
	std::lock_guard<std::mutex> lock(device.staging_mutex);
	if (!_ccv_nnc_sycl_staging(device))
		throw std::runtime_error("cannot allocate the staging buffers");
	sycl::event events[2];
	const size_t chunk_count = (size + CCV_NNC_SYCL_STAGING_SIZE - 1) / CCV_NNC_SYCL_STAGING_SIZE;
	const auto chunk_size = [size](const size_t i) { return ccv_min(size - i * CCV_NNC_SYCL_STAGING_SIZE, (size_t)CCV_NNC_SYCL_STAGING_SIZE); };
	size_t i;
	try {
		for (i = 0; i < chunk_count + 1; i++)
		{
			if (i < chunk_count && i == 0)
				events[0] = queue.memcpy(device.staging[0], src, chunk_size(0));
			if (i == 0)
				continue;
			// While chunk i - 1 goes to its destination, chunk i arrives in the other buffer.
			if (i < chunk_count)
				events[i & 1] = queue.memcpy(device.staging[i & 1], src + i * CCV_NNC_SYCL_STAGING_SIZE, chunk_size(i));
			events[(i - 1) & 1].wait_and_throw();
			drain(device.staging[(i - 1) & 1], (i - 1) * CCV_NNC_SYCL_STAGING_SIZE, chunk_size(i - 1));
		}
	} catch (...) {
		events[0].wait();
		events[1].wait();
		throw;
	}
}

// Devices cannot access each other, and each has its own staging buffers. This is the only one that holds the mutex of two devices.
static void _ccv_nnc_sycl_peer_copy(ccv_nnc_sycl_device_t& dest_device, void* const dest, ccv_nnc_sycl_device_t& src_device, const void* const src, const size_t size)
{
	static std::mutex& mutex = *new std::mutex();
	std::lock_guard<std::mutex> lock(mutex);
	_ccv_nnc_sycl_download(src_device, src_device.copy_queue, (const uint8_t*)src, size, [&](const uint8_t* const data, const size_t offset, const size_t chunk_size) {
		_ccv_nnc_sycl_upload(dest_device, dest_device.copy_queue, (uint8_t*)dest + offset, 0, chunk_size, [&](uint8_t* const staging, const size_t staging_offset, const size_t staging_size) {
			memcpy(staging, data + staging_offset, staging_size);
		});
	});
}

// One side of a copy. Managed memory is host memory for this purpose, even though the tensor is on GPU.
struct ccv_nnc_sycl_endpoint_t {
	int device; // -1 if this is host memory.
	int managed_device; // -1 if this is not managed memory.
	uintptr_t managed_base;
};

static ccv_nnc_sycl_endpoint_t _ccv_nnc_sycl_endpoint(const void* const ptr, const int type)
{
	if (!ptr)
		throw std::invalid_argument("copy with a null pointer");
	if (CCV_TENSOR_GET_MEMORY(type) != CCV_TENSOR_GPU_MEMORY)
		return { -1, -1, 0 };
	// A tensor inside of an allocation that failed has an offset to a null pointer. The device doesn't survive a copy to there.
	ccv_nnc_sycl_memory_t memory;
	if (!_ccv_nnc_sycl_find_memory(ptr, &memory))
		throw std::invalid_argument("copy with a pointer that is not from cumalloc");
	if (memory.kind == CCV_NNC_SYCL_MEMORY_FAILED)
		throw std::invalid_argument("copy with memory that failed to allocate");
	if (memory.kind == CCV_NNC_SYCL_MEMORY_MANAGED)
		return { -1, memory.device, memory.base };
	return { memory.kind == CCV_NNC_SYCL_MEMORY_DEVICE ? memory.device : -1, -1, 0 };
}

void ccv_nnc_sycl_use_device_of(const void* const ptr)
{
	ccv_nnc_sycl_memory_t memory;
	if (_ccv_nnc_sycl_find_memory(ptr, &memory) && (memory.kind == CCV_NNC_SYCL_MEMORY_DEVICE || memory.kind == CCV_NNC_SYCL_MEMORY_MANAGED))
		g_current_device = memory.device;
}

// Returns whether it finished.
static bool _ccv_nnc_sycl_copy(sycl::queue& queue, void* const dest, const int dest_device, const void* const src, const int src_device, const size_t size)
{
	if (dest_device >= 0 && src_device >= 0)
	{
		if (dest_device == src_device)
		{
			queue.memcpy(dest, src, size);
			return false;
		}
		queue.wait_and_throw();
		_ccv_nnc_sycl_peer_copy(_ccv_nnc_sycl_device(dest_device), dest, _ccv_nnc_sycl_device(src_device), src, size);
		return true;
	}
	if (dest_device < 0 && src_device < 0)
	{
		queue.wait_and_throw();
		memcpy(dest, src, size);
		return true;
	}
	if (_ccv_nnc_sycl_is_pinned(dest_device < 0 ? dest : src, size, ccv_max(dest_device, src_device)))
	{
		queue.memcpy(dest, src, size);
		return false;
	}
	// Everything before this has to finish anyway, don't keep others from the staging buffers meanwhile.
	queue.wait_and_throw();
	if (dest_device >= 0)
		_ccv_nnc_sycl_upload(_ccv_nnc_sycl_device(dest_device), queue, (uint8_t*)dest, (const uint8_t*)src, size, [&](uint8_t* const data, const size_t offset, const size_t chunk_size) {
			memcpy(data, (const uint8_t*)src + offset, chunk_size);
		});
	else
		_ccv_nnc_sycl_download(_ccv_nnc_sycl_device(src_device), queue, (const uint8_t*)src, size, [&](const uint8_t* const data, const size_t offset, const size_t chunk_size) {
			memcpy((uint8_t*)dest + offset, data, chunk_size);
		});
	return true;
}

// Before and after a write.
struct ccv_nnc_sycl_write_t {
	const void* const ptr;
	explicit ccv_nnc_sycl_write_t(const void* const ptr) : ptr(ptr) { ccv_nnc_sycl_written(ptr); }
	~ccv_nnc_sycl_write_t() { ccv_nnc_sycl_written(ptr); }
};

void cumemcpy(void* dest, const int dest_type, const void* src, const int src_type, size_t n)
{
	if (n == 0)
		return;
	SYCL_ENFORCE_BEGIN
	const ccv_nnc_sycl_write_t write(dest);
	const ccv_nnc_sycl_endpoint_t dest_endpoint = _ccv_nnc_sycl_endpoint(dest, dest_type);
	const ccv_nnc_sycl_endpoint_t src_endpoint = _ccv_nnc_sycl_endpoint(src, src_type);
	const int dest_device = dest_endpoint.device;
	const int src_device = src_endpoint.device;
	if (dest_endpoint.managed_device >= 0)
	{
		_ccv_nnc_sycl_device_wait(_ccv_nnc_sycl_device(dest_endpoint.managed_device));
		_ccv_nnc_sycl_offload_remove(dest_endpoint.managed_device, dest_endpoint.managed_base);
	}
	if (src_endpoint.managed_device >= 0)
		_ccv_nnc_sycl_device_wait(_ccv_nnc_sycl_device(src_endpoint.managed_device));
	if (dest_device < 0 && src_device < 0)
	{
		memcpy(dest, src, n);
		return;
	}
	if (dest_device >= 0)
		_ccv_nnc_sycl_device_wait(_ccv_nnc_sycl_device(dest_device));
	if (src_device >= 0 && src_device != dest_device)
		_ccv_nnc_sycl_device_wait(_ccv_nnc_sycl_device(src_device));
	g_current_device = dest_device >= 0 ? dest_device : src_device;
	sycl::queue& queue = _ccv_nnc_sycl_device(g_current_device).copy_queue;
	if (!_ccv_nnc_sycl_copy(queue, dest, dest_device, src, src_device, n))
		queue.wait_and_throw();
	} catch (const std::invalid_argument& e) { // One of them failed to allocate. That is reported already, and no reason to end the process.
		fprintf(stderr, "[ccv_nnc] cumemcpy: %s\n", e.what());
	SYCL_ENFORCE_END
}

static void _ccv_nnc_null_stream_begin(const int device);

void ccv_nnc_sycl_copy(const ccv_nnc_stream_context_t* const stream_context, void* const dest, const int dest_type, const void* const src, const int src_type, const size_t size)
{
	if (size == 0)
		return;
	const ccv_nnc_sycl_write_t write(dest);
	const ccv_nnc_sycl_endpoint_t dest_endpoint = _ccv_nnc_sycl_endpoint(dest, dest_type);
	const ccv_nnc_sycl_endpoint_t src_endpoint = _ccv_nnc_sycl_endpoint(src, src_type);
	const int dest_device = dest_endpoint.device;
	const int src_device = src_endpoint.device;
	if (!stream_context) // As cudaMemcpyPeer does, start after everything on both devices, and not only on the current one.
		for (const int device : { dest_device, src_device, dest_endpoint.managed_device, src_endpoint.managed_device })
			if (device >= 0)
				_ccv_nnc_null_stream_begin(device);
	if (dest_endpoint.managed_device >= 0)
		_ccv_nnc_sycl_offload_remove(dest_endpoint.managed_device, dest_endpoint.managed_base);
	if (!stream_context && dest_device < 0 && src_device < 0)
	{
		memcpy(dest, src, size);
		return;
	}
	sycl::queue& stream_queue = ccv_nnc_stream_context_get_queue(stream_context);
	const int device = dest_device >= 0 ? dest_device : src_device;
	if (device < 0 || (src_device >= 0 && src_device != device) || stream_queue.get_device() == _ccv_nnc_sycl_device(device).device)
	{
		if (!_ccv_nnc_sycl_copy(stream_queue, dest, dest_device, src, src_device, size) && dest_endpoint.managed_device >= 0)
			stream_queue.wait_and_throw(); // Nothing but this queue knows about it.
		return;
	}
	// The stream is on a device that cannot access this memory. Finish the copy between what is on the stream and what comes next.
	stream_queue.wait_and_throw();
	sycl::queue& queue = _ccv_nnc_sycl_device(device).copy_queue;
	if (!_ccv_nnc_sycl_copy(queue, dest, dest_device, src, src_device, size))
		queue.wait_and_throw();
}

int cufileopen(const char* const filename, const off_t file_offset, const size_t size)
{
	const int fd = open(filename, O_RDONLY, 0);
	if (fd < 0)
	{
		fprintf(stderr, "[ccv_nnc] cannot open %s: %s\n", filename, strerror(errno));
		return -1;
	}
	struct stat info;
	if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && (uint64_t)info.st_size < (uint64_t)file_offset + size)
	{
		fprintf(stderr, "[ccv_nnc] %s is too short, %zu bytes at %lld are missing or incomplete\n", filename, size, (long long)file_offset);
		close(fd);
		return -1;
	}
	return fd;
}

struct ccv_nnc_sycl_file_error_t : public std::runtime_error {
	using std::runtime_error::runtime_error;
};

void cufileread(const int fd, const off_t file_offset, void* const buf, const size_t size)
{
	if (size == 0)
		return;
	const auto read_fully = [&](uint8_t* const data, const size_t offset, const size_t chunk_size) {
		size_t count = 0;
		while (count < chunk_size)
		{
			const ssize_t ret = pread(fd, data + count, chunk_size - count, file_offset + (off_t)(offset + count));
			if (ret < 0 && errno == EINTR)
				continue;
			if (ret < 0)
				throw ccv_nnc_sycl_file_error_t(strerror(errno));
			if (ret == 0)
				break;
			count += ret;
		}
		if (count == chunk_size)
			return;
		// The size is padded to 128 bytes for a tensor on GPU, the file can end before that. This is only a piece of it, thus, look at what is
		// missing until the end: the last pieces can be smaller than the padding.
		if (offset + count == 0 || offset + count + 128 <= size)
			throw ccv_nnc_sycl_file_error_t("the file is too short");
		memset(data + count, 0, chunk_size - count);
	};
	SYCL_ENFORCE_BEGIN
	if (!buf)
		throw std::invalid_argument("read to a null pointer");
	const ccv_nnc_sycl_write_t write(buf);
	ccv_nnc_sycl_memory_t memory;
	const bool is_found = _ccv_nnc_sycl_find_memory(buf, &memory);
	if (is_found && memory.kind == CCV_NNC_SYCL_MEMORY_FAILED) // That is reported already.
		return;
	if (!is_found || memory.kind != CCV_NNC_SYCL_MEMORY_DEVICE)
	{
		if (is_found && memory.kind == CCV_NNC_SYCL_MEMORY_MANAGED) // A copy on the device would be the old values.
		{
			_ccv_nnc_sycl_device_wait(_ccv_nnc_sycl_device(memory.device));
			_ccv_nnc_sycl_offload_remove(memory.device, memory.base);
		}
		try {
			_ccv_nnc_sycl_host_copy(size, [&](const size_t offset, const size_t copy_size) {
				read_fully((uint8_t*)buf + offset, offset, copy_size);
			});
		} catch (const ccv_nnc_sycl_file_error_t&) {
			memset(buf, 0xff, size);
			throw;
		}
		return;
	}
	ccv_nnc_sycl_device_t& device = _ccv_nnc_sycl_device(memory.device);
	_ccv_nnc_sycl_device_wait(device);
	try {
		_ccv_nnc_sycl_upload(device, device.copy_queue, (uint8_t*)buf, 0, size, read_fully);
	} catch (const ccv_nnc_sycl_file_error_t&) {
		device.copy_queue.memset(buf, 0xff, size).wait_and_throw();
		throw;
	}
	} catch (const ccv_nnc_sycl_file_error_t& e) { // No mistake in the program. The values are NaN, that is easier to see than what was there before.
		fprintf(stderr, "[ccv_nnc] cufileread: %s\n", e.what());
	SYCL_ENFORCE_END
}

// Start to copy it to the device, for a command that comes soon. Commands don't need this for their own inputs.
void ccv_nnc_tensor_prefetch_async(ccv_nnc_tensor_t* const tensor, const ccv_nnc_stream_context_t* const stream_context)
{
	if (!g_managed_count.load(std::memory_order_relaxed) || !tensor || CCV_IS_TENSOR_VIEW(tensor))
		return;
	SYCL_ENFORCE_BEGIN
	ccv_nnc_sycl_memory_t memory;
	if (!_ccv_nnc_sycl_find_memory(tensor->data.u8, &memory) || memory.kind != CCV_NNC_SYCL_MEMORY_MANAGED)
		return;
	bool is_ready;
	sycl::event ready;
	if (_ccv_nnc_sycl_offload_pin(memory, &is_ready, &ready))
		_ccv_nnc_sycl_offload_unpin(memory.device, memory.base, 0, ready);
	SYCL_ENFORCE_END
}

// MARK - Stream Context

struct ccv_nnc_stream_context_device_local_t {
	const int device;
	sycl::queue queue;
	std::mutex mutex; // For the 3 below, because of memory pressure from other threads.
	int busy; // How many ccv_nnc_sycl_scope_t there are.
	size_t workspace_size;
	void* workspace;
	int mp_hook; // The id + 1.
#ifdef HAVE_ONEDNN
	std::unique_ptr<dnnl::stream> dnnl_stream;
#endif
	explicit ccv_nnc_stream_context_device_local_t(const int device) : device(device), queue(_ccv_nnc_sycl_queue_new(_ccv_nnc_sycl_device(device).context, _ccv_nnc_sycl_device(device).device, device)), busy(0), workspace_size(0), workspace(0), mp_hook(0)
	{
		_ccv_nnc_sycl_add_queue(_ccv_nnc_sycl_device(device), queue);
	}
	~ccv_nnc_stream_context_device_local_t()
	{
		_ccv_nnc_sycl_remove_queue(_ccv_nnc_sycl_device(device), queue);
	}
};

// This is allocated and freed in C.
typedef struct {
	ccv_nnc_stream_context_t super;
	struct { // Has to match ccv_nnc_stream_cpu_t in ccv_nnc_stream.c.
		size_t workspace_size;
		void* workspace;
	} _cpu;
	int gpu_size;
	ccv_nnc_stream_context_device_local_t** gpus; // Only one, except for CCV_COMPUTE_DEVICE_ANY, which has one per device.
} ccv_nnc_stream_context_compat_t;

// What is left per thread for the NULL stream. ccv_nnc_cmd_exec drains it after every command, thus, this holds no memory in
// between, whatever is left goes away with the thread.
struct ccv_nnc_null_stream_t {
	uint64_t used; // Which devices have work from this thread.
	int scope;
	uint64_t ready; // Within a scope, which devices this thread waited for already.
	size_t cpu_workspace_size;
	void* cpu_workspace;
	int workspace_device_id;
	size_t workspace_size;
	void* workspace;
	void free_workspace(void)
	{
		if (cpu_workspace)
			ccfree(cpu_workspace);
		cpu_workspace = 0;
		cpu_workspace_size = 0;
		if (workspace)
		{
			const int current_device = g_current_device;
			cufree(workspace_device_id, workspace);
			g_current_device = current_device;
		}
		workspace = 0;
		workspace_size = 0;
	}
	~ccv_nnc_null_stream_t()
	{
		free_workspace();
	}
};

static thread_local ccv_nnc_null_stream_t g_null_stream = {};

static int _ccv_nnc_stream_context_is_any(const ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_STREAM_GET_DEVICE(stream_context->type) == CCV_COMPUTE_DEVICE_ANY;
}

static ccv_nnc_stream_context_device_local_t* _ccv_nnc_stream_compat_device_local(const ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* const stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	assert(CCV_STREAM_GET_CONTEXT(stream_context->type) == CCV_STREAM_CONTEXT_GPU);
	if (!_ccv_nnc_stream_context_is_any(stream_context))
	{
		if (!stream_compat->gpus)
			throw std::out_of_range("the stream is on a GPU that doesn't exist");
		g_current_device = stream_compat->gpus[0]->device;
		return stream_compat->gpus[0];
	}
	if (!stream_compat->gpus)
	{
		const int gpu_size = ccv_nnc_gpu_device_count();
		stream_compat->gpus = (ccv_nnc_stream_context_device_local_t**)cccalloc(ccv_max(gpu_size, 1), sizeof(ccv_nnc_stream_context_device_local_t*));
		stream_compat->gpu_size = gpu_size;
	}
	(void)_ccv_nnc_sycl_device(g_current_device); // Check the range.
	if (!stream_compat->gpus[g_current_device])
		stream_compat->gpus[g_current_device] = new ccv_nnc_stream_context_device_local_t(g_current_device);
	return stream_compat->gpus[g_current_device];
}

ccv_nnc_stream_context_t* ccv_nnc_init_stream_context(ccv_nnc_stream_context_t* const stream_context)
{
	assert(CCV_STREAM_GET_CONTEXT(stream_context->type) == CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_stream_context_compat_t* const stream_compat = (ccv_nnc_stream_context_compat_t*)ccrealloc(stream_context, sizeof(ccv_nnc_stream_context_compat_t));
	memset((void*)((ccv_nnc_stream_context_t*)stream_compat + 1), 0, sizeof(ccv_nnc_stream_context_compat_t) - sizeof(ccv_nnc_stream_context_t));
	SYCL_ENFORCE_BEGIN
	if (!_ccv_nnc_stream_context_is_any((ccv_nnc_stream_context_t*)stream_compat))
	{
		const int device = _ccv_nnc_sycl_device_from_id(CCV_STREAM_GET_DEVICE_ID(stream_compat->super.type));
		std::unique_ptr<ccv_nnc_stream_context_device_local_t> device_local(new ccv_nnc_stream_context_device_local_t(device));
		stream_compat->gpus = (ccv_nnc_stream_context_device_local_t**)cccalloc(1, sizeof(ccv_nnc_stream_context_device_local_t*));
		stream_compat->gpu_size = 1;
		stream_compat->gpus[0] = device_local.release();
	}
	SYCL_ENFORCE_END
	return (ccv_nnc_stream_context_t*)stream_compat;
}

void ccv_nnc_deinit_stream_context(ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* const stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	int i;
	for (i = 0; i < stream_compat->gpu_size; i++)
	{
		ccv_nnc_stream_context_device_local_t* const device_local = stream_compat->gpus[i];
		if (!device_local)
			continue;
		// First, so nobody else touches this any more.
		if (device_local->mp_hook)
			cuunregmp(device_local->mp_hook - 1);
		SYCL_ENFORCE_BEGIN
		device_local->queue.wait_and_throw();
		SYCL_ENFORCE_END
		if (device_local->workspace)
			cufree(_ccv_nnc_sycl_id_from_device(device_local->device), device_local->workspace);
		delete device_local;
	}
	if (stream_compat->gpus)
		ccfree(stream_compat->gpus);
	stream_compat->gpus = 0;
	stream_compat->gpu_size = 0;
	if (stream_compat->_cpu.workspace)
		ccfree(stream_compat->_cpu.workspace);
	stream_compat->_cpu.workspace = 0;
}

// Work on the NULL stream starts after everything else on the device, and everything else starts after it (because
// ccv_nnc_cmd_exec drains the NULL stream). Within a scope, once for each device is enough.
static void _ccv_nnc_null_stream_begin(const int device)
{
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	const uint64_t mask = (uint64_t)1 << device;
	if (g_null_stream.scope && (g_null_stream.ready & mask))
		return;
	_ccv_nnc_sycl_device_wait(sycl_device);
	g_null_stream.ready |= mask;
}

sycl::queue& ccv_nnc_stream_context_get_queue(const ccv_nnc_stream_context_t* const stream_context)
{
	if (stream_context)
		return _ccv_nnc_stream_compat_device_local(stream_context)->queue;
	_ccv_nnc_null_stream_begin(g_current_device);
	g_null_stream.used |= (uint64_t)1 << g_current_device;
	return _ccv_nnc_sycl_device(g_current_device).null_queue;
}

int ccv_nnc_stream_context_get_device(const ccv_nnc_stream_context_t* const stream_context)
{
	if (!stream_context || _ccv_nnc_stream_context_is_any(stream_context))
		return _ccv_nnc_sycl_id_from_device(g_current_device);
	return CCV_STREAM_GET_DEVICE_ID(stream_context->type);
}

static void _ccv_nnc_sycl_check_lost(const int device)
{
	if (_ccv_nnc_sycl_is_lost(_ccv_nnc_sycl_device(device)))
		throw std::runtime_error("zeDeviceGetStatus returned ZE_RESULT_ERROR_DEVICE_LOST");
}

// SYCL waits by spinning. A step can take seconds, sleep if it isn't quick.
static void _ccv_nnc_sycl_queue_wait(const int device, sycl::queue& queue)
{
	const auto start = std::chrono::steady_clock::now();
	auto checked = start;
	while (!queue.ext_oneapi_empty())
	{
		const auto now = std::chrono::steady_clock::now();
		if (now - start <= std::chrono::microseconds(200))
			continue;
		// To ask whether the queue is empty never tells that the GPU is lost, only a wait that takes longer does. If the kernel didn't
		// finish, this would go on forever.
		if (now - checked > std::chrono::milliseconds(100))
		{
			_ccv_nnc_sycl_check_lost(device);
			checked = now;
		}
		const struct timespec interval = { 0, 50000 };
		nanosleep(&interval, 0);
	}
	queue.wait_and_throw();
	_ccv_nnc_sycl_device(device).finished = std::chrono::steady_clock::now();
	// A kernel with a page fault can finish like any other, and only the next one fails. The driver may know already.
	_ccv_nnc_sycl_check_lost(device);
}

void ccv_nnc_synchronize_stream_context(const ccv_nnc_stream_context_t* const stream_context)
{
	SYCL_ENFORCE_BEGIN
	if (!stream_context)
	{
		sycl::queue& queue = ccv_nnc_stream_context_get_queue(0);
		_ccv_nnc_sycl_queue_wait(g_current_device, queue);
		return;
	}
	const ccv_nnc_stream_context_compat_t* const stream_compat = (const ccv_nnc_stream_context_compat_t*)stream_context;
	int i;
	for (i = 0; i < stream_compat->gpu_size; i++)
		if (stream_compat->gpus[i])
			_ccv_nnc_sycl_queue_wait(stream_compat->gpus[i]->device, stream_compat->gpus[i]->queue);
	SYCL_ENFORCE_END
}

// MARK - Workspace

ccv_nnc_sycl_scope_t::ccv_nnc_sycl_scope_t(const ccv_nnc_stream_context_t* const stream_context) : local(stream_context ? _ccv_nnc_stream_compat_device_local(stream_context) : 0)
{
	if (g_is_ending.load(std::memory_order_relaxed)) // The process ends before this returns.
		sleep(3);
	if (local)
	{
		ccv_nnc_stream_context_device_local_t* const device_local = (ccv_nnc_stream_context_device_local_t*)local;
		std::lock_guard<std::mutex> lock(device_local->mutex);
		++device_local->busy;
	} else {
		if (!g_null_stream.scope)
			g_null_stream.ready = 0;
		_ccv_nnc_null_stream_begin(g_current_device);
		++g_null_stream.scope;
	}
}

ccv_nnc_sycl_scope_t::~ccv_nnc_sycl_scope_t()
{
	if (local)
	{
		ccv_nnc_stream_context_device_local_t* const device_local = (ccv_nnc_stream_context_device_local_t*)local;
		std::lock_guard<std::mutex> lock(device_local->mutex);
		--device_local->busy;
	} else
		--g_null_stream.scope;
}

// Memory pressure on this device, can be from any thread.
static void _ccv_nnc_device_local_drain(const int device_id, void* const context)
{
	ccv_nnc_stream_context_device_local_t* const device_local = (ccv_nnc_stream_context_device_local_t*)context;
	SYCL_ENFORCE_BEGIN
	std::lock_guard<std::mutex> lock(device_local->mutex);
	if (!device_local->workspace || device_local->busy)
		return;
	cufree(device_id, device_local->workspace);
	device_local->workspace = 0;
	device_local->workspace_size = 0;
	SYCL_ENFORCE_END
}

static void* _ccv_nnc_sycl_cpu_workspace(size_t* const workspace_size, void** const workspace, const size_t size)
{
	if (*workspace_size >= size)
		return *workspace;
	if (*workspace)
		ccfree(*workspace);
	*workspace = 0;
	*workspace_size = 0;
	if (ccmemalign(workspace, 64, size) != 0)
	{
		*workspace = 0;
		return 0;
	}
	*workspace_size = size;
	return *workspace;
}

void* ccv_nnc_stream_compat_get_workspace(const ccv_nnc_stream_context_t* const stream_context, const size_t workspace_size, const int mem)
{
	if (workspace_size == 0)
		return 0;
	// This is also called for streams on CPU.
	ccv_nnc_stream_context_compat_t* const stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (mem == CCV_TENSOR_CPU_MEMORY)
	{
		if (stream_compat)
			return _ccv_nnc_sycl_cpu_workspace(&stream_compat->_cpu.workspace_size, &stream_compat->_cpu.workspace, workspace_size);
		return _ccv_nnc_sycl_cpu_workspace(&g_null_stream.cpu_workspace_size, &g_null_stream.cpu_workspace, workspace_size);
	}
	assert(mem == CCV_TENSOR_GPU_MEMORY);
	if (!stream_compat)
	{
		const int device_id = _ccv_nnc_sycl_id_from_device(g_current_device);
		if (g_null_stream.workspace)
		{
			if (g_null_stream.workspace_device_id == device_id && g_null_stream.workspace_size >= workspace_size)
				return g_null_stream.workspace;
			const int current_device = g_current_device;
			cufree(g_null_stream.workspace_device_id, g_null_stream.workspace);
			g_current_device = current_device;
			g_null_stream.workspace = 0;
			g_null_stream.workspace_size = 0;
		}
		g_null_stream.workspace = cumalloc(device_id, workspace_size);
		_ccv_nnc_sycl_set_internal(g_null_stream.workspace);
		g_null_stream.workspace_device_id = device_id;
		g_null_stream.workspace_size = g_null_stream.workspace ? workspace_size : 0;
		return g_null_stream.workspace;
	}
	SYCL_ENFORCE_BEGIN
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_context);
	const int device_id = _ccv_nnc_sycl_id_from_device(device_local->device);
	{
		std::lock_guard<std::mutex> lock(device_local->mutex);
		if (device_local->workspace_size >= workspace_size)
			return device_local->workspace;
		if (device_local->workspace)
			cufree(device_id, device_local->workspace);
		device_local->workspace = 0;
		device_local->workspace_size = 0;
	}
	// Not with the mutex held, this can trigger memory pressure.
	void* const workspace = cumalloc(device_id, workspace_size);
	if (!workspace)
		return 0;
	_ccv_nnc_sycl_set_internal(workspace);
	{
		std::lock_guard<std::mutex> lock(device_local->mutex);
		device_local->workspace = workspace;
		device_local->workspace_size = workspace_size;
	}
	if (!device_local->mp_hook)
		device_local->mp_hook = curegmp(device_id, _ccv_nnc_device_local_drain, device_local) + 1;
	return workspace;
	SYCL_ENFORCE_END
	return 0;
}

void ccv_nnc_stream_compat_drain(ccv_nnc_stream_context_t* const stream_context)
{
	SYCL_ENFORCE_BEGIN
	if (!stream_context)
	{
		// This runs after every command on the NULL stream, on CPU too, and must not touch the GPU for these.
		if (g_null_stream.used)
		{
			const uint64_t used = g_null_stream.used;
			g_null_stream.used = 0;
			int i;
			for (i = 0; i < ccv_nnc_gpu_device_count(); i++)
				if (used & ((uint64_t)1 << i))
					_ccv_nnc_sycl_queue_wait(i, _ccv_nnc_sycl_device(i).null_queue);
		}
		g_null_stream.free_workspace();
		return;
	}
	ccv_nnc_stream_context_compat_t* const stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (stream_compat->_cpu.workspace)
	{
		ccfree(stream_compat->_cpu.workspace);
		stream_compat->_cpu.workspace = 0;
		stream_compat->_cpu.workspace_size = 0;
	}
	if (CCV_STREAM_GET_CONTEXT(stream_context->type) != CCV_STREAM_CONTEXT_GPU)
		return;
	int i;
	for (i = 0; i < stream_compat->gpu_size; i++)
		if (stream_compat->gpus[i])
			_ccv_nnc_device_local_drain(_ccv_nnc_sycl_id_from_device(stream_compat->gpus[i]->device), stream_compat->gpus[i]);
	SYCL_ENFORCE_END
}

void ccv_nnc_stream_compat_commit(ccv_nnc_stream_context_t* const stream_context)
{
	// Every submission starts right away.
}

// MARK - Callback

typedef struct {
	ccv_nnc_async_callback_t async; // Has to be the first, this is what the receiver frees.
	ccv_nnc_async_callback_f fn;
} ccv_nnc_compat_callback_t;

void ccv_nnc_stream_compat_add_callback(ccv_nnc_stream_context_t* const stream, const ccv_nnc_callback_f callback, const ccv_nnc_async_callback_f async_callback, void* const callback_context)
{
	SYCL_ENFORCE_BEGIN
	sycl::queue& queue = _ccv_nnc_stream_compat_device_local(stream)->queue;
	if (!queue.ext_oneapi_empty())
	{
		ccv_nnc_compat_callback_t* const ctx = (ccv_nnc_compat_callback_t*)ccmalloc(sizeof(ccv_nnc_compat_callback_t));
		ctx->async.fn = callback;
		ctx->async.callback_context = callback_context;
		ctx->fn = async_callback;
		try {
			// async_callback moves to another thread, this one is for the SYCL runtime.
			queue.submit([&](sycl::handler& handler) {
				handler.host_task([ctx]() {
					ctx->fn(&ctx->async);
				});
			});
		} catch (...) {
			ccfree(ctx);
			throw;
		}
		return;
	}
	SYCL_ENFORCE_END
	// Either there is nothing to wait for, or we cannot wait. Somebody waits for this callback, call it in both cases.
	callback(callback_context);
}

int co_stream_compat_await(co_routine_t* const self, ccv_nnc_stream_context_t* const stream)
{
	SYCL_ENFORCE_BEGIN
	sycl::queue& queue = _ccv_nnc_stream_compat_device_local(stream)->queue;
	if (queue.ext_oneapi_empty())
		return 1;
	co_scheduler_t* const scheduler = self->scheduler;
	pthread_mutex_lock(&scheduler->mutex);
	++scheduler->stream_await_count;
	try {
		queue.submit([&](sycl::handler& handler) {
			handler.host_task([self, scheduler]() {
				pthread_mutex_lock(&scheduler->mutex);
				_co_prepend_task(scheduler, self);
				--scheduler->stream_await_count;
				pthread_cond_signal(&scheduler->wait);
				pthread_mutex_unlock(&scheduler->mutex);
			});
		});
	} catch (...) {
		--scheduler->stream_await_count;
		pthread_mutex_unlock(&scheduler->mutex);
		throw;
	}
	pthread_mutex_unlock(&scheduler->mutex);
	return 0;
	SYCL_ENFORCE_END
	return 1;
}

// MARK - Signal

typedef struct {
	std::mutex mutex; // Emit and wait can be on different threads.
	int emitted;
	int device;
	sycl::event event;
} ccv_nnc_sycl_signal_event_t;

typedef struct {
	ccv_nnc_stream_signal_t super;
	ccv_nnc_sycl_signal_event_t* signal;
} ccv_nnc_stream_compat_signal_t;

ccv_nnc_stream_signal_t* ccv_nnc_init_stream_signal(ccv_nnc_stream_signal_t* const signal)
{
	assert(CCV_STREAM_GET_CONTEXT(signal->type) == CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_stream_compat_signal_t* const compat_signal = (ccv_nnc_stream_compat_signal_t*)ccrealloc(signal, sizeof(ccv_nnc_stream_compat_signal_t));
	compat_signal->signal = new ccv_nnc_sycl_signal_event_t();
	return (ccv_nnc_stream_signal_t*)compat_signal;
}

void ccv_nnc_stream_compat_emit_signal(const ccv_nnc_stream_context_t* const stream, const ccv_nnc_stream_signal_t* const signal)
{
	SYCL_ENFORCE_BEGIN
	const sycl::event event = ccv_nnc_stream_context_get_queue(stream).ext_oneapi_submit_barrier();
	ccv_nnc_sycl_signal_event_t* const compat_signal = ((const ccv_nnc_stream_compat_signal_t*)signal)->signal;
	std::lock_guard<std::mutex> lock(compat_signal->mutex);
	compat_signal->event = event;
	compat_signal->device = _ccv_nnc_stream_compat_device_local(stream)->device;
	compat_signal->emitted = 1;
	SYCL_ENFORCE_END
}

// How many streams wait for a signal of another device. Each one keeps a thread for host tasks busy. What they wait for can be behind
// callbacks, which need a thread too, therefore, only half of the threads can wait. After that, the caller waits: everything
// before the signal is submitted already, and doesn't need the caller to finish.
static std::atomic<int> g_signal_wait_count(0);

typedef struct ccv_nnc_sycl_signal_wait_s {
	~ccv_nnc_sycl_signal_wait_s() { --g_signal_wait_count; }
} ccv_nnc_sycl_signal_wait_t;

static int _ccv_nnc_sycl_signal_wait_limit(void)
{
	static const int limit = [] {
		const char* const thread_count = getenv("SYCL_QUEUE_THREAD_POOL_SIZE");
		return (thread_count ? atoi(thread_count) : 1) / 2;
	}();
	return limit;
}

void ccv_nnc_stream_compat_wait_signal(const ccv_nnc_stream_context_t* const stream, const ccv_nnc_stream_signal_t* const signal)
{
	SYCL_ENFORCE_BEGIN
	ccv_nnc_sycl_signal_event_t* const compat_signal = ((const ccv_nnc_stream_compat_signal_t*)signal)->signal;
	sycl::event event;
	int device;
	{
		std::lock_guard<std::mutex> lock(compat_signal->mutex);
		if (!compat_signal->emitted)
			return;
		event = compat_signal->event;
		device = compat_signal->device;
	}
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream);
	if (device == _ccv_nnc_stream_compat_device_local(stream)->device)
	{
		(void)queue.ext_oneapi_submit_barrier({ event });
		return;
	}
	// Don't give the event of another context to the SYCL runtime as a dependency, neither for a barrier nor for a host task. If
	// there was a host task (a callback) before that event, the runtime uses a command that it deleted already, and crashes.
	if (++g_signal_wait_count > _ccv_nnc_sycl_signal_wait_limit())
	{
		--g_signal_wait_count;
		event.wait();
		return;
	}
	try {
		queue.submit([&](sycl::handler& handler) {
			handler.host_task([event]() mutable {
				const ccv_nnc_sycl_signal_wait_t wait;
				event.wait();
			});
		});
	} catch (...) {
		--g_signal_wait_count;
		throw;
	}
	SYCL_ENFORCE_END
}

void ccv_nnc_deinit_stream_signal(ccv_nnc_stream_signal_t* const signal)
{
	delete ((ccv_nnc_stream_compat_signal_t*)signal)->signal;
}

// MARK - Command Boundary

int ccv_nnc_sycl_exception(const uint32_t cmd)
{
	try {
		throw;
	} catch (const ccv_nnc_sycl_no_memory_t& e) {
		char suffix[96]; // For all commands together, one that fails makes the others fail.
		if (_ccv_nnc_sycl_failures("no memory").add(suffix, sizeof(suffix)))
			fprintf(stderr, "[ccv_nnc] %s: %s%s\n", ccv_nnc_cmd_name(cmd), e.what(), suffix);
	} catch (const std::exception& e) {
		(void)ccv_nnc_sycl_report(ccv_nnc_cmd_name(cmd), e);
	} catch (...) {
		fprintf(stderr, "[ccv_nnc] %s: unknown error\n", ccv_nnc_cmd_name(cmd));
	}
	return CCV_NNC_EXEC_INVALID;
}

void ccv_nnc_sycl_check_tensors(ccv_nnc_tensor_t* const* const tensors, const int tensor_size)
{
	int i;
	for (i = 0; i < tensor_size; i++)
		if (tensors[i] && (!tensors[i]->data.u8 || cuisfailed(tensors[i]->data.u8)) && ccv_nnc_tensor_count(tensors[i]->info) > 0)
			throw ccv_nnc_sycl_no_memory_t("a tensor has no memory, its allocation failed");
}

bool ccv_nnc_sycl_is_accessible(const ccv_nnc_stream_context_t* const stream_context, const void* const ptr)
{
	const int device = stream_context ? _ccv_nnc_stream_compat_device_local(stream_context)->device : g_current_device;
	ccv_nnc_sycl_memory_t memory;
	if (!_ccv_nnc_sycl_find_memory(ptr, &memory) || memory.kind == CCV_NNC_SYCL_MEMORY_FAILED)
		return false;
	return (memory.kind != CCV_NNC_SYCL_MEMORY_DEVICE && memory.kind != CCV_NNC_SYCL_MEMORY_MANAGED) || memory.device == device;
}

void ccv_nnc_sycl_check_devices(const ccv_nnc_stream_context_t* const stream_context, ccv_nnc_tensor_t* const* const tensors, const int tensor_size)
{
	int i;
	for (i = 0; i < tensor_size; i++)
		if (tensors[i] && CCV_TENSOR_GET_MEMORY(tensors[i]->info.type) == CCV_TENSOR_GPU_MEMORY && ccv_nnc_tensor_count(tensors[i]->info) > 0 && !ccv_nnc_sycl_is_accessible(stream_context, tensors[i]->data.u8))
			throw std::runtime_error("a tensor is not on the device that this command runs on");
}

// NaN in every float data type is a number with all bits set.
static void _ccv_nnc_sycl_host_set_nan(ccv_nnc_tensor_t* const tensor)
{
	const size_t datatype_size = CCV_GET_DATA_TYPE_SIZE(tensor->info.datatype);
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride((const ccv_nnc_tensor_view_t*)tensor, stride);
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	const size_t count = ccv_nnc_tensor_count(tensor->info);
	size_t i;
	for (i = 0; i < count; i++)
	{
		size_t rest = i;
		int64_t offset = 0;
		int j;
		for (j = nd - 1; j >= 0; j--)
		{
			offset += (int64_t)(rest % tensor->info.dim[j]) * stride[j];
			rest /= tensor->info.dim[j];
		}
		memset(tensor->data.u8 + offset * datatype_size, 0xff, datatype_size);
	}
}

// Nothing tells whoever runs a graph that one of its commands failed. With this, it is at least visible in the result.
void ccv_nnc_tensors_set_nan(ccv_nnc_tensor_t* const* const tensors, const int tensor_size, ccv_nnc_stream_context_t* const stream_context)
{
	static thread_local bool is_active = false;
	if (is_active) // The command below failed too.
		return;
	is_active = true;
	try {
		ccv_nnc_stream_context_t* const stream = stream_context && CCV_STREAM_GET_CONTEXT(stream_context->type) == CCV_STREAM_CONTEXT_GPU ? stream_context : 0;
		int i;
		for (i = 0; i < tensor_size; i++)
		{
			ccv_nnc_tensor_t* tensor = tensors[i];
			if (!tensor || !tensor->data.u8 || ccv_nnc_tensor_count(tensor->info) == 0 || !(CCV_GET_DATA_TYPE(tensor->info.datatype) & (CCV_64F | CCV_32F | CCV_16F | CCV_16BF)))
				continue;
			if (CCV_TENSOR_GET_MEMORY(tensor->info.type) == CCV_TENSOR_GPU_MEMORY)
			{
				if (ccv_nnc_sycl_is_accessible(stream, tensor->data.u8))
					ccv_nnc_cmd_exec(CMD_SET_FORWARD(NAN), ccv_nnc_no_hint, 0, 0, 0, &tensor, 1, stream);
				continue;
			}
			if (stream) // Something before this can write to it.
				ccv_nnc_synchronize_stream_context(stream);
			_ccv_nnc_sycl_host_set_nan(tensor);
		}
	} catch (const std::exception& e) {
		(void)ccv_nnc_sycl_report(__func__, e);
	}
	is_active = false;
}

void ccv_nnc_graph_exec_set_nan(const ccv_nnc_cmd_t cmd, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (cmd.cmd == CCV_NNC_CUSTOM_FORWARD || cmd.cmd == CCV_NNC_CUSTOM_BACKWARD)
		return; // What its status means isn't known here.
	const auto is_gpu = [](const ccv_nnc_tensor_t* const tensor) { return tensor && CCV_TENSOR_GET_MEMORY(tensor->info.type) == CCV_TENSOR_GPU_MEMORY; };
	if (std::any_of(inputs, inputs + input_size, is_gpu) || std::any_of(outputs, outputs + output_size, is_gpu))
		ccv_nnc_tensors_set_nan(outputs, output_size, stream_context);
}

// The number of tensors that are given, and how many of them are empty.
static std::pair<int, int> _ccv_nnc_sycl_count_empty(ccv_nnc_tensor_t* const* const tensors, const int tensor_size)
{
	std::pair<int, int> count = { 0, 0 };
	int i;
	for (i = 0; i < tensor_size; i++)
		if (tensors[i])
		{
			++count.first;
			if (ccv_nnc_tensor_count(tensors[i]->info) == 0)
				++count.second;
		}
	return count;
}

bool ccv_nnc_sycl_is_empty(ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size)
{
	const std::pair<int, int> output_count = _ccv_nnc_sycl_count_empty(outputs, output_size);
	if (output_count.first == 0 || output_count.second < output_count.first)
		return false;
	const std::pair<int, int> input_count = _ccv_nnc_sycl_count_empty(inputs, input_size);
	return input_count.first == 0 || input_count.second > 0;
}

struct ccv_nnc_sycl_managed_scope_t::state_t {
	sycl::queue& queue;
	std::vector<ccv_nnc_tensor_t*> inputs;
	std::vector<ccv_nnc_tensor_view_t> tensors;
	std::vector<ccv_nnc_sycl_memory_t> pinned;
	std::vector<ccv_nnc_sycl_memory_t> written;
	explicit state_t(sycl::queue& queue) : queue(queue) {}
	~state_t()
	{
		try {
			if (!pinned.empty())
			{
				sycl::event event;
				try {
					event = queue.ext_oneapi_submit_barrier();
				} catch (const sycl::exception&) {
					queue.wait();
				}
				for (const ccv_nnc_sycl_memory_t& memory : pinned)
					_ccv_nnc_sycl_offload_unpin(memory.device, memory.base, &queue, event);
			}
			// Nothing but this queue knows about the writes.
			if (!written.empty())
				queue.wait_and_throw();
			for (const ccv_nnc_sycl_memory_t& memory : written)
				_ccv_nnc_sycl_offload_remove(memory.device, memory.base);
		} catch (const std::exception& e) {
			(void)ccv_nnc_sycl_report("the end of a command with managed memory", e);
		}
	}
};

static void _ccv_nnc_sycl_outputs_written(ccv_nnc_tensor_t* const* const outputs, const int output_size)
{
	int i;
	for (i = 0; i < output_size; i++)
		if (outputs[i] && CCV_TENSOR_GET_MEMORY(outputs[i]->info.type) == CCV_TENSOR_GPU_MEMORY)
			ccv_nnc_sycl_written(outputs[i]->data.u8);
}

ccv_nnc_sycl_managed_scope_t::ccv_nnc_sycl_managed_scope_t(const ccv_nnc_stream_context_t* const stream_context, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size) : inputs(inputs), outputs(outputs), output_size(output_size)
{
	_ccv_nnc_sycl_outputs_written(outputs, output_size);
	if (!g_managed_count.load(std::memory_order_relaxed))
		return;
	const auto find = [](const ccv_nnc_tensor_t* const tensor, ccv_nnc_sycl_memory_t* const memory) {
		return tensor && CCV_TENSOR_GET_MEMORY(tensor->info.type) == CCV_TENSOR_GPU_MEMORY && _ccv_nnc_sycl_find_memory(tensor->data.u8, memory) && memory->kind == CCV_NNC_SYCL_MEMORY_MANAGED;
	};
	const auto start = [&] {
		if (!state)
			state.reset(new state_t(ccv_nnc_stream_context_get_queue(stream_context)));
	};
	ccv_nnc_sycl_memory_t memory;
	int i;
	for (i = 0; i < output_size; i++)
		if (find(outputs[i], &memory))
		{
			start();
			_ccv_nnc_sycl_offload_remove(memory.device, memory.base);
			state->written.push_back(memory);
		}
	std::vector<sycl::event> events;
	for (i = 0; i < input_size; i++)
	{
		if (!find(inputs[i], &memory))
			continue;
		start();
		if (state->inputs.empty())
		{
			state->inputs.assign(inputs, inputs + input_size);
			state->tensors.reserve(input_size); // These have to stay where they are.
			state->pinned.reserve(input_size);
		}
		bool is_ready;
		sycl::event ready;
		uint8_t* const data = _ccv_nnc_sycl_offload_pin(memory, &is_ready, &ready);
		if (!data) // Then the kernels read it from the host.
		{
			static std::atomic<int> reported(0);
			if (!reported.exchange(1))
				fprintf(stderr, "[ccv_nnc] no space on GPU %d for a copy of %.1f MiB of offloaded weights (at most %.1f MiB for these, CCV_SYCL_OFFLOAD_MEMORY_MB), kernels read them from system memory, which is slow\n", _ccv_nnc_sycl_id_from_device(memory.device), memory.size / 1048576., _ccv_nnc_sycl_offload_budget() / 1048576.);
			continue;
		}
		state->pinned.push_back(memory);
		if (!is_ready)
			events.push_back(ready);
		state->tensors.push_back(ccv_nnc_tensor_view_t());
		ccv_nnc_tensor_view_t* const tensor = &state->tensors.back();
		if (CCV_IS_TENSOR_VIEW(inputs[i]))
			*tensor = *(const ccv_nnc_tensor_view_t*)inputs[i];
		else
			*(ccv_nnc_tensor_t*)tensor = *inputs[i];
		tensor->data.u8 = data + ((uintptr_t)inputs[i]->data.u8 - memory.base);
		state->inputs[i] = (ccv_nnc_tensor_t*)tensor;
	}
	if (!events.empty())
		(void)state->queue.ext_oneapi_submit_barrier(events);
	if (state && !state->inputs.empty())
		this->inputs = state->inputs.data();
}

ccv_nnc_sycl_managed_scope_t::~ccv_nnc_sycl_managed_scope_t()
{
	_ccv_nnc_sycl_outputs_written(outputs, output_size); // The command can have used one of them as a weight before it wrote it.
}

// MARK - oneDNN

#ifdef HAVE_ONEDNN
// What the commands know about oneDNN is from the headers, in particular from this snapshot. Another library can be found at run time.
static void _ccv_nnc_sycl_dnnl_check_version(void)
{
	static std::once_flag once;
	std::call_once(once, [] {
		const dnnl::version_t* const version = dnnl::version();
		const char* const hash = version->hash ? version->hash : "";
		if (version->major != DNNL_VERSION_MAJOR || version->minor != DNNL_VERSION_MINOR || version->patch != DNNL_VERSION_PATCH || strcmp(hash, DNNL_VERSION_HASH) != 0)
			fprintf(stderr, "[ccv_nnc] the oneDNN library is %d.%d.%d (%s), but this was compiled for %d.%d.%d (%s)\n", version->major, version->minor, version->patch, hash, DNNL_VERSION_MAJOR, DNNL_VERSION_MINOR, DNNL_VERSION_PATCH, DNNL_VERSION_HASH);
	});
}

static ccv_nnc_sycl_device_t& _ccv_nnc_sycl_dnnl_device(const int device)
{
	ccv_nnc_sycl_device_t& sycl_device = _ccv_nnc_sycl_device(device);
	std::call_once(sycl_device.dnnl_once, [&] {
		_ccv_nnc_sycl_dnnl_check_version();
		sycl_device.dnnl_engine.reset(new dnnl::engine(dnnl::sycl_interop::make_engine(sycl_device.device, sycl_device.context)));
		sycl_device.dnnl_null_stream.reset(new dnnl::stream(dnnl::sycl_interop::make_stream(*sycl_device.dnnl_engine, sycl_device.null_queue)));
	});
	return sycl_device;
}

const dnnl::engine& ccv_nnc_stream_context_get_dnnl_engine(const ccv_nnc_stream_context_t* const stream_context)
{
	return *_ccv_nnc_sycl_dnnl_device(stream_context ? _ccv_nnc_stream_compat_device_local(stream_context)->device : g_current_device).dnnl_engine;
}

const dnnl::stream& ccv_nnc_stream_context_get_dnnl_stream(const ccv_nnc_stream_context_t* const stream_context)
{
	if (!stream_context)
	{
		(void)ccv_nnc_stream_context_get_queue(0); // For its order.
		return *_ccv_nnc_sycl_dnnl_device(g_current_device).dnnl_null_stream;
	}
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_context);
	if (!device_local->dnnl_stream)
		device_local->dnnl_stream.reset(new dnnl::stream(dnnl::sycl_interop::make_stream(*_ccv_nnc_sycl_dnnl_device(device_local->device).dnnl_engine, device_local->queue)));
	return *device_local->dnnl_stream;
}
#endif
