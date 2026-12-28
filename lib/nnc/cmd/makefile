include ../../config.mk
include config.mk

CMD_OBJS := $(patsubst %.c,%.o,$(patsubst %.cu,%.o,$(CMD_SRCS)))
CUDA_CMD_OBJS := $(patsubst %.c,%.o,$(patsubst %.cu,%.o,$(CUDA_CMD_SRCS)))
MPS_CMD_OBJS := $(patsubst %.c,%.o,$(patsubst %.m,%.o,$(MPS_CMD_SRCS)))
SYCL_CMD_OBJS := $(patsubst %.c,%.o,$(patsubst %.cpp,%.o,$(SYCL_CMD_SRCS)))

CFLAGS := -O3 -Wall -I"../../" -I".." $(CFLAGS)
NVFLAGS := -O3 -I"../../" -I".." $(NVFLAGS)
SYCLFLAGS := -O3 -Wall -I"../../" -I".." $(SYCLFLAGS)

ifeq ($(CUDA_CMD_LIB),)
CUDA_CMD_SRCS :=
endif
ifeq ($(MPS_CMD_LIB),)
MPS_CMD_SRCS :=
endif
ifeq ($(SYCL_CMD_LIB),)
SYCL_CMD_SRCS :=
endif

.PHONY: release all lib clean cmd libnnc-cmd.o $(CUDA_CMD_LIB) $(MPS_CMD_LIB) $(SYCL_CMD_LIB)

release: all

include ../../scheme.mk

all: lib

lib: libnnc-cmd.o

clean:
	find . -type f -name '*.o' -exec rm {} +
	find . -type f -path '*/sycl/*.d' -exec rm {} +

cmd:
	./build-cmd.rb .

libnnc-cmd.o: $(CMD_OBJS) $(CUDA_CMD_LIB) $(MPS_CMD_LIB) $(SYCL_CMD_LIB)
	ld -r $^ -o $@

libnnc-cmd-cuda.o: $(CUDA_CMD_OBJS)
	ld -r $^ -o $@

libnnc-cmd-mps.o: $(MPS_CMD_OBJS)
	ld -r $^ -o $@

# The device link must see the unmerged objects, "ld -r" concatenates the offload bundles and corrupts them.
# This is a real file (not phony) because with ahead-of-time targets it runs the GPU compiler on every kernel.
libnnc-cmd-sycl-device.o: $(SYCL_CMD_OBJS)
	$(SYCLCC) $(SYCL_LINK_FLAGS) -fsycl-link $^ -o $@

# Nothing references the device object (it only has a constructor to register the device images), hence, it has
# to be merged with the host objects, otherwise the linker drops it from libccv.a and every kernel is missing.
libnnc-cmd-sycl.o: $(SYCL_CMD_OBJS) libnnc-cmd-sycl-device.o
	ld -r $^ -o $@
	objcopy $(SYCL_STRIP_BUNDLES) $@

%.o: %.c
	$(CC) $< -o $@ -c $(CFLAGS)

%.o: %.m
	$(CC) $< -o $@ -c $(CFLAGS)

%.o: %.cu
	$(NVCC) $< -o $@ -c $(NVFLAGS)

# The dependencies come from here and not from .dep.mk, scanning with icpx takes a second for each file.
%.o: %.cpp
	$(SYCLCC) $< -o $@ -c $(SYCLFLAGS) -MMD -MP -MF $(@:.o=.d)

dep: .dep.mk
.dep.mk: $(CMD_SRCS) $(CUDA_CMD_SRCS) $(MPS_CMD_SRCS)
	echo '' > .dep.mk
	for CMD_SRC in $(patsubst %.cu,,$^) ; do \
		$(CC) $(CFLAGS) -MM $$CMD_SRC | sed -e 's/^.*\://g' | (echo "$${CMD_SRC%%.*}.o: \\" && cat) >> .dep.mk ; \
	done
ifneq ($(CUDA_CMD_LIB),)
	for CUDA_CMD_SRC in $(patsubst %.m,,$(patsubst %.c,,$^)) ; do \
		$(NVCC) $(NVFLAGS) -M $$CUDA_CMD_SRC | sed -e 's/^.*\://g' | (echo "$${CUDA_CMD_SRC%%.*}.o: \\" && cat) >> .dep.mk ; \
	done
endif

-include .dep.mk

-include $(patsubst %.cpp,%.d,$(SYCL_CMD_SRCS))
