include ../../config.mk

SYCLFLAGS := -O3 -Wall -I"../../" $(SYCLFLAGS)

SRCS := ccv_nnc_compat_sycl.cpp ccv_nnc_chain_sycl.cpp ccv_nnc_move_sycl.cpp ccv_nnc_palettize_sycl.cpp

SRC_OBJS := $(patsubst %.cpp,%.o,$(SRCS))

.PHONY: release all lib clean libnnc-compat-sycl.o

release: all

include ../../scheme.mk

all: lib

lib: libnnc-compat-sycl.o

clean:
	rm -f *.o *.d

# The device link must see the unmerged objects, "ld -r" concatenates the offload bundles and corrupts them.
# This is a real file (not phony) because with ahead-of-time targets it runs the GPU compiler on every kernel.
libnnc-compat-sycl-device.o: $(SRC_OBJS)
	$(SYCLCC) $(SYCL_LINK_FLAGS) -fsycl-link $^ -o $@

# Nothing references the device object (it only has a constructor to register the device images), hence, it has
# to be merged with the host objects, otherwise the linker drops it from libccv.a and every kernel is missing.
libnnc-compat-sycl.o: $(SRC_OBJS) libnnc-compat-sycl-device.o
	ld -r $^ -o $@
	objcopy $(SYCL_STRIP_BUNDLES) $@

# Not .dep.mk, "make clean" would make a broken one if SYCL is not configured, and scanning with icpx takes a second for each file.
%.o: %.cpp
	$(SYCLCC) $< -o $@ -c $(SYCLFLAGS) -MMD -MP -MF $(@:.o=.d)

-include $(patsubst %.cpp,%.d,$(SRCS))
