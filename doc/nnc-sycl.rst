NNC on Intel GPUs with SYCL
===========================

The SYCL backend (``CCV_NNC_BACKEND_GPU_SYCL``) runs inference on Intel GPUs with the oneAPI DPC++ compiler and Level Zero. It implements the same functions as the CUDA backend (``lib/nnc/gpu/ccv_nnc_compat.h``), hence, a build has either CUDA or SYCL. There are no backward passes.

Build
-----

The DPC++ compiler is needed, and `oneDNN <https://github.com/uxlfoundation/oneDNN>`__ built with ``-DDNNL_CPU_RUNTIME=SYCL -DDNNL_GPU_RUNTIME=SYCL`` (3.16 is what was tested). Without oneDNN there is no matrix multiplication, convolution and attention.

.. code-block:: sh

	cd lib
	./configure --with-sycl --with-sycl-targets=intel_gpu_bmg_g21,spir64
	make
	cd ../test/int/nnc
	make

===========================  ==============================  ===============================================================
Option                       Default                         What it is
===========================  ==============================  ===============================================================
``--with-sycl``              no                              Where the compiler is. Without a path:
                                                             ``/opt/intel/oneapi/compiler/latest``
``--with-sycl-targets``      ``spir64``                      ``spir64`` compiles kernels at their first use. Anything else
                                                             compiles them now, and needs ``ocloc`` (``intel-ocloc``)
``--with-onednn``            ``/usr/local``                  Where oneDNN is
===========================  ==============================  ===============================================================

With Bazel it is ``--define=using_sycl=true``, the rule that calls icpx is in ``config/sycl.bzl``.

Source
------

``lib/nnc/sycl`` has memory, streams, signals and what the commands share (``ccv_nnc_sycl.hpp``). The commands are in ``lib/nnc/cmd/<group>/sycl/ccv_nnc_<command>_sycl.cpp``. Run ``build-cmd.rb`` after adding one, it finds the files by their ``REGISTER_COMMAND_BACKEND``. The body of a command goes between ``CCV_NNC_SYCL_BEGIN`` and ``CCV_NNC_SYCL_END``: no C++ exception can leave it, and offloaded weights are copied to the GPU for it.

Tests
-----

``test/int/nnc/sycl.*.tests`` compare with the CPU backend in every data type (``nnc_parity.h``). The tests for CUDA are compiled for this backend as well, and the ones for MPS with ``make SYCL_ALIAS_MPS=1``. Many of these have cases for commands or data types that are not there and abort, therefore, run each case in its own process:

.. code-block:: sh

	make cases CASES="-k gemm sycl.gemm.tests cublas.tests"
	./run-cases.py -o results.tsv
	./run-cases.py -b results.tsv # Only fails for what passed before.

``sycl.runtime.tests`` fills the memory of the GPU, run it when nothing else uses it. A kernel that reads or writes out of bounds resets the GPU for every process.

Quantized Weights
-----------------

===========================================  ==========================================================================
Format                                       Commands
===========================================  ==========================================================================
Palettes of 4 to 8 bits, 8 bits by row       All that take weights: matrix multiplication, segmented matrix
(``CCV_NNC_QX_8I_ROWWISE``)                  multiplication, convolution, attention and index select
``CCV_NNC_QX_8I_ROWWISE_Q2_K`` to            The same, with and without ``CCV_NNC_QX_8I_ROWWISE_HADAMARD_256``
``CCV_NNC_QX_8I_ROWWISE_Q6_K``
Anything else: IQ, NVFP4, MXFP4, TMCQ, FTQ   None, these are refused. The codecs that CUDA has in addition are not there
===========================================  ==========================================================================

With ``CCV_NNC_QX_8I_ROWWISE_HADAMARD_256`` (such as the 4-bit S versions of the models for Draw Things), the codes are the ones of the weights times a rotation R, in blocks of 256 columns. R is its own inverse. Matrix multiplications with transposed weights rotate the activations and multiply the codes as they are stored, since a W\ :sup:`T` = (a R) (W R)\ :sup:`T`. That takes as long as without the rotation if the activations are quantized to 8 bits as well, and 6 to 13% longer if not, or up to 50% if there are far fewer output than input channels. The other commands, and other layouts of the weights, rotate the weights back when they unpack them.

If the activations are not quantized (fewer than 1024 rows, fewer than 1536 channels, FP32, or ``CCV_SYCL_GEMM_INT8_ACTIVATIONS=0``), the rotated ones have the data type of the activations. In FP16 this needs headroom: a block of 256 activations with a norm (the square root of the sum of squares) above 65504 can overflow, although each of them is finite and the result would be, too. The output is Inf or NaN then. The CUDA backend also rotates in the data type of the activations where it multiplies the codes. For comparison, the largest norm in Krea 2 Turbo is about 1500. BF16 and FP32 don't have this limit.

Shared Kernels
--------------

Normalizations and elementwise commands wait for memory, and models have many of them next to each other. If a command is the only one that reads what the command before wrote, both can share a kernel, and the tensor in between is never written. ``ccv_nnc_symbolic_graph_compile`` finds these tensors, ``ccv_nnc_graph_run.c`` asks before every command, and ``lib/nnc/sycl/ccv_nnc_chain_sycl.cpp`` has the sequences. The results have the same bits as the ones of separate commands, since each value is rounded to the data type of the tensor in between.

That is only for graphs that are compiled from a symbolic one and run with a static schedule. A tensor that is in ``tensor_binds`` or ``outputs`` of ``ccv_nnc_symbolic_graph_compile`` is always written, therefore, add the ones there that you want to look at. With ``CCV_SYCL_CHAIN=0``, or if the commands are printed (``CCV_CLI_INFO``), all of them run on their own.

Memory
------

An allocation is refused rather than paged to system memory, that is around 70 times slower. What decides is how much memory the driver says is free, which includes what other processes use, plus what ccv keeps for itself:

* Allocating and freeing a block takes the driver 0.1 to 0.3 ms, and one image makes thousands of these. ``cufree`` waits until no kernel uses the block any more, then puts it into a pool, and ``cumalloc`` takes it from there for about the same size. The pool counts as free memory everywhere, goes back to the driver before an allocation is refused, has at most an eighth of the GPU, and takes nothing while less than an eighth of the GPU is free. A block that nobody took for 10 seconds goes back as well. For other processes the pool is memory in use.
* Some weights have to be prepared before a command can use them: palettes and the packed 8-bit formats are decoded, and convolutions want the layout of oneDNN. The result stays on the GPU, up to a third of it, such that the next step doesn't do this again. It counts as free memory, goes away before an allocation is refused, or after 30 seconds without use, and whatever writes to the weights makes it invalid. For other processes this is memory in use, too.
* Weights that stay in system memory (``CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND`` or the ones that don't fit) also go into a pool when they are freed. The driver wants pages of 4 MiB for them, and to have enough of these, the kernel drops the page cache: 30 GiB for a model with 6 GiB were seen, and then the next request reads the model from the disk again. The pool takes at most half of the memory that would be free without it, and gives it back after 5 minutes without use (``CCV_SYCL_OFFLOAD_POOL_SECONDS``), before an allocation is refused, or as soon as less than 4 GiB are available on the machine.
* The driver has a cache of its own, but only if the process sees a single GPU. It keeps up to 8% of the memory for 10 seconds after it was freed, says that it is in use, and has no call to get it back. ccv turns it off when the program starts, with ``NEOReadDebugKeys=1`` and ``ExperimentalEnableDeviceAllocationCache=0``, unless these variables are set already. If the driver keeps memory nevertheless, an allocation that needs it waits for it.

``ZE_AFFINITY_MASK`` chooses the GPUs that a process can see: with ``0``, there is only the first one, and with ``1`` only the second one, which then is GPU 0. A process that can see a GPU has a few MiB on it, also if it doesn't use it. Other than that, the mask changes neither speed nor memory: requests take the same time within 1%, and need the same memory within 1%. This was different before there was the pool: with one visible GPU, the cache of the driver made requests 2 to 10% faster, and they needed 0.5 to 1.5 GiB more.

Weights reach the GPU through two staging buffers of 16 MiB. Up to 4 threads fill them, from memory or from a file, at 25 GB/s for tensors of 24 MiB and more if the file is in the page cache. That is what PCIe 5.0 x8 can take. One thread does it alone for a mapped file that has to come from the disk, since the kernel reads ahead best for a single reader. The 3 additional threads end after a second without work.

What fails for lack of memory makes a lot of other commands fail. Only the first 3 of these lines are printed, then the 10th, the 100th and so on, until nothing has failed for 10 seconds.

Environment
-----------

=====================================  =========  =======================================================================
Variable                               Default    What it does
=====================================  =========  =======================================================================
``CCV_SYCL_RESERVED_MEMORY_MB``        256        GPU memory that is never allocated
``CCV_SYCL_ACTIVATION_MEMORY_MB``      3072       GPU memory that weights leave free, the others go to system memory
``CCV_SYCL_OFFLOAD_MEMORY_MB``         1024       GPU memory for copies of the weights in system memory
``CCV_SYCL_OFFLOAD_POOL_SECONDS``      300        How long system memory of weights is kept after it was freed, for the next ones
``CCV_SYCL_POOL_MEMORY_MB``            unset      GPU memory that is kept after it was freed, for the next allocations. Unset:
                                                  an eighth of the GPU, 0: none
``CCV_SYCL_WEIGHT_CACHE_MEMORY_MB``    unset      GPU memory for weights that are prepared for a command, and used so often that
                                                  it is worth it. Unset: at most a third of the GPU, 0: none
``CCV_SYCL_GEMM_INT8_ACTIVATIONS``     unset      Large multiplications with 8-bit weights use 8-bit activations. Unset: not
                                                  if there are fewer output than input channels, unless the weights are
                                                  rotated (``CCV_NNC_QX_8I_ROWWISE_HADAMARD_256``), 0: never, 1: always
``CCV_SYCL_CHAIN``                     1          0 runs each command of a graph on its own, see Shared Kernels
``CCV_SYCL_ABORT_ON_FAILURE``          0          1 aborts at the first command that fails
``CCV_SYCL_EXIT_ON_DEVICE_LOST``       1          0 keeps the process running with errors when a GPU is lost, otherwise it
                                                  exits with status 75
``ZE_AFFINITY_MASK``                   unset      Of the driver: the GPUs this process can see, for example ``0`` or ``1``.
                                                  Unset: all of them
=====================================  =========  =======================================================================
