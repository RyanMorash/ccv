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

Environment
-----------

=====================================  =========  =======================================================================
Variable                               Default    What it does
=====================================  =========  =======================================================================
``CCV_SYCL_RESERVED_MEMORY_MB``        256        GPU memory that is never allocated
``CCV_SYCL_ACTIVATION_MEMORY_MB``      3072       GPU memory that weights leave free, the others go to system memory
``CCV_SYCL_OFFLOAD_MEMORY_MB``         1024       GPU memory for copies of the weights in system memory
``CCV_SYCL_GEMM_INT8_ACTIVATIONS``     unset      Large multiplications with 8-bit weights use 8-bit activations. Unset: not
                                                  if there are fewer output than input channels, 0: never, 1: always
``CCV_SYCL_ABORT_ON_FAILURE``          0          1 aborts at the first command that fails
``CCV_SYCL_EXIT_ON_DEVICE_LOST``       1          0 keeps the process running with errors when a GPU is lost, otherwise it
                                                  exits with status 75
=====================================  =========  =======================================================================
