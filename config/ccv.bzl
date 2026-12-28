load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")
load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def _ccv_setting_impl(repository_ctx):
    defines = []
    copts = []
    linkopts = []
    cuda_deps = []
    cuda_linkopts = []
    if repository_ctx.attr.have_cblas:
        defines.append("HAVE_CBLAS")
        linkopts += repository_ctx.attr.cblas_linkopts
    if repository_ctx.attr.have_libpng:
        defines.append("HAVE_LIBPNG")
        linkopts.append("-lpng")
    if repository_ctx.attr.have_libjpeg:
        defines.append("HAVE_LIBJPEG")
        linkopts.append("-ljpeg")
    if repository_ctx.attr.have_fftw3:
        defines.append("HAVE_FFTW3")
        linkopts += ["-lfftw3", "-lfftw3f"]
    if repository_ctx.attr.have_pthread:
        defines.append("HAVE_PTHREAD")
        linkopts.append("-lpthread")
    if repository_ctx.attr.have_accelerate_framework:
        defines.append("HAVE_ACCELERATE_FRAMEWORK")
        linkopts += ["-framework", "Accelerate"]
    if repository_ctx.attr.have_gsl:
        defines.append("HAVE_GSL")
        linkopts += ["-lgsl", "-lgslcblas"]
    if repository_ctx.attr.have_cudnn:
        defines.append("HAVE_CUDNN")
        cuda_linkopts.append("-lcudnn")
    if repository_ctx.attr.have_nccl:
        defines.append("HAVE_NCCL")
        cuda_linkopts.append("-lnccl")
        cuda_deps.append("@local_config_nccl//:nccl")
    if repository_ctx.attr.use_system_cub:
        defines.append("USE_SYSTEM_CUB")
    if repository_ctx.attr.use_openmp:
        defines.append("USE_OPENMP")
        copts.append("-fopenmp")
        linkopts.append("-fopenmp")
    if repository_ctx.attr.use_dispatch:
        defines.append("USE_DISPATCH")
        copts.append("-fblocks")
        # libdispatch and the blocks runtime are part of libSystem on Darwin.
        if not repository_ctx.os.name.startswith("mac os"):
            linkopts += ["-ldispatch", "-lBlocksRuntime"]
    # SYCL is only used with --define=using_sycl=true, it is fine for these paths to not exist otherwise.
    # Resolve the "latest" symlink, otherwise a compiler upgrade doesn't change any action key and (disk) caches go stale.
    sycl_root = repository_ctx.attr.sycl_root
    onednn_root = repository_ctx.attr.onednn_root
    # Looking whether a path exists doesn't make Bazel run this again when that changes, watching it does (since Bazel 7.1).
    if hasattr(repository_ctx, "watch"):
        repository_ctx.watch(sycl_root + "/bin/icpx")
        repository_ctx.watch(onednn_root + "/include/oneapi/dnnl/dnnl_sycl.hpp")
    if repository_ctx.path(sycl_root).exists:
        sycl_root = str(repository_ctx.path(sycl_root).realpath)
    sycl_defines = ["HAVE_SYCL"]
    # Use DT_RPATH, it applies to the dependencies of libdnnl.so too (which has no runpath of its own).
    sycl_linkopts = ["-L" + sycl_root + "/lib", "-lsycl", "-lstdc++", "-Wl,--disable-new-dtags", "-Wl,-rpath," + sycl_root + "/lib"]
    sycl_include_dirs = []
    if repository_ctx.path(onednn_root + "/include/oneapi/dnnl/dnnl_sycl.hpp").exists:
        sycl_defines.append("HAVE_ONEDNN")
        sycl_linkopts += ["-L" + onednn_root + "/lib", "-ldnnl", "-Wl,-rpath," + onednn_root + "/lib"]
        sycl_include_dirs.append(onednn_root + "/include")
    config = {
        "%{ccv_setting_sycl_root}": repr(sycl_root),
        "%{ccv_setting_sycl_targets}": str(repository_ctx.attr.sycl_targets),
        "%{ccv_setting_sycl_include_dirs}": str(sycl_include_dirs),
        "%{ccv_setting_sycl_linkopts}": str(sycl_linkopts),
        "%{ccv_setting_sycl_defines}": str(sycl_defines),
        "%{ccv_setting_defines}": str(defines),
        "%{ccv_setting_copts}": str(copts),
        "%{ccv_setting_linkopts}": str(linkopts),
        "%{ccv_setting_cuda_deps}": str(cuda_deps),
        "%{ccv_setting_cuda_linkopts}": str(cuda_linkopts)
    }
    repository_ctx.template("config/BUILD", Label("//config:ccv_setting.BUILD.tpl"), config)
    repository_ctx.template("config/build_defs.bzl", Label("//config:build_defs.bzl.tpl"), config)

# Manual configuration
ccv_setting = repository_rule(
    implementation =_ccv_setting_impl,
    attrs = {
        "have_cblas": attr.bool(),
        "cblas_linkopts": attr.string_list(default = ["-lcblas", "-latlas"]),
        "have_libpng": attr.bool(),
        "have_libjpeg": attr.bool(),
        "have_fftw3": attr.bool(),
        "have_pthread": attr.bool(),
        "have_accelerate_framework": attr.bool(),
        "have_gsl": attr.bool(),
        "have_cudnn": attr.bool(),
        "have_nccl": attr.bool(),
        "use_system_cub": attr.bool(),
        "use_openmp": attr.bool(),
        "use_dispatch": attr.bool(),
        "sycl_root": attr.string(default = "/opt/intel/oneapi/compiler/latest"),
        "sycl_targets": attr.string_list(default = ["intel_gpu_bmg_g21", "spir64"]),
        "onednn_root": attr.string(default = "/usr/local")
    }
)

# Setup dependencies
def _maybe(repo_rule, name, **kwargs):
    """Executes the given repository rule if it hasn't been executed already.
    Args:
      repo_rule: The repository rule to be executed (e.g., `http_archive`.)
      name: The name of the repository to be defined by the rule.
      **kwargs: Additional arguments passed directly to the repository rule.
    """
    if not native.existing_rule(name):
        repo_rule(name = name, **kwargs)

def ccv_deps():
    _maybe(
        git_repository,
        name = "bazel_skylib",
        remote = "https://github.com/bazelbuild/bazel-skylib.git",
        commit = "528e4241345536c487cca8b11db138104bb3bd68",
        shallow_since = "1601067301 +0200"
    )

    _maybe(
        git_repository,
        name = "build_bazel_rules_cuda",
        remote = "https://github.com/liuliu/rules_cuda.git",
	    commit = "73a24ae7205766427c8b159acd9326729abef3d4",
	    shallow_since = "1753382341 -0400"
    )
    _maybe(
        http_archive,
        name = "sqlite3",
        sha256 = "9ad6d16cbc1df7cd55c8b55127c82a9bca5e9f287818de6dc87e04e73599d754",
        urls = ["https://www.sqlite.org/2025/sqlite-amalgamation-3500300.zip"],
        build_file = "@ccv//:external/sqlite3.BUILD"
    )
