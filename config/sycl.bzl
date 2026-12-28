"""Build SYCL sources with the oneAPI DPC++ compiler into a library that any C++ / Swift linker can link.

Unlike cuda_library (which swaps the whole crosstool), only the SYCL files go through icpx. The rule runs the SYCL
device link itself (-fsycl-link), and merges host objects and device images into one relocatable object, so the final
link can be done by clang, gcc or swiftc without any knowledge of SYCL.
"""

load("@bazel_tools//tools/cpp:toolchain_utils.bzl", "find_cpp_toolchain", "use_cpp_toolchain")

def _sycl_library_impl(ctx):
    cc_toolchain = find_cpp_toolchain(ctx)
    feature_configuration = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    deps_info = cc_common.merge_cc_infos(cc_infos = [dep[CcInfo] for dep in ctx.attr.deps])
    context = deps_info.compilation_context
    icpx = ctx.attr.compiler_root + "/bin/icpx"

    args = ctx.actions.args()
    args.add_all(["-fsycl", "-fsycl-id-queries-range=size_t", "-std=gnu++17", "-fPIC", "-O3", "-no-intel-lib", "-fp-model=precise"])
    if ctx.attr.targets:
        args.add("-fsycl-targets=" + ",".join(ctx.attr.targets))
    args.add_all(ctx.attr.copts)
    args.add_all(depset(transitive = [context.defines, context.local_defines]), format_each = "-D%s")
    args.add_all(ctx.attr.defines, format_each = "-D%s")
    args.add_all(context.quote_includes, before_each = "-iquote")
    args.add_all(context.includes, format_each = "-I%s")
    args.add_all(context.system_includes, before_each = "-isystem")
    args.add_all(ctx.attr.include_dirs, format_each = "-I%s")

    # icpx shells out to ocloc (from PATH) and ld for ahead-of-time targets, and needs a HOME-less, setvars-less run.
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    objects = []
    headers = depset(ctx.files.hdrs, transitive = [context.headers])
    for src in ctx.files.srcs:
        if src.extension != "cpp":
            continue
        obj = ctx.actions.declare_file("_sycl_objs/%s/%s.o" % (ctx.label.name, src.short_path.replace("../", "").replace("/", "_")))
        ctx.actions.run(
            executable = icpx,
            arguments = [args, "-c", src.path, "-o", obj.path],
            inputs = depset([f for f in ctx.files.srcs if f.extension != "cpp"] + [src], transitive = [headers]),
            outputs = [obj],
            env = env,
            mnemonic = "SyclCompile",
            progress_message = "Compiling SYCL %s" % src.short_path,
        )
        objects.append(obj)

    device = ctx.actions.declare_file("_sycl_objs/%s/device.o" % ctx.label.name)
    link_args = ctx.actions.args()
    # The device link needs to know the range too, otherwise the runtime rejects anything above 2^31 - 1 work-items.
    link_args.add_all(["-fsycl", "-fsycl-id-queries-range=size_t", "-fPIC"])
    if ctx.attr.targets:
        link_args.add("-fsycl-targets=" + ",".join(ctx.attr.targets))
    link_args.add_all(ctx.attr.device_linkopts)
    link_args.add("-fsycl-link")
    link_args.add_all(objects)
    link_args.add("-o", device)
    ctx.actions.run(
        executable = icpx,
        arguments = [link_args],
        inputs = objects,
        outputs = [device],
        env = env,
        mnemonic = "SyclDeviceLink",
        progress_message = "Linking SYCL device code %s" % ctx.label.name,
    )

    library = ctx.actions.declare_file("lib%s.a" % ctx.label.name)
    merged = ctx.actions.declare_file("_sycl_objs/%s/%s.o" % (ctx.label.name, ctx.label.name))
    ctx.actions.run_shell(
        command = "ld -r %s %s -o %s && objcopy -w -R '__CLANG_OFFLOAD_BUNDLE__sycl-*-unknown-unknown*' -R '__CLANG_OFFLOAD_BUNDLE__host-*' %s && rm -f %s && ar rcsD %s %s" % (
            " ".join([o.path for o in objects]),
            device.path,
            merged.path,
            merged.path,
            library.path,
            library.path,
            merged.path,
        ),
        inputs = objects + [device],
        outputs = [merged, library],
        env = env,
        mnemonic = "SyclArchive",
        progress_message = "Archiving SYCL %s" % ctx.label.name,
    )

    library_to_link = cc_common.create_library_to_link(
        actions = ctx.actions,
        feature_configuration = feature_configuration,
        cc_toolchain = cc_toolchain,
        pic_static_library = library,
        static_library = library,
        alwayslink = True,
    )
    linking_context = cc_common.create_linking_context(
        linker_inputs = depset([cc_common.create_linker_input(
            owner = ctx.label,
            libraries = depset([library_to_link]),
            user_link_flags = depset(ctx.attr.linkopts),
        )]),
    )
    compilation_context = cc_common.create_compilation_context(
        headers = depset(ctx.files.hdrs),
        defines = depset(ctx.attr.defines),
    )
    return [
        DefaultInfo(files = depset([library])),
        cc_common.merge_cc_infos(
            direct_cc_infos = [CcInfo(compilation_context = compilation_context, linking_context = linking_context)],
            cc_infos = [deps_info],
        ),
    ]

sycl_library = rule(
    implementation = _sycl_library_impl,
    attrs = {
        "srcs": attr.label_list(allow_files = [".cpp", ".h", ".hpp"]),
        "hdrs": attr.label_list(allow_files = True),
        "deps": attr.label_list(providers = [CcInfo]),
        "copts": attr.string_list(),
        "defines": attr.string_list(),
        "linkopts": attr.string_list(),
        "device_linkopts": attr.string_list(),
        "include_dirs": attr.string_list(),
        "targets": attr.string_list(),
        "compiler_root": attr.string(default = "/opt/intel/oneapi/compiler/latest"),
        # find_cpp_toolchain needs this with --incompatible_enable_cc_toolchain_resolution=false (used by Draw Things).
        "_cc_toolchain": attr.label(default = Label("@bazel_tools//tools/cpp:current_cc_toolchain")),
    },
    fragments = ["cpp"],
    toolchains = use_cpp_toolchain(),
    provides = [CcInfo],
)
