
def ccv_default_copts():
    return select({
        "//config:arm_build": ["-mfpu=neon", "-mfloat-abi=hard"],
        "//config:x86_build": ["-msse2"],
        "//conditions:default": []
    }) + %{ccv_setting_copts}

def ccv_sycl_root():
    return %{ccv_setting_sycl_root}

def ccv_sycl_targets():
    return %{ccv_setting_sycl_targets}

def ccv_sycl_include_dirs():
    return %{ccv_setting_sycl_include_dirs}

def ccv_sycl_linkopts():
    return %{ccv_setting_sycl_linkopts}
