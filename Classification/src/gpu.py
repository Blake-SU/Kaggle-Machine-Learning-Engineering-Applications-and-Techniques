import ctypes as c
from functools import lru_cache


def opencl_inventory():
    api = c.WinDLL("OpenCL.dll")
    api.clGetPlatformIDs.argtypes = [c.c_uint, c.POINTER(c.c_void_p), c.POINTER(c.c_uint)]
    api.clGetPlatformInfo.argtypes = [
        c.c_void_p,
        c.c_uint,
        c.c_size_t,
        c.c_void_p,
        c.POINTER(c.c_size_t),
    ]
    api.clGetDeviceIDs.argtypes = [
        c.c_void_p,
        c.c_ulonglong,
        c.c_uint,
        c.POINTER(c.c_void_p),
        c.POINTER(c.c_uint),
    ]
    api.clGetDeviceInfo.argtypes = [
        c.c_void_p,
        c.c_uint,
        c.c_size_t,
        c.c_void_p,
        c.POINTER(c.c_size_t),
    ]

    def check(code):
        if code:
            raise RuntimeError(f"OpenCL error {code}")

    def string(fn, handle, field):
        size = c.c_size_t()
        check(fn(handle, field, 0, None, c.byref(size)))
        value = c.create_string_buffer(size.value)
        check(fn(handle, field, size.value, value, None))
        return value.value.decode("utf-8", errors="replace")

    count = c.c_uint()
    check(api.clGetPlatformIDs(0, None, c.byref(count)))
    platforms = (c.c_void_p * count.value)()
    check(api.clGetPlatformIDs(count.value, platforms, None))
    rows = []
    for pi, platform in enumerate(platforms):
        name = string(api.clGetPlatformInfo, platform, 0x0902)
        vendor = string(api.clGetPlatformInfo, platform, 0x0903)
        devices_n = c.c_uint()
        status = api.clGetDeviceIDs(platform, 0xFFFFFFFF, 0, None, c.byref(devices_n))
        if status == -1:
            continue
        check(status)
        devices = (c.c_void_p * devices_n.value)()
        check(api.clGetDeviceIDs(platform, 0xFFFFFFFF, devices_n.value, devices, None))
        for di, device in enumerate(devices):
            kind = c.c_ulonglong()
            memory = c.c_ulonglong()
            check(api.clGetDeviceInfo(device, 0x1000, c.sizeof(kind), c.byref(kind), None))
            check(api.clGetDeviceInfo(device, 0x101F, c.sizeof(memory), c.byref(memory), None))
            rows.append(
                dict(
                    platform_id=pi,
                    device_id=di,
                    platform_name=name,
                    platform_vendor=vendor,
                    device_name=string(api.clGetDeviceInfo, device, 0x102B),
                    device_vendor=string(api.clGetDeviceInfo, device, 0x102C),
                    device_type=int(kind.value),
                    global_memory_bytes=int(memory.value),
                )
            )
    return rows


@lru_cache(maxsize=1)
def nvidia_target():
    rows = opencl_inventory()
    candidates = [
        r for r in rows if "nvidia" in r["device_vendor"].lower() and r["device_type"] & 4
    ]
    if not candidates:
        raise RuntimeError("No NVIDIA OpenCL GPU found; refusing another device")
    return max(
        candidates, key=lambda r: (r["global_memory_bytes"], -r["platform_id"], -r["device_id"])
    )
