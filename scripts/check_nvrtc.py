"""Compile the four gravity specializations offline, without CuPy or a CUDA driver.

Run from a checkout with NumPy and nvidia-cuda-nvrtc-cu12==12.9.86 installed:
    python -m scripts.check_nvrtc
"""

import ctypes as ct
from importlib.metadata import distribution
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

from celestial_waltz import fields


def load_nvrtc():
    """Load the compiler and its matching builtins from the same CUDA 12 wheel."""
    wheel = distribution("nvidia-cuda-nvrtc-cu12")
    root = wheel.locate_file("nvidia/cuda_nvrtc")
    if sys.platform == "win32":
        library = root / "bin" / "nvrtc64_120_0.dll"
        builtins = "nvrtc-builtins64_*.dll"
    else:
        library = root / "lib" / "libnvrtc.so.12"
        builtins = "libnvrtc-builtins.so.*"
    print(f"NVRTC {wheel.version} from {library}")
    # NVRTC looks up its helper library by name only when compilation starts.
    # Preload it from the wheel so that no global library path is required.
    helper, = library.parent.glob(builtins)
    lib = ct.CDLL(str(library))
    lib.builtins = ct.CDLL(str(helper))
    lib.nvrtcGetErrorString.restype = ct.c_char_p
    lib.nvrtcGetErrorString.argtypes = [ct.c_int]
    prog, strings = ct.c_void_p, ct.POINTER(ct.c_char_p)
    lib.nvrtcCreateProgram.argtypes = [ct.POINTER(prog), ct.c_char_p, ct.c_char_p, ct.c_int,
                                      strings, strings]
    lib.nvrtcCompileProgram.argtypes = [prog, ct.c_int, strings]
    lib.nvrtcDestroyProgram.argtypes = [ct.POINTER(prog)]
    for fn in (lib.nvrtcGetProgramLogSize, lib.nvrtcGetPTXSize):
        fn.argtypes = [prog, ct.POINTER(ct.c_size_t)]
    for fn in (lib.nvrtcGetProgramLog, lib.nvrtcGetPTX):
        fn.argtypes = [prog, ct.POINTER(ct.c_char)]
    return lib


def compile_ptx(lib, source):
    """Target the published laptop's compute capability using virtual ISA only."""
    def check(status):
        if status:
            raise RuntimeError(lib.nvrtcGetErrorString(status).decode())

    program = ct.c_void_p()
    check(lib.nvrtcCreateProgram(ct.byref(program), source.encode(), b"gravity.cu", 0, None, None))
    try:
        options = (ct.c_char_p * 2)(b"--std=c++17", b"--gpu-architecture=compute_120")
        status = lib.nvrtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        check(lib.nvrtcGetProgramLogSize(program, ct.byref(size)))
        log = ct.create_string_buffer(size.value)
        check(lib.nvrtcGetProgramLog(program, log))
        if log.value:
            print(log.value.decode(errors="replace"), file=sys.stderr)
        check(status)
        check(lib.nvrtcGetPTXSize(program, ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        check(lib.nvrtcGetPTX(program, ptx))
        return ptx.value
    finally:
        check(lib.nvrtcDestroyProgram(ct.byref(program)))


def main():
    lib = load_nvrtc()
    # Capture the runtime's exact generated source before CuPy would compile it.
    # Bypass the lru_cache so this probe cannot populate it with mock objects.
    capture = SimpleNamespace(RawKernel=lambda source, name: (source, name))
    compiled = {}
    for mode in ("float32", "kahan", "mixed", "float64"):
        with patch.dict(sys.modules, cupy=capture):
            source, entry = fields._kernel.__wrapped__(mode)
        print(f"Compiling {mode}", flush=True)
        ptx = compile_ptx(lib, source)
        if entry != "gravity" or not re.search(rb"\.entry\s+gravity\s*\(", ptx):
            raise RuntimeError(f"{mode} is missing the gravity entry point")
        if ptx in compiled:
            raise RuntimeError(f"{mode} and {compiled[ptx]} emitted identical PTX")
        compiled[ptx] = mode
        print(f"{mode} produced {len(ptx):,} PTX bytes")


if __name__ == "__main__":
    main()
