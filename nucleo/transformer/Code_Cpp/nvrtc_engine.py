# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
nvrtc_engine.py
===============================================================================
Motor de compilación Just-In-Time (JIT) vía NVRTC para kernels CUDA nativos.
Diseñado para Windows sin requerir toolchain MSVC instalado en el PATH.
Carga nvcuda.dll y nvrtc64_*.dll embebido en el entorno de PyTorch.
===============================================================================
"""

from __future__ import annotations
import ctypes
from pathlib import Path
from typing import Optional, Dict, Tuple
import torch

_CUDA_DRIVER = None
_NVRTC_LIB = None
_KERNEL_CACHE: Dict[str, Tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
_MODULE_CACHE: Dict[int, ctypes.c_void_p] = {}


def _candidatos_nvrtc(torch_lib):
    """Rutas de NVRTC segun plataforma (la lista de Windows no cambia)."""
    import sys as _sys
    if _sys.platform == "win32":
        return [
            torch_lib / "nvrtc64_130_0.dll",
            torch_lib / "nvrtc64_120_0.dll",
            torch_lib / "nvrtc64_112_0.dll",
            "nvrtc64_130_0.dll",
            "nvrtc64_120_0.dll",
            "nvrtc.dll",
        ]
    import glob as _glob
    sp = Path(torch.__file__).parent.parent
    pip_libs = sorted(_glob.glob(str(sp / "nvidia" / "*" / "lib" / "libnvrtc.so*")))
    pip_libs = [p for p in pip_libs if "builtins" not in p and ".alt." not in p]
    return pip_libs + ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]


def _cargar_driver_cuda():
    import sys as _sys
    return ctypes.CDLL("nvcuda.dll" if _sys.platform == "win32" else "libcuda.so.1")


def _init_cuda_driver():
    global _CUDA_DRIVER, _NVRTC_LIB
    if _CUDA_DRIVER is not None:
        return _CUDA_DRIVER, _NVRTC_LIB

    if not torch.cuda.is_available():
        return None, None

    try:
        torch.cuda.init()
        _ = torch.zeros(1, device="cuda")

        _CUDA_DRIVER = _cargar_driver_cuda()
        torch_lib = Path(torch.__file__).parent / "lib"
        nvrtc_dll = None
        for candidate in _candidatos_nvrtc(torch_lib):
            try:
                nvrtc_dll = ctypes.CDLL(str(candidate))
                break
            except Exception:
                continue

        if nvrtc_dll is None:
            return None, None

        _NVRTC_LIB = nvrtc_dll
        return _CUDA_DRIVER, _NVRTC_LIB
    except Exception as e:
        print(f"[NVRTC Engine] Error inicializando driver CUDA / NVRTC: {e}")
        return None, None


def _cargar_modulo(cuda_source: str, program_name: str):
    """Compila la fuente a PTX y carga el modulo UNA vez por fuente (el driver hace ptxas de TODAS las funciones del PTX al cargarlo:
    antes se compilaba y cargaba el fichero entero por cada nombre de kernel, y un .cuh con decenas de instanciaciones tardaba N veces mas)."""
    driver, nvrtc = _init_cuda_driver()
    clave = hash(cuda_source)
    if clave in _MODULE_CACHE:
        return _MODULE_CACHE[clave]
    major, minor = torch.cuda.get_device_capability()
    arch_flag = f"--gpu-architecture=compute_{major}{minor}".encode()
    prog = ctypes.c_void_p()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), cuda_source.encode("utf-8"), program_name.encode("utf-8"), 0, None, None) != 0:
        return None
    opts = [b"--use_fast_math", arch_flag]
    opts_arr = (ctypes.c_char_p * len(opts))(*opts)
    if nvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr) != 0:
        log_size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
        log = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        print(f"[NVRTC Engine] Error de compilación:\n{log.value.decode('utf-8', errors='ignore')}")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return None
    ptx_size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
    ptx = ctypes.create_string_buffer(ptx_size.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    module = ctypes.c_void_p()
    cu_res = driver.cuModuleLoadData(ctypes.byref(module), ptx)
    if cu_res != 0:
        print(f"[NVRTC Engine] cuModuleLoadData falló con código {cu_res}")
        return None
    _MODULE_CACHE[clave] = module
    return module


def compile_cuda_kernel(cuda_source: str, kernel_name: str, program_name: str = "xeiron_kernel.cu"):
    """
    Compila código fuente CUDA a PTX y carga el módulo en el contexto actual de CUDA (una vez por fuente).
    Retorna la función invocable (c_void_p) o None si falla.
    """
    driver, nvrtc = _init_cuda_driver()
    if driver is None or nvrtc is None:
        return None

    cache_key = f"{kernel_name}_{hash(cuda_source)}"
    if cache_key in _KERNEL_CACHE:
        return _KERNEL_CACHE[cache_key][0]

    try:
        module = _cargar_modulo(cuda_source, program_name)
        if module is None:
            return None
        kernel_func = ctypes.c_void_p()
        cu_res = driver.cuModuleGetFunction(ctypes.byref(kernel_func), module, kernel_name.encode("utf-8"))
        if cu_res != 0:
            print(f"[NVRTC Engine] cuModuleGetFunction falló con código {cu_res}")
            return None
        _KERNEL_CACHE[cache_key] = (kernel_func, module)
        return kernel_func

    except Exception as e:
        print(f"[NVRTC Engine] Excepción compilando kernel {kernel_name}: {e}")
        return None


def get_kernel_attributes(kernel_func) -> Dict[str, int]:
    """
    Obtiene los atributos de recursos asignados al kernel compilado (registros, SMEM, etc.)
    mediante cuFuncGetAttribute.
    """
    driver, _ = _init_cuda_driver()
    if driver is None or kernel_func is None:
        return {}

    # CUfunction_attribute constants
    # CU_FUNC_ATTRIBUTE_NUM_REGS = 4
    # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
    # CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
    # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
    # CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 5
    attrs = {
        "num_regs": 4,
        "shared_size_bytes": 1,
        "const_size_bytes": 2,
        "local_size_bytes": 3,
        "max_threads_per_block": 5,
    }
    res = {}
    val = ctypes.c_int()
    for name, code in attrs.items():
        if driver.cuFuncGetAttribute(ctypes.byref(val), code, kernel_func) == 0:
            res[name] = val.value
    return res



def launch_kernel(kernel_func, grid: Tuple[int, int, int], block: Tuple[int, int, int],
                  args_pointers: list, smem_bytes: int = 0, stream=None):
    """
    Lanza el kernel CUDA en el stream especificado (o el stream actual de PyTorch).
    Compatible 100% con captura de CUDA Graph (no hace sincronizaciones en host).
    """
    driver, _ = _init_cuda_driver()
    if driver is None or kernel_func is None:
        raise RuntimeError("NVRTC/CUDA Driver no disponible.")

    if stream is None:
        stream = torch.cuda.current_stream()
    cuda_stream_ptr = ctypes.c_void_p(stream.cuda_stream)

    args_array = (ctypes.c_void_p * len(args_pointers))(*args_pointers)

    cu_res = driver.cuLaunchKernel(
        kernel_func,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        smem_bytes,
        cuda_stream_ptr,
        args_array,
        None
    )
    if cu_res != 0:
        raise RuntimeError(f"cuLaunchKernel falló con código {cu_res}")
