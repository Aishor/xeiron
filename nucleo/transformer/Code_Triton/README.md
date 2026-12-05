# Code_Triton

Kernels Triton de decodificación.

- `dequantizer.py`: capas cuantizadas (`LinearCliffordPolar`) y carga del modelo.
- `gemm_xeiron.py`: GEMM int8 en tensor cores.
- `EMA.py`: utilidades de estadística usadas por el decodificador.
