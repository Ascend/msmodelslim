# Quantization Data Type Ops Python API

## Function Description

`msmodelslim.core.dtype_ops` provides tensor-level quantization, dequantization, and parameter computation interfaces, covering INT8, INT4, FP8, MXFP8, and MXFP4. The public entry points are module-level functions; classes are not exported. For the naming and the calling steps, see the [Quantization Data Type Ops Usage Guide](../../knowledge_base/dtype_ops/usage_dtype_ops.md); for the concept entries, see [Quantization Data Types](../../knowledge_base/dtype_ops/README.md). Function names are `{type}_{operation}_{granularity}_{symmetry}`. The operations are `calc_qparam`, `quantize`, `dequantize`, and `quantize_dynamic`. MX does not take a granularity suffix and only accepts `_sym`. `per_channel` is used for both weights and activations: on the activation side it is conventionally called per-token, but `_per_channel_*` is still the function to call. Interfaces with similar input parameters and return values are documented on the same page; for the parameters and accepted values of each interface, see the documents below.

## Interface Documents

### INT8

- [int8_calc_qparam](dtype_ops/int8_calc_qparam.md)
- [int8_quantize](dtype_ops/int8_quantize.md)
- [int8_dequantize](dtype_ops/int8_dequantize.md)
- [int8_quantize_dynamic](dtype_ops/int8_quantize_dynamic.md)

### INT4

- [int4_calc_qparam](dtype_ops/int4_calc_qparam.md)
- [int4_quantize](dtype_ops/int4_quantize.md)
- [int4_dequantize](dtype_ops/int4_dequantize.md)
- [int4_quantize_dynamic](dtype_ops/int4_quantize_dynamic.md)

### FP8

- [fp8_calc_qparam](dtype_ops/fp8_calc_qparam.md)
- [fp8_quantize](dtype_ops/fp8_quantize.md)
- [fp8_dequantize](dtype_ops/fp8_dequantize.md)
- [fp8_quantize_dynamic](dtype_ops/fp8_quantize_dynamic.md)

### MXFP8

- [mxfp8](dtype_ops/mxfp8.md)

### MXFP4

- [mxfp4](dtype_ops/mxfp4.md)
