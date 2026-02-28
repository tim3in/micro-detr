# TFLite Micro deployment (MicroDET)

This folder contains a minimal C++ example for MCU-like inference benchmarking.

## Files
- `src/main.cpp`: loads TFLite Micro model and runs timing loop
- `src/model_data.cc/.h`: placeholder model array to replace with exported INT8 model
- `platformio.ini`: native + optional embedded targets

## Generate model_data from INT8 `.tflite`
```bash
xxd -i outputs/microdet_int8.tflite > deployment/tflite_micro/src/model_data.cc
```
Then adapt symbol names in `model_data.h` / `main.cpp`.

## Desktop benchmark (simulated MCU flow)
```bash
cd deployment/tflite_micro
pio run -e native
```

## MCU notes
- For STM32/Arduino boards, use PlatformIO env with board-specific settings.
- Allocate arena experimentally (`kTensorArenaSize`), target <=256KB activation + runtime workspace.
