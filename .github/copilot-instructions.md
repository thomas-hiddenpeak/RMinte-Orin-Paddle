# PaddlePaddle Copilot Instructions

## Project Overview
PaddlePaddle is a deep learning framework with unified dynamic/static graph execution, supporting training and inference across multiple hardware backends (CPU, GPU, XPU, ROCm, etc.). The framework uses a layered architecture with PHI (Paddle HIgh reusability operator library) at its core.

## Architecture

### Core Components
- **[paddle/phi/](paddle/phi/)** - PHI operator library: device-agnostic kernel declarations, per-device implementations, and infermeta functions
- **[paddle/pir/](paddle/pir/)** - Paddle Intermediate Representation for graph optimization and compilation
- **[paddle/cinn/](paddle/cinn/)** - CINN neural network compiler for optimized kernel generation
- **[paddle/fluid/](paddle/fluid/)** - Legacy framework code, operators, and runtime
- **[python/paddle/](python/paddle/)** - Python API layer mirroring PyTorch/NumPy conventions

### PHI Kernel Organization ([paddle/phi/kernels/](paddle/phi/kernels/))
```
kernels/
├── *.h                    # Device-independent kernel declarations
├── cpu/                   # CPU-specific implementations
├── gpu/                   # CUDA implementations  
├── xpu/                   # Kunlun XPU implementations
├── onednn/                # Intel oneDNN optimized kernels
├── funcs/                 # Shared functors across devices
└── fusion/                # Fused operator kernels
```

### Operator Definition Flow
1. Define operator in YAML: [paddle/phi/ops/yaml/ops.yaml](paddle/phi/ops/yaml/ops.yaml) (forward) / [backward.yaml](paddle/phi/ops/yaml/backward.yaml)
2. Implement infermeta in [paddle/phi/infermeta/](paddle/phi/infermeta/)
3. Implement kernels using `PD_REGISTER_KERNEL` macro in [paddle/phi/kernels/](paddle/phi/kernels/)

## Build & Development

### Prerequisites
```bash
pip install pre-commit && pre-commit install
```

### Build Commands
```bash
mkdir build && cd build
# CPU only
cmake .. -DWITH_GPU=OFF -DWITH_TESTING=ON
# GPU with CINN compiler
cmake .. -DWITH_GPU=ON -DWITH_CINN=ON
make -j$(nproc)
```

### Running Tests
```bash
# C++ tests via ctest
cd build && ctest -R "test_name" --output-on-failure
# Python tests
python -m pytest test/legacy_test/test_xxx.py
# Op tests use OpTest base class from test/legacy_test/op_test.py
```

## Code Conventions

### C++ Style
- Follow [Google C++ Style Guide](http://google.github.io/styleguide/cppguide.html)
- Use `clang-format` (auto-run via pre-commit)
- Logging: `LOG(INFO)` for general info, `VLOG(level)` for debug (level 1-5)

### Python Style
- PEP8 enforced via `ruff` (configured in pre-commit)
- Minimum Python 3.9

### Kernel Registration Pattern
```cpp
// In paddle/phi/kernels/cpu/xxx_kernel.cc
PD_REGISTER_KERNEL(kernel_name, CPU, ALL_LAYOUT, phi::KernelFunc, float, double) {}
```

### Adding New Operators
1. Add YAML definition in [paddle/phi/ops/yaml/ops.yaml](paddle/phi/ops/yaml/ops.yaml)
2. Create infermeta function in [paddle/phi/infermeta/](paddle/phi/infermeta/)
3. Implement kernel in appropriate device directory under [paddle/phi/kernels/](paddle/phi/kernels/)
4. Add unit test in [test/](test/) using `OpTest` or `unittest.TestCase`

### DRR (Declarative Rewrite Rule) for Graph Optimization
Pattern-based graph transformations in [paddle/fluid/pir/drr/](paddle/fluid/pir/drr/) - inherit `DrrPatternBase`, define `SourcePattern`, optional `Constraints`, and `ResultPattern`.

## Key Configuration Files
- [CMakeLists.txt](CMakeLists.txt) - Build options (`WITH_GPU`, `WITH_CINN`, `WITH_TESTING`, etc.)
- [paddle/phi/ops/yaml/op_compat.yaml](paddle/phi/ops/yaml/op_compat.yaml) - Op compatibility mapping (requires approval to modify)
- [.pre-commit-config.yaml](.pre-commit-config.yaml) - Code style checks

## Testing Patterns
- Operator tests inherit from `OpTest` in [test/legacy_test/op_test.py](test/legacy_test/op_test.py)
- Use `check_grad()` for gradient verification
- Set `FLAGS_PIR_OPTEST=True` for PIR-based testing
