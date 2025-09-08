# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

**Testing:**
```bash
./dev/run_tests.sh
```
Runs unit tests for `image_stitcher.parameters_test` and `image_stitcher.stitcher_test`.

**Linting and Formatting:**
```bash
./dev/lint.sh          # Run ruff linter and format check
./dev/format.sh         # Format code with ruff
./dev/autofix_lint.sh   # Auto-fix linting issues
```

**Type Checking:**
```bash
./dev/type_check.sh     # Run mypy type checking on image_stitcher module
```

**Running the Application:**
```bash
./run_gui                                    # Launch GUI
python -m image_stitcher.stitcher_gui        # Launch GUI manually
python -m image_stitcher.stitcher_cli --help # CLI usage
```

## Environment Setup

This project uses conda for dependency management with the environment defined in `environment.yml`. Key dependencies include:
- Python 3.10
- Microscopy image processing: aicsimageio, tifffile, scikit-image
- Data handling: numpy, pandas, dask-image, ome-zarr
- GUI: napari, pyqt
- Analysis tools: networkx, matplotlib
- Validation: pydantic >= 2.10.5

**Important:** BaSiCPy must be installed via pip in the conda environment (`pip install basicpy`) due to jax dependency complexities.

GPU support requires CUDA setup with CuPy. See `image_stitcher/registration/README.md` for detailed GPU configuration.

## Architecture Overview

### Core Modules

**`image_stitcher/stitcher.py`** - Main stitching engine with progress callbacks and memory management for large image datasets.

**`image_stitcher/parameters.py`** - Pydantic-based configuration system with:
- `StitchingParameters`: Main configuration model with validation
- `AcquisitionMetadata`: Microscope acquisition metadata
- Enums: `OutputFormat` (ome_zarr, ome_tiff), `ScanPattern`, `ZLayerSelection`

**`image_stitcher/registration/`** - Tile registration system for coordinate correction:
- `tile_registration.py`: Main registration engine with neighborhood-aware batching
- `_translation_computation.py`: Cross-correlation translation computation  
- `_global_optimization.py`: Maximum spanning tree optimization
- `_constrained_refinement.py`: Position refinement algorithms
- `_stage_model.py`: Stage coordinate modeling
- GPU acceleration via `_tensor_backend.py` (CuPy-based)

**`image_stitcher/flatfield_correction.py`** - BaSiCPy-based illumination correction.

**`hcs_viewer/`** - High-content screening well plate viewer with grid visualization.

### Key Design Patterns

1. **Pydantic Configuration**: All parameters use Pydantic v2+ for validation and serialization
2. **Dask Integration**: Memory-efficient processing of large image datasets
3. **GPU Acceleration**: Optional CuPy backend for FFT operations in registration
4. **Progress Callbacks**: Standardized progress reporting through `ProgressCallbacks` dataclass
5. **Batch Processing**: Neighborhood-aware batching ensures complete tile relationship processing

### Registration Algorithm

The registration module implements a sophisticated tile alignment system:
1. **Tile Clustering**: Groups tiles into rows/columns based on stage coordinates
2. **Translation Computation**: Uses phase correlation for sub-pixel precision  
3. **Global Optimization**: Maximum spanning tree approach for consistent positioning
4. **Constraint Refinement**: Iterative refinement with overlap constraints

Critical implementation notes:
- Neighborhood-aware batching prevents cross-batch translation failures
- NaN handling for missing tile neighbors (fixed from previous garbage index bug)
- Memory cleanup between batches for large datasets
- GPU memory management with automatic fallback to CPU

## Development Notes

- All shell scripts in `dev/` should be run from repository root
- Code follows ruff formatting standards with mypy type checking
- Test files use unittest framework
- The codebase handles both TIFF stacks and individual tile images
- Z-layer selection supports middle slice or all layers processing