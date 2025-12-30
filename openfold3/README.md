# OpenFold3 Codebase Documentation

## Overview

OpenFold3 is an implementation of AlphaFold3, a deep learning model for protein structure prediction. This codebase provides training, evaluation, and inference capabilities for predicting 3D structures of proteins, RNA, DNA, and ligands. The implementation is built on PyTorch and PyTorch Lightning, supporting distributed training with DeepSpeed integration.

## Project Structure

```
openfold3/
├── core/                  # Core model components and utilities
├── projects/              # Project-specific implementations
├── entry_points/          # Entry points for training and inference
├── scripts/               # Utility scripts
├── tests/                 # Test suite
├── run_openfold.py        # Main entry point
├── setup_openfold.py      # Setup script for model parameters
└── hacks.py              # Environment setup and compatibility fixes
```

## Core Components

### 1. Core Module (`core/`)

The core module contains all fundamental components for the OpenFold3 model:

#### Model Architecture (`core/model/`)

**Feature Embedders** (`feature_embedders/`)
- `input_embedders.py`: Embeddings for input sequences and MSA data
  - `InputEmbedderAllAtom`: Processes token-level and atom-level features
  - `MSAModuleEmbedder`: Embeds MSA (Multiple Sequence Alignment) data
- `template_embedders.py`: Embeddings for template structures

**Latent Modules** (`latent/`)
- `msa_module.py`: MSAModuleStack for processing MSA information
- `pairformer.py`: PairFormerStack for pair representation processing
- `template_module.py`: TemplateEmbedderAllAtom for template processing
- `evoformer.py`: Evoformer blocks for attention and mixing
- `base_blocks.py`, `base_stacks.py`: Fundamental building blocks

**Layers** (`layers/`)
- `attention_pair_bias.py`: Attention with pair bias
- `diffusion_transformer.py`: Transformer for diffusion module
- `diffusion_conditioning.py`: Conditioning layers for diffusion
- `triangular_attention.py`: Triangle attention mechanisms
- `triangular_multiplicative_update.py`: Triangle multiplicative updates
- `sequence_local_atom_attention.py`: Local attention over atoms
- `outer_product_mean.py`: Outer product mean computation
- `transition.py`: Transition layers
- `msa.py`: MSA-specific layers

**Primitives** (`primitives/`)
- `attention.py`: Basic attention mechanisms
- `linear.py`: Linear layers with custom initialization
- `normalization.py`: LayerNorm and other normalization layers
- `activations.py`: Activation functions (SwiGLU, etc.)
- `dropout.py`: Dropout variants
- `initialization.py`: Weight initialization strategies

**Structure Module** (`structure/`)
- `diffusion_module.py`: Core diffusion module for structure generation
  - `DiffusionModule`: Main diffusion model
  - `SampleDiffusion`: Sampling from diffusion model
  - `create_noise_schedule`: Noise scheduling for diffusion
  - `centre_random_augmentation`: Data augmentation

**Prediction Heads** (`heads/`)
- `prediction_heads.py`: Various prediction heads (pLDDT, PAE, PDE, etc.)
- `head_modules.py`: `AuxiliaryHeadsAllAtom` containing confidence and distogram heads

#### Data Pipeline (`core/data/`)

**Framework** (`framework/`)
- `data_module.py`: PyTorch Lightning DataModule
  - `DataModule`: Main data module for training/validation
  - `InferenceDataModule`: Specialized module for inference
- `single_datasets/`: Individual dataset implementations
  - `abstract_single.py`: Base SingleDataset class
  - `base_of3.py`: Base OpenFold3 dataset
  - `pdb.py`: PDB dataset loader
  - `protein_monomer.py`: Protein monomer dataset
  - `inference.py`: Inference dataset
  - `validation.py`: Validation dataset
- `stochastic_sampler_dataset.py`: Stochastic sampling from multiple datasets

**IO Operations** (`io/`)
- `sequence/`: Sequence file parsing (FASTA, MSA, templates)
- `structure/`: Structure file parsing (PDB, CIF, MOL formats)
  - `cif.py`: mmCIF file handling
  - `pdb.py`: PDB file handling
  - `mol.py`: Molecular structure handling
  - `atom_array.py`: Atom array representations
- `dataset_cache.py`: Dataset caching utilities
- `s3.py`: S3 storage integration

**Pipelines** (`pipelines/`)
- `preprocessing/`: Data preprocessing steps
  - `structure.py`: Structure preprocessing
  - `template.py`: Template preprocessing
  - `caches/`: Various caching mechanisms
- `featurization/`: Feature generation
  - `msa.py`: MSA featurization
  - `template.py`: Template featurization
  - `structure.py`: Structure featurization
  - `conformer.py`: Conformer generation
  - `loss_weights.py`: Loss weight computation
- `sample_processing/`: Sample-level processing

**Primitives** (`primitives/`)
- `featurization/`: Basic featurization primitives
- `sequence/`: Sequence-level operations
- `structure/`: Structure-level operations
- `permutation/`: Permutation handling
- `quality_control/`: Data quality checks
- `caches/`: Caching primitives

**Resources** (`resources/`)
- `residues.py`: Residue definitions and constants
- `token_atom_constants.py`: Token and atom type definitions
- `canonical_protein_data/`: Standard protein data
- `lists.py`, `patches.py`: Additional resources

**Tools** (`tools/`)
- `colabfold_msa_server.py`: ColabFold MSA server integration
- `hhblits.py`, `hhsearch.py`: HH-suite wrappers
- `hmmbuild.py`, `hmmsearch.py`: HMMER wrappers
- `jackhmmer.py`: Jackhmmer wrapper
- `kalign.py`: Kalign wrapper
- `parse_msa_files.py`: MSA file parsing utilities

#### Loss Functions (`core/loss/`)

- `loss_module.py`: Main loss module combining all losses
- `diffusion.py`: Diffusion loss
- `confidence.py`: Confidence-related losses (pLDDT, PAE, PDE)
- `distogram.py`: Distogram loss
- `loss_utils.py`: Utility functions for loss computation

#### Metrics (`core/metrics/`)

- `confidence.py`: Confidence metrics
- `validation_all_atom.py`: All-atom validation metrics
- `rasa.py`: RASA (Residue Average Surface Area) metrics
- `sample_ranking.py`: Ranking samples by quality
- `model_selection.py`: Model selection utilities
- `aggregate_confidence_ranking.py`: Aggregate confidence scores

#### Runners (`core/runners/`)

- `model_runner.py`: Main model runner for training/inference
- `writer.py`: Output writer for predictions (OF3OutputWriter)

#### Utilities (`core/utils/`)

- `geometry/`: Geometric operations
  - `rigid_matrix_vector.py`: Rigid transformations
  - `rotation_matrix.py`: Rotation matrices
  - `kabsch_alignment.py`: Kabsch alignment algorithm
  - `vector.py`: Vector operations
- `callbacks.py`: PyTorch Lightning callbacks
- `checkpoint_loading_utils.py`: Checkpoint loading utilities
- `checkpointing.py`: Activation checkpointing
- `lr_schedulers.py`: Learning rate schedulers
- `exponential_moving_average.py`: EMA for model weights
- `precision_utils.py`: Mixed precision utilities
- `chunk_utils.py`: Chunking for memory efficiency
- `tensor_utils.py`: Tensor manipulation utilities
- `permutation_alignment.py`: Permutation alignment for multi-chain proteins
- `superimposition.py`: Structure superimposition
- `atomize_utils.py`: Atom-level utilities
- `all_atom_multimer.py`: Multimer-specific utilities
- `timing.py`, `logging_utils.py`: Performance and logging utilities

#### Kernels (`core/kernels/`)

- `triton/`: Triton-optimized CUDA kernels
  - `fused_softmax.py`: Fused softmax operations
  - `swiglu.py`: SwiGLU activation
  - `triton_softmax.py`: Triton softmax implementation

#### Configuration (`core/config/`)

- `config_utils.py`: Configuration loading and management
- `default_linear_init_config.py`: Default initialization configs
- `msa_pipeline_configs.py`: MSA pipeline configurations

### 2. Projects Module (`projects/`)

#### OpenFold3 All-Atom Project (`projects/of3_all_atom/`)

- `model.py`: `OpenFold3` main model class
  - Implements AlphaFold3 Algorithm 1 main loop
  - `run_trunk()`: Processes input through model trunk
  - `_rollout()`: Diffusion rollout for structure generation
  - `_train_diffusion()`: Diffusion training step
  - `forward()`: Main forward pass

- `runner.py`: Project-specific model runner implementation

- `project_entry.py`: `OF3ProjectEntry` entry point

- `constants.py`: Project-specific constants

- `config/`: Configuration files
  - `model_config.py`: Model configuration
  - `dataset_config_components.py`: Dataset configuration components
  - `dataset_configs.py`: Dataset specifications
  - `features.py`: Feature definitions
  - `inference_query_format.py`: Inference query format (InferenceQuerySet)
  - `linear_init_config.py`: Linear layer initialization config
  - `model_setting_presets.yml`: Pre-defined model presets
  - `runner_file_checks.py`: Configuration validation

### 3. Entry Points (`entry_points/`)

- `experiment_runner.py`: Main experiment runners
  - `ExperimentRunner`: Abstract base class
  - `TrainingExperimentRunner`: Training workflow
  - `InferenceExperimentRunner`: Inference workflow
  - `WandbHandler`: Weights & Biases integration

- `validator.py`: Configuration validation
  - `ExperimentConfig`: Base experiment configuration
  - `TrainingExperimentConfig`: Training configuration
  - `InferenceExperimentConfig`: Inference configuration

- `import_utils.py`: Import utilities and GPU setup

### 4. Main Entry Points

#### `run_openfold.py`

Main command-line interface with three commands:

**1. Train Command**
```bash
python run_openfold.py train --runner_yaml config.yml [--seed SEED] [--data_seed SEED]
```
Trains an OpenFold3 model using a configuration file.

**2. Predict Command**
```bash
python run_openfold.py predict \
    --query_json queries.json \
    [--inference_ckpt_path checkpoint.pt] \
    [--num_diffusion_samples N] \
    [--num_model_seeds N] \
    [--runner_yaml config.yml] \
    [--use_msa_server] \
    [--use_templates] \
    [--output_dir output/]
```
Runs inference on protein structures.

**3. Align MSA Server Command**
```bash
python run_openfold.py align-msa-server \
    --query_json queries.json \
    --output_dir output/ \
    [--msa_computation_settings_yaml settings.yml]
```
Runs MSA alignment only using ColabFold MSA server.

#### `setup_openfold.py`

Interactive setup script for:
1. Setting up conda environment
2. Configuring OpenFold cache directory (OPENFOLD_CACHE)
3. Downloading model parameters
4. Running integration tests

### 5. Tests (`tests/`)

Comprehensive test suite covering:

- Model components: `test_of3_model.py`, `test_embedders.py`, `test_heads.py`
- Architecture blocks: `test_evoformer.py`, `test_pairformer.py`, `test_msa_module.py`
- Layers: `test_diffusion_transformer.py`, `test_triangular_attention.py`
- Losses: `test_diffusion_loss.py`, `test_confidence_loss.py`, `test_distogram_loss.py`
- Data pipeline: `test_msa.py`, `test_template.py`, `test_tokenizer.py`
- Utilities: `test_permutation_alignment.py`, `test_utils.py`
- Integration: `test_inference_full.py`
- Data: `test_data/` contains sample data for testing

### 6. Scripts (`scripts/`)

- `download_openfold3_params.sh`: Downloads pre-trained model parameters

### 7. Compatibility Layer (`hacks.py`)

Environment setup and compatibility fixes:
- `prep_deepspeed()`: DeepSpeed environment setup
- `prep_cutlass()`: CUTLASS library configuration

## Key Workflows

### Training Workflow

1. Load configuration from YAML file
2. `TrainingExperimentRunner` initializes:
   - Model from `OF3ProjectEntry`
   - DataModule with training/validation datasets
   - PyTorch Lightning Trainer with callbacks
3. Data flows through:
   - Dataset → Preprocessing → Featurization → Batching
4. Model processes batch:
   - Input embedding
   - Template processing
   - MSA module
   - Pairformer
   - Diffusion module
5. Losses computed and backpropagated
6. Checkpoints saved, metrics logged to WandB

### Inference Workflow

1. Load inference configuration and query JSON
2. `InferenceExperimentRunner` initializes:
   - Loads checkpoint weights
   - Creates InferenceDataModule
3. Optional: MSA computation via ColabFold server
4. Data flows through:
   - Query → Structure parsing → Featurization
5. Model forward pass:
   - Multiple seeds and diffusion samples
   - Structure prediction
   - Confidence scores (pLDDT, PAE, PDE)
6. Output writer saves:
   - Predicted structures (CIF/PDB format)
   - Confidence metrics (JSON)
   - Summary files

### MSA Alignment Workflow

1. Load query JSON with sequences
2. Connect to ColabFold MSA server
3. Compute MSA alignments
4. Optionally compute template alignments
5. Save processed MSA data

## Model Architecture Details

The OpenFold3 model (`OpenFold3` class) implements AlphaFold3:

1. **Input Embedder**: Converts raw features (sequence, atoms, bonds) to embeddings
2. **Template Embedder**: Processes template structures
3. **MSA Module**: Processes multiple sequence alignments
4. **Pairformer**: Processes single and pair representations
5. **Diffusion Module**: Generates 3D coordinates through diffusion process
6. **Auxiliary Heads**: Predicts confidence scores and distograms
   - pLDDT: per-residue confidence
   - PAE: Predicted Aligned Error
   - PDE: Predicted Distance Error
   - Distogram: Distance distribution

### Key Features

- **Recycling**: Multiple passes through trunk for refinement
- **Activation Checkpointing**: Memory-efficient training
- **Mixed Precision**: BF16/FP16 support
- **Distributed Training**: Multi-GPU with DeepSpeed/DDP
- **Memory Optimization**: Chunking, offloading, kernel fusion
- **Permutation Alignment**: Handles multi-chain symmetry

## Configuration System

Uses `ml_collections.ConfigDict` for model configuration:
- Hierarchical structure
- Runtime updates supported
- YAML serialization
- Type validation via Pydantic

## Data Format

### Input Features

Required features (see `OpenFold3.forward()` docstring):
- Token-level: residue_index, token_index, asym_id, entity_id, restype
- Atom-level: ref_pos, ref_mask, ref_element, ref_charge
- MSA: msa, has_deletion, deletion_value, profile
- Templates: template_restype, template_distogram, template_unit_vector
- Bonds: token_bonds

### Output Format

- Structures: mmCIF or PDB format
- Confidence: JSON files with pLDDT, PAE, PDE scores
- Metadata: Query information, timing, model configuration

## Environment Variables

- `OPENFOLD_CACHE`: Cache directory for model parameters (default: `~/.openfold3/`)
- `CUTLASS_PATH`: Path to CUTLASS library (for DeepSpeed)
- `CONDA_PREFIX`: Conda environment prefix

## Dependencies

Key dependencies:
- PyTorch (with CUDA support)
- PyTorch Lightning
- DeepSpeed (optional, for distributed training)
- Triton (for optimized kernels)
- gemmi (for structure file parsing)
- Pydantic (for configuration validation)
- WandB (for experiment tracking)
- NumPy, SciPy (for numerical operations)

## Design Patterns

1. **Registry Pattern**: Datasets registered in `DATASET_REGISTRY`
2. **Factory Pattern**: Project entry creates model/runner instances
3. **Pipeline Pattern**: Data flows through preprocessing → featurization → model
4. **Strategy Pattern**: Different memory/precision strategies for training/inference
5. **Builder Pattern**: ExperimentRunner constructs complex experiment setup

## Performance Optimizations

1. **Triton Kernels**: Fused operations (softmax, SwiGLU)
2. **Chunking**: Process large structures in chunks
3. **Activation Checkpointing**: Trade compute for memory
4. **Mixed Precision**: BF16/FP16 for faster training
5. **Offloading**: Move modules to CPU during inference for large structures
6. **Gradient Accumulation**: Train with larger effective batch sizes
7. **DeepSpeed ZeRO**: Distributed optimizer state

## Extension Points

To extend the codebase:

1. **New Dataset**: Subclass `SingleDataset`, register in `DATASET_REGISTRY`
2. **New Loss**: Add to `core/loss/` and integrate in `loss_module.py`
3. **New Metric**: Add to `core/metrics/`
4. **New Layer**: Add to `core/model/layers/`
5. **New Project**: Create new directory under `projects/`
6. **New Feature**: Add to featurization pipelines in `core/data/pipelines/`

## License

Copyright 2025 AlQuraishi Laboratory
Licensed under Apache License 2.0

