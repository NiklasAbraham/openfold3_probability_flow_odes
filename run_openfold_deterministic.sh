#!/bin/bash
# OpenFold3 Deterministic Inference Script
# Equivalent to Boltz's deterministic mode
# Usage: ./run_openfold_deterministic.sh

# Activate conda environment
source ~/miniforge3/etc/profile.d/conda.sh
conda activate openfold3

# Change to OpenFold3 directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check CUDA is working
nvidia-smi

# Configuration parameters (matching Boltz script settings)
QUERY_JSON="${1:-../../Data/fold_bench_inputs/openfold3_json/query.json}"  # First arg or default
MSA_DIR="${2:-/scratch/s5h/npqst.s5h/OpenFlow/msa/}"  # Second arg or default
OUTPUT_DIR="${3:-./openfold3_deterministic_output/sample_steps_100_seed_42/}"  # Third arg or default
SEED=42
NUM_DIFFUSION_SAMPLES=25
NUM_RECYCLES=1
NUM_ROLLOUT_STEPS=100
NUM_DEVICES=2

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Create a temporary runner YAML with the specific settings
RUNNER_YAML="${OUTPUT_DIR}/runner_config.yml"
cat > "$RUNNER_YAML" << EOF
# OpenFold3 deterministic inference configuration
# Generated for deterministic mode with custom settings
# Equivalent to Boltz: --predict_mode deterministic --seed 42 --sampling_steps 100 --recycling_steps 1 --diffusion_samples 25

experiment_settings:
  seeds: [${SEED}]
  output_dir: ${OUTPUT_DIR}
  use_msa_server: true
  use_templates: false

pl_trainer_args:
  devices: ${NUM_DEVICES}
  num_nodes: 1

model_update:
  custom:
    architecture:
      shared:
        num_recycles: ${NUM_RECYCLES}
        diffusion:
          no_full_rollout_steps: ${NUM_ROLLOUT_STEPS}
      sample_diffusion:
        deterministic: true
EOF

echo "========================================="
echo "OpenFold3 Deterministic Inference"
echo "========================================="
echo "Query JSON: $QUERY_JSON"
echo "Output directory: $OUTPUT_DIR"
echo "MSA directory: $MSA_DIR"
echo "Seed: $SEED"
echo "Diffusion samples: $NUM_DIFFUSION_SAMPLES"
echo "Rollout steps: $NUM_ROLLOUT_STEPS"
echo "Recycling steps: $NUM_RECYCLES"
echo "Devices: $NUM_DEVICES"
echo "Deterministic mode: True"
echo "========================================="
echo ""

# Run OpenFold3 with deterministic mode
# Equivalent to: boltz predict --predict_mode deterministic --seed 42 --sampling_steps 100 --recycling_steps 1 --diffusion_samples 25 --devices 2
run_openfold predict \
    --query_json "$QUERY_JSON" \
    --output_dir "$OUTPUT_DIR" \
    --runner_yaml "$RUNNER_YAML" \
    --use_msa_server True \
    --num_diffusion_samples ${NUM_DIFFUSION_SAMPLES} \
    --deterministic True

# Check if prediction completed successfully
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "OpenFold3 deterministic inference completed successfully!"
    echo "========================================="
    echo "Output directory: $OUTPUT_DIR"
    echo "Configuration saved to: $RUNNER_YAML"
    echo ""
    echo "Note: Running this command again with the same seed"
    echo "will produce identical structures (deterministic mode)."
else
    echo ""
    echo "========================================="
    echo "Inference failed!"
    echo "========================================="
    exit 1
fi
