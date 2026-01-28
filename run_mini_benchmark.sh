#!/bin/bash
# Mini-Benchmark Script for OpenFold3
# Runs experiments with different step counts, modes, and temperature settings
# Total: 2 modes (Diffusion/Flow) × 4 step counts × 2 temperatures = 16 experiments

set -e

# Activate conda environment
source ~/miniforge3/etc/profile.d/conda.sh
conda activate openfold3

# Change to OpenFold3 directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Configuration
QUERY_JSON="${1:-./deterministic_complex_run1/inference_query_set.json}"
BASE_OUTPUT_DIR="${2:-./mini_benchmark_output}"
SEED=42
NUM_DIFFUSION_SAMPLES=25
NUM_RECYCLES=1
NUM_DEVICES=3

# Experiment parameters
STEPS=(10 50 100 200)
# OpenFold3 native: normal=1.003 (default), high=1.5 or 2.0
# Boltz-comparable: normal=1.63, high=1.0
TEMPERATURES=("1.003" "1.8")  # OpenFold3: normal (default), high
TEMPERATURE_NAMES=("normal" "high")
MODES=("stochastic" "deterministic")  # Stochastic (SDE) and deterministic (ODE) modes
MODE_DETERMINISTIC=("False" "True")  # Corresponding deterministic flags (capitalized for CLI)
MODE_DETERMINISTIC_YAML=("false" "true")  # Lowercase for YAML boolean values

echo "========================================="
echo "OpenFold3 Mini-Benchmark"
echo "========================================="
echo "Query JSON: $QUERY_JSON"
echo "Base output directory: $BASE_OUTPUT_DIR"
echo "Seed: $SEED"
echo "Diffusion samples: $NUM_DIFFUSION_SAMPLES"
echo "Recycling steps: $NUM_RECYCLES"
echo "Devices: $NUM_DEVICES"
echo ""
echo "Experiment configuration:"
echo "  - Modes: ${MODES[@]}"
echo "  - Steps: ${STEPS[@]}"
echo "  - Temperatures: ${TEMPERATURES[@]} (${TEMPERATURE_NAMES[@]})"
echo "  - Total experiments: $((${#MODES[@]} * ${#STEPS[@]} * ${#TEMPERATURES[@]}))"
echo "========================================="
echo ""

# Create base output directory
mkdir -p "$BASE_OUTPUT_DIR"

# Track experiment number
EXP_COUNT=0
TOTAL_EXPS=$((${#MODES[@]} * ${#STEPS[@]} * ${#TEMPERATURES[@]}))

# Run experiments
for mode_idx in "${!MODES[@]}"; do
    MODE="${MODES[$mode_idx]}"
    DETERMINISTIC_CLI="${MODE_DETERMINISTIC[$mode_idx]}"  # For CLI: True/False
    DETERMINISTIC_YAML="${MODE_DETERMINISTIC_YAML[$mode_idx]}"  # For YAML: true/false
    
    for steps in "${STEPS[@]}"; do
        for temp_idx in "${!TEMPERATURES[@]}"; do
            TEMP="${TEMPERATURES[$temp_idx]}"
            TEMP_NAME="${TEMPERATURE_NAMES[$temp_idx]}"
            
            EXP_COUNT=$((EXP_COUNT + 1))
            
            # Create output directory name
            OUTPUT_DIR="${BASE_OUTPUT_DIR}/${MODE}_steps_${steps}_temp_${TEMP_NAME}_noise_${TEMP}"
            
            echo ""
            echo "========================================="
            echo "Experiment $EXP_COUNT/$TOTAL_EXPS"
            echo "========================================="
            echo "Mode: $MODE (deterministic=$DETERMINISTIC_CLI)"
            echo "Steps: $steps"
            echo "Temperature: $TEMP_NAME (noise_scale=$TEMP)"
            echo "Output directory: $OUTPUT_DIR"
            echo "========================================="
            
            # Create output directory
            mkdir -p "$OUTPUT_DIR"
            
            # Create runner YAML with specific settings
            RUNNER_YAML="${OUTPUT_DIR}/runner_config.yml"
            cat > "$RUNNER_YAML" << EOF
# OpenFold3 mini-benchmark configuration
# Mode: $MODE
# Steps: $steps
# Temperature: $TEMP_NAME (noise_scale=$TEMP, comparable to Boltz)

experiment_settings:
  seeds: [${SEED}]
  output_dir: ${OUTPUT_DIR}
  use_msa_server: true
  use_templates: true

pl_trainer_args:
  devices: ${NUM_DEVICES}
  num_nodes: 1

model_update:
  presets:
    - predict
    - pae_enabled
  custom:
    architecture:
      shared:
        num_recycles: ${NUM_RECYCLES}
        diffusion:
          no_full_rollout_steps: ${steps}
      sample_diffusion:
        deterministic: ${DETERMINISTIC_YAML}
        noise_scale: ${TEMP}
EOF
            
            echo "Configuration saved to: $RUNNER_YAML"
            echo ""
            echo "Running experiment..."
            
            # Run OpenFold3
            run_openfold predict \
                --query_json "$QUERY_JSON" \
                --output_dir "$OUTPUT_DIR" \
                --runner_yaml "$RUNNER_YAML" \
                --use_msa_server True \
                --use_templates True \
                --num_diffusion_samples ${NUM_DIFFUSION_SAMPLES} \
                --deterministic ${DETERMINISTIC_CLI}
            
            if [ $? -eq 0 ]; then
                echo ""
                echo "✓ Experiment $EXP_COUNT/$TOTAL_EXPS completed successfully!"
                echo "  Output: $OUTPUT_DIR"
            else
                echo ""
                echo "✗ Experiment $EXP_COUNT/$TOTAL_EXPS failed!"
                echo "  Check logs in: $OUTPUT_DIR"
                exit 1
            fi
            
            echo ""
        done
    done
done

echo ""
echo "========================================="
echo "All Experiments Complete!"
echo "========================================="
echo "Total experiments: $TOTAL_EXPS"
echo "Base output directory: $BASE_OUTPUT_DIR"
echo ""
echo "Experiment summary:"
for mode_idx in "${!MODES[@]}"; do
    MODE="${MODES[$mode_idx]}"
    echo "  $MODE mode:"
    for steps in "${STEPS[@]}"; do
        for temp_idx in "${!TEMPERATURES[@]}"; do
            TEMP_NAME="${TEMPERATURE_NAMES[$temp_idx]}"
            TEMP="${TEMPERATURES[$temp_idx]}"
            OUTPUT_DIR="${BASE_OUTPUT_DIR}/${MODE}_steps_${steps}_temp_${TEMP_NAME}_noise_${TEMP}"
            if [ -d "$OUTPUT_DIR" ]; then
                echo "    - steps=$steps, temp=$TEMP_NAME: $OUTPUT_DIR"
            fi
        done
    done
done
echo ""
