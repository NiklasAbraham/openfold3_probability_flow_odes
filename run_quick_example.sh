#!/bin/bash

# Quick OpenFold3 Example Script
# Uses the pre-existing ubiquitin example from the examples directory

set -e

echo "========================================="
echo "OpenFold3 Quick Example"
echo "========================================="

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
OUTPUT_DIR="${SCRIPT_DIR}/quick_example_output"

# Activate conda environment
echo "Activating conda environment..."
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" != "openfold3" ]; then
    eval "$(conda shell.bash hook)"
    conda activate openfold3 || {
        echo "Error: Could not activate openfold3 conda environment"
        exit 1
    }
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo ""
echo "Running prediction for Ubiquitin (PDB: 1UBQ)..."
echo "Output directory: $OUTPUT_DIR"
echo ""

# Run using the existing example
run_openfold predict \
    --query_json "${SCRIPT_DIR}/examples/example_inference_inputs/query_ubiquitin.json" \
    --output_dir "$OUTPUT_DIR" \
    --use_msa_server True \
    --num_diffusion_samples 5 \
    --num_model_seeds 1

# Check success and display results
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "Success! Generated structures:"
    echo "========================================="
    find "$OUTPUT_DIR" -name "*.cif" -o -name "*.pdb" | head -n 10
    echo ""
    echo "View with: pymol ${OUTPUT_DIR}/ubiquitin/seed_*/ubiquitin_seed_*_sample_1_model.cif"
    echo "========================================="
fi
