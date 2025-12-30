#!/bin/bash

# Example script demonstrating deterministic mode in OpenFold3
# This is similar to the Boltz deterministic command

# Set up paths
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
QUERY_JSON="${SCRIPT_DIR}/examples/example_inference_inputs/query_ubiquitin.json"
OUTPUT_DIR="${SCRIPT_DIR}/deterministic_example_output"

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "Running OpenFold3 in Deterministic Mode"
echo "========================================="
echo ""
echo "This will:"
echo "  - Use deterministic ODE-based sampling"
echo "  - Produce reproducible results with seed 42"
echo "  - Generate 5 diffusion samples"
echo "  - Disable stochastic noise injection"
echo ""

# Run OpenFold3 with deterministic mode
# Similar to: boltz predict --predict_mode deterministic --seed 42
run_openfold predict \
    --query_json "$QUERY_JSON" \
    --output_dir "$OUTPUT_DIR" \
    --use_msa_server True \
    --num_diffusion_samples 5 \
    --deterministic True

# Check if prediction completed successfully
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "Deterministic prediction completed!"
    echo "========================================="
    echo ""
    echo "Results saved to: $OUTPUT_DIR"
    echo ""
    echo "Note: Running this command again with the same seed"
    echo "will produce identical structures."
else
    echo ""
    echo "========================================="
    echo "Prediction failed!"
    echo "========================================="
    exit 1
fi
