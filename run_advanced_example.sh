#!/bin/bash

# Advanced OpenFold3 Example Script
# Demonstrates advanced features and custom configurations

set -e

echo "========================================="
echo "OpenFold3 Advanced Example"
echo "========================================="

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
OUTPUT_DIR="${SCRIPT_DIR}/advanced_output"

# Activate conda environment
echo "Activating conda environment..."
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" != "openfold3" ]; then
    eval "$(conda shell.bash hook)"
    conda activate openfold3 || {
        echo "Error: Could not activate openfold3 conda environment"
        exit 1
    }
fi

# Create advanced query with protein complex
ADVANCED_QUERY="${SCRIPT_DIR}/advanced_query.json"
echo "Creating advanced query JSON..."
cat > "$ADVANCED_QUERY" << 'EOF'
{
    "queries": {
        "example_homodimer": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": ["A", "B"],
                    "sequence": "MKQHKAMIVALIVICITAVVAALVTRKDLCEVHIRTGQTEVAVF"
                }
            ]
        },
        "example_monomer": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": ["A"],
                    "sequence": "GSSGSSGMKETAAAKFERQHMDSPDLGTDDDDKAMADIQKKIMQKQQAKKKKKK"
                }
            ]
        }
    }
}
EOF

# Create advanced runner configuration
ADVANCED_RUNNER="${SCRIPT_DIR}/advanced_runner.yml"
echo "Creating advanced runner configuration..."
cat > "$ADVANCED_RUNNER" << 'EOF'
# Advanced OpenFold3 Configuration
# Demonstrates multiple features and custom settings

# Output settings
output_writer_settings:
  structure_format: pdb
  write_full_complex: true

# Model configuration
model_update:
  presets:
    - predict      # Required for inference
    - pae_enabled  # Enable PAE metrics

# Experiment settings with multiple seeds
experiment_settings:
  seeds:
    - 42
    - 123

# PyTorch Lightning trainer settings
pl_trainer_args:
  devices: 1
  num_nodes: 1
  precision: "32"

# MSA computation settings
msa_computation_settings:
  msa_output_directory: "advanced_output/msas"
  cleanup_msa_dir: false  # Keep MSAs for reuse
  save_mappings: true
  msa_file_format: "npz"
EOF

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo ""
echo "========================================="
echo "Configuration Summary"
echo "========================================="
echo "Queries: 2 (homodimer and monomer)"
echo "Seeds: 2 (42, 123)"
echo "Diffusion samples: 3 per seed"
echo "Total structures: 2 queries × 2 seeds × 3 samples = 12 structures"
echo "Output format: PDB"
echo "MSAs: Saved to advanced_output/msas/"
echo ""
echo "Starting prediction..."
echo "========================================="
echo ""

# Run advanced prediction
run_openfold predict \
    --query_json "$ADVANCED_QUERY" \
    --output_dir "$OUTPUT_DIR" \
    --runner_yaml "$ADVANCED_RUNNER" \
    --use_msa_server True \
    --num_diffusion_samples 3

# Display results
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "Prediction Complete!"
    echo "========================================="
    echo ""
    
    # Count and list structures
    NUM_STRUCTURES=$(find "$OUTPUT_DIR" -name "*.pdb" | wc -l)
    echo "Generated $NUM_STRUCTURES PDB structures"
    echo ""
    
    echo "Structure files:"
    find "$OUTPUT_DIR" -name "*.pdb" -type f | sort | while read pdb; do
        echo "  - $pdb"
    done
    
    echo ""
    echo "Saved MSA files:"
    if [ -d "$OUTPUT_DIR/msas" ]; then
        find "$OUTPUT_DIR/msas" -name "*.npz" | head -n 5 | while read msa; do
            echo "  - $msa"
        done
    fi
    
    echo ""
    echo "Confidence metrics summary:"
    find "$OUTPUT_DIR" -name "*confidences_aggregated.json" -type f | sort | while read conf; do
        query=$(basename $(dirname $(dirname "$conf")))
        seed=$(basename $(dirname "$conf"))
        sample=$(basename "$conf" | grep -o "sample_[0-9]*")
        
        if command -v jq &> /dev/null; then
            avg_plddt=$(jq -r '.avg_plddt // "N/A"' "$conf")
            ptm=$(jq -r '.ptm // "N/A"' "$conf")
            echo "  $query/$seed/$sample: avg_pLDDT=$avg_plddt, pTM=$ptm"
        else
            echo "  $conf"
        fi
    done
    
    echo ""
    echo "========================================="
    echo "Tips:"
    echo "========================================="
    echo "1. Visualize all samples for a query:"
    echo "   pymol ${OUTPUT_DIR}/example_homodimer/seed_42/*_model.pdb"
    echo ""
    echo "2. Compare different seeds:"
    echo "   pymol ${OUTPUT_DIR}/example_monomer/seed_*/*_sample_1_model.pdb"
    echo ""
    echo "3. Reuse MSAs for faster predictions:"
    echo "   The MSAs are saved in ${OUTPUT_DIR}/msas/"
    echo "   You can reference these in future predictions"
    echo ""
    echo "4. View detailed confidence scores:"
    echo "   cat ${OUTPUT_DIR}/*/seed_*/*_confidences.json | jq ."
    echo "========================================="
else
    echo ""
    echo "========================================="
    echo "Error: Prediction failed!"
    echo "========================================="
    exit 1
fi
