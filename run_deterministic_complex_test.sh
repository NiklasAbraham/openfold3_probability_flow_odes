#!/bin/bash

# Complex Protein Deterministic Test Script
# Tests deterministic mode with a complex multimer protein (7cnx)
# Demonstrates reproducibility by running twice and comparing outputs

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
QUERY_JSON="${SCRIPT_DIR}/examples/example_inference_inputs/query_multimer.json"
OUTPUT_DIR_RUN1="${SCRIPT_DIR}/deterministic_complex_run1"
OUTPUT_DIR_RUN2="${SCRIPT_DIR}/deterministic_complex_run2"
SEED=42
NUM_SAMPLES=3

echo "========================================="
echo "Complex Protein Deterministic Test"
echo "========================================="
echo ""
echo "Protein: 7cnx multimer"
echo "  - Chain 1 (A, C): ~200 residues"
echo "  - Chain 2 (B, D): ~40 residues"
echo "  - Total: 4 chains, ~480 residues"
echo ""
echo "Test configuration:"
echo "  - Deterministic mode: enabled"
echo "  - Seed: $SEED"
echo "  - Diffusion samples: $NUM_SAMPLES"
echo "  - Model seeds: 1"
echo ""
echo "This test will:"
echo "  1. Run deterministic inference (Run 1)"
echo "  2. Run deterministic inference again (Run 2)"
echo "  3. Verify outputs are identical"
echo ""

# Create output directories
mkdir -p "$OUTPUT_DIR_RUN1"
mkdir -p "$OUTPUT_DIR_RUN2"

# Run 1: Deterministic Mode
echo "========================================="
echo "Run 1: Deterministic Mode"
echo "========================================="
echo ""

run_openfold predict \
    --query_json "$QUERY_JSON" \
    --output_dir "$OUTPUT_DIR_RUN1" \
    --use_msa_server True \
    --num_diffusion_samples "$NUM_SAMPLES" \
    --num_model_seeds 1 \
    --deterministic True

if [ $? -ne 0 ]; then
    echo ""
    echo "========================================="
    echo "Run 1 failed!"
    echo "========================================="
    exit 1
fi

echo ""
echo "Run 1 completed successfully!"
echo ""

# Run 2: Deterministic Mode (should produce identical results)
echo "========================================="
echo "Run 2: Deterministic Mode (same seed)"
echo "========================================="
echo "Running again with the same seed to verify reproducibility..."
echo ""

run_openfold predict \
    --query_json "$QUERY_JSON" \
    --output_dir "$OUTPUT_DIR_RUN2" \
    --use_msa_server True \
    --num_diffusion_samples "$NUM_SAMPLES" \
    --num_model_seeds 1 \
    --deterministic True

if [ $? -ne 0 ]; then
    echo ""
    echo "========================================="
    echo "Run 2 failed!"
    echo "========================================="
    exit 1
fi

echo ""
echo "Run 2 completed successfully!"
echo ""

# Display output files
echo "========================================="
echo "Output Files - Run 1"
echo "========================================="
echo ""
if [ -d "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" ]; then
    echo "Structure files:"
    find "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" -name "*.cif" -type f | sort
    echo ""
    echo "Confidence files:"
    find "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" -name "*.json" -type f | sort
    echo ""
    echo "Timing file:"
    find "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" -name "timing.json" -type f
else
    echo "Warning: Output directory not found at expected location"
fi

echo ""
echo "========================================="
echo "Output Files - Run 2"
echo "========================================="
echo ""
if [ -d "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" ]; then
    echo "Structure files:"
    find "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" -name "*.cif" -type f | sort
    echo ""
    echo "Confidence files:"
    find "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" -name "*.json" -type f | sort
    echo ""
    echo "Timing file:"
    find "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" -name "timing.json" -type f
else
    echo "Warning: Output directory not found at expected location"
fi

# Compare file sizes and checksums
echo ""
echo "========================================="
echo "Reproducibility Check"
echo "========================================="
echo ""

if [ -d "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" ] && [ -d "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" ]; then
    echo "Comparing CIF files..."
    echo ""
    
    all_match=true
    for cif_file in "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED"/*.cif; do
        if [ -f "$cif_file" ]; then
            filename=$(basename "$cif_file")
            file1="$OUTPUT_DIR_RUN1/7cnx/seed_$SEED/$filename"
            file2="$OUTPUT_DIR_RUN2/7cnx/seed_$SEED/$filename"
            
            if [ -f "$file2" ]; then
                # Compare file sizes
                size1=$(stat -f%z "$file1" 2>/dev/null || stat -c%s "$file1" 2>/dev/null)
                size2=$(stat -f%z "$file2" 2>/dev/null || stat -c%s "$file2" 2>/dev/null)
                
                # Compare checksums
                checksum1=$(md5sum "$file1" 2>/dev/null | cut -d' ' -f1 || md5 -q "$file1" 2>/dev/null)
                checksum2=$(md5sum "$file2" 2>/dev/null | cut -d' ' -f1 || md5 -q "$file2" 2>/dev/null)
                
                if [ "$checksum1" = "$checksum2" ]; then
                    echo "  ✓ $filename: IDENTICAL (checksum: ${checksum1:0:8}...)"
                else
                    echo "  ✗ $filename: DIFFERENT"
                    echo "    Run 1 checksum: $checksum1"
                    echo "    Run 2 checksum: $checksum2"
                    all_match=false
                fi
            else
                echo "  ✗ $filename: Missing in Run 2"
                all_match=false
            fi
        fi
    done
    
    echo ""
    if [ "$all_match" = true ]; then
        echo "✓ All files are identical! Deterministic mode is working correctly."
    else
        echo "✗ Some files differ. This may indicate non-deterministic behavior."
    fi
else
    echo "Warning: Cannot compare files - output directories not found"
fi

# Display file statistics
echo ""
echo "========================================="
echo "File Statistics"
echo "========================================="
echo ""

if [ -d "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" ]; then
    num_cif=$(find "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" -name "*.cif" -type f | wc -l)
    num_json=$(find "$OUTPUT_DIR_RUN1/7cnx/seed_$SEED" -name "*.json" -type f | wc -l)
    total_size=$(du -sh "$OUTPUT_DIR_RUN1" 2>/dev/null | cut -f1)
    
    echo "Run 1:"
    echo "  - CIF files: $num_cif"
    echo "  - JSON files: $num_json"
    echo "  - Total size: $total_size"
fi

if [ -d "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" ]; then
    num_cif=$(find "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" -name "*.cif" -type f | wc -l)
    num_json=$(find "$OUTPUT_DIR_RUN2/7cnx/seed_$SEED" -name "*.json" -type f | wc -l)
    total_size=$(du -sh "$OUTPUT_DIR_RUN2" 2>/dev/null | cut -f1)
    
    echo ""
    echo "Run 2:"
    echo "  - CIF files: $num_cif"
    echo "  - JSON files: $num_json"
    echo "  - Total size: $total_size"
fi

echo ""
echo "========================================="
echo "Test Complete"
echo "========================================="
echo ""
echo "Output directories:"
echo "  - Run 1: $OUTPUT_DIR_RUN1"
echo "  - Run 2: $OUTPUT_DIR_RUN2"
echo ""
echo "View structures with:"
echo "  pymol $OUTPUT_DIR_RUN1/7cnx/seed_$SEED/7cnx_seed_${SEED}_sample_1_model.cif"
echo ""
echo "Note: In deterministic mode, Run 1 and Run 2 should produce"
echo "identical structures when using the same seed."
echo ""
