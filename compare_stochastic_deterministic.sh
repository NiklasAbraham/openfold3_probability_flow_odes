#!/bin/bash

# Script to compare stochastic vs deterministic modes
# Runs each mode 5 times and calculates average distance between them

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
QUERY_JSON="${SCRIPT_DIR}/examples/example_inference_inputs/query_ubiquitin.json"
BASE_OUTPUT_DIR="${SCRIPT_DIR}/mode_comparison_output"

# Configuration
NUM_RUNS=5
SEED=42
NUM_SAMPLES=1  # Number of diffusion samples per run

# Create output directories
STOCHASTIC_DIR="${BASE_OUTPUT_DIR}/stochastic"
DETERMINISTIC_DIR="${BASE_OUTPUT_DIR}/deterministic"
RESULTS_DIR="${BASE_OUTPUT_DIR}/results"

mkdir -p "$STOCHASTIC_DIR"
mkdir -p "$DETERMINISTIC_DIR"
mkdir -p "$RESULTS_DIR"

echo "========================================="
echo "Comparing Stochastic vs Deterministic Modes"
echo "========================================="
echo ""
echo "Configuration:"
echo "  - Query: $QUERY_JSON"
echo "  - Number of runs per mode: $NUM_RUNS"
echo "  - Seed: $SEED"
echo "  - Diffusion samples per run: $NUM_SAMPLES"
echo ""

# Check if query file exists
if [ ! -f "$QUERY_JSON" ]; then
    echo "Error: Query JSON file not found: $QUERY_JSON"
    exit 1
fi

# Extract query ID from JSON (assuming it's in the format we expect)
QUERY_ID=$(python3 -c "import json; data = json.load(open('$QUERY_JSON')); print(list(data.keys())[0] if isinstance(data, dict) else data[0]['query_id'] if isinstance(data, list) else 'unknown')" 2>/dev/null || echo "unknown")

# Check if all files already exist - if so, skip inference and just calculate
ALL_FILES_EXIST=true
for i in $(seq 1 $NUM_RUNS); do
    STOCH_DIR="${STOCHASTIC_DIR}/run_${i}"
    DET_DIR="${DETERMINISTIC_DIR}/run_${i}"
    if ! ([ -d "$STOCH_DIR" ] && find "$STOCH_DIR" -name "*_seed_${SEED}_sample_1_model.cif" -type f | grep -q .) || \
       ! ([ -d "$DET_DIR" ] && find "$DET_DIR" -name "*_seed_${SEED}_sample_1_model.cif" -type f | grep -q .); then
        ALL_FILES_EXIST=false
        break
    fi
done

if [ "$ALL_FILES_EXIST" = true ]; then
    echo "All output files already exist. Skipping inference and calculating distances..."
    echo ""
    SKIP_INFERENCE=true
else
    SKIP_INFERENCE=false
    echo "Running stochastic mode $NUM_RUNS times..."
    echo "----------------------------------------"
    
    # Run stochastic mode NUM_RUNS times
    for i in $(seq 1 $NUM_RUNS); do
        RUN_DIR="${STOCHASTIC_DIR}/run_${i}"
        
        # Check if output already exists
        if [ -d "$RUN_DIR" ] && find "$RUN_DIR" -name "*_seed_${SEED}_sample_1_model.cif" -type f | grep -q .; then
            echo "Stochastic run $i/$NUM_RUNS: Output already exists, skipping..."
            echo "  ✓ Stochastic run $i (skipped - files exist)"
            continue
        fi
        
        echo "Stochastic run $i/$NUM_RUNS..."
        
        # Create temporary runner YAML with seed
        RUNNER_YAML="${RUN_DIR}/runner_config.yml"
        mkdir -p "$RUN_DIR"
        cat <<EOF > "$RUNNER_YAML"
experiment_settings:
  seeds: [$SEED]
EOF
        
        run_openfold predict \
            --query_json "$QUERY_JSON" \
            --output_dir "$RUN_DIR" \
            --runner_yaml "$RUNNER_YAML" \
            --use_msa_server True \
            --num_diffusion_samples "$NUM_SAMPLES" \
            --deterministic False \
            > "${RUN_DIR}/run_${i}.log" 2>&1
        
        if [ $? -ne 0 ]; then
            echo "Warning: Stochastic run $i failed. Check ${RUN_DIR}/run_${i}.log"
        else
            echo "  ✓ Stochastic run $i completed"
        fi
        
        # Clean up temporary YAML
        rm -f "$RUNNER_YAML"
    done

if [ "$SKIP_INFERENCE" = false ]; then
    echo ""
    echo "Running deterministic mode $NUM_RUNS times..."
    echo "----------------------------------------"
    
    # Run deterministic mode NUM_RUNS times
    for i in $(seq 1 $NUM_RUNS); do
        RUN_DIR="${DETERMINISTIC_DIR}/run_${i}"
        
        # Check if output already exists
        if [ -d "$RUN_DIR" ] && find "$RUN_DIR" -name "*_seed_${SEED}_sample_1_model.cif" -type f | grep -q .; then
            echo "Deterministic run $i/$NUM_RUNS: Output already exists, skipping..."
            echo "  ✓ Deterministic run $i (skipped - files exist)"
            continue
        fi
        
        echo "Deterministic run $i/$NUM_RUNS..."
        
        # Create temporary runner YAML with seed
        RUNNER_YAML="${RUN_DIR}/runner_config.yml"
        mkdir -p "$RUN_DIR"
        cat <<EOF > "$RUNNER_YAML"
experiment_settings:
  seeds: [$SEED]
EOF
        
        run_openfold predict \
            --query_json "$QUERY_JSON" \
            --output_dir "$RUN_DIR" \
            --runner_yaml "$RUNNER_YAML" \
            --use_msa_server True \
            --num_diffusion_samples "$NUM_SAMPLES" \
            --deterministic True \
            > "${RUN_DIR}/run_${i}.log" 2>&1
        
        if [ $? -ne 0 ]; then
            echo "Warning: Deterministic run $i failed. Check ${RUN_DIR}/run_${i}.log"
        else
            echo "  ✓ Deterministic run $i completed"
        fi
        
        # Clean up temporary YAML
        rm -f "$RUNNER_YAML"
    done
fi
fi

echo ""
echo "Calculating distances..."
echo "----------------------------------------"

# Create Python script to calculate distances
PYTHON_SCRIPT="${RESULTS_DIR}/calculate_distances.py"
cat <<'PYEOF' > "$PYTHON_SCRIPT"
import sys
import json
import numpy as np
from pathlib import Path
from biotite.structure.io import pdbx

def read_cif_coordinates(cif_path):
    """Read coordinates from a CIF file."""
    try:
        cif_file = pdbx.CIFFile.read(str(cif_path))
        structure = pdbx.get_structure(cif_file)
        return structure.coord[0]
    except Exception as e:
        print(f"Error reading {cif_path}: {e}", file=sys.stderr)
        return None

def calculate_rmsd(coords1, coords2):
    """Calculate RMSD between two coordinate arrays."""
    if coords1 is None or coords2 is None:
        return None
    if coords1.shape != coords2.shape:
        return None
    diff = coords1 - coords2
    distances = np.linalg.norm(diff, axis=1)
    return np.sqrt(np.mean(distances**2))

def calculate_mean_distance(coords1, coords2):
    """Calculate mean distance between corresponding atoms."""
    if coords1 is None or coords2 is None:
        return None
    if coords1.shape != coords2.shape:
        return None
    diff = coords1 - coords2
    distances = np.linalg.norm(diff, axis=1)
    return np.mean(distances)

def find_cif_files(base_dir, query_id, seed, sample_num=1):
    """Find CIF files in the output directory structure."""
    # Try different possible directory structures
    patterns = [
        f"{base_dir}/{query_id}/seed_{seed}/*_seed_{seed}_sample_{sample_num}_model.cif",
        f"{base_dir}/*/{query_id}/seed_{seed}/*_seed_{seed}_sample_{sample_num}_model.cif",
        f"{base_dir}/*/seed_{seed}/*_seed_{seed}_sample_{sample_num}_model.cif",
    ]
    
    from glob import glob
    for pattern in patterns:
        files = glob(pattern)
        if files:
            return files[0]
    return None

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python calculate_distances.py <stochastic_dir> <deterministic_dir> <query_id> <seed> <num_runs>", file=sys.stderr)
        sys.exit(1)
    
    stochastic_dir = Path(sys.argv[1])
    deterministic_dir = Path(sys.argv[2])
    query_id = sys.argv[3]
    seed = int(sys.argv[4])
    num_runs = int(sys.argv[5])
    
    # Load all coordinates first
    stoch_coords = []
    det_coords = []
    
    print(f"Loading coordinates from {num_runs} runs...")
    print(f"Query ID: {query_id}, Seed: {seed}")
    print()
    
    for run_num in range(1, num_runs + 1):
        stoch_dir = stochastic_dir / f"run_{run_num}"
        det_dir = deterministic_dir / f"run_{run_num}"
        
        # Find CIF files
        stoch_cif = find_cif_files(str(stoch_dir), query_id, seed, 1)
        det_cif = find_cif_files(str(det_dir), query_id, seed, 1)
        
        if stoch_cif is None or det_cif is None:
            print(f"Warning: Could not find CIF files for run {run_num}")
            continue
        
        # Read coordinates
        coords_stoch = read_cif_coordinates(stoch_cif)
        coords_det = read_cif_coordinates(det_cif)
        
        if coords_stoch is None or coords_det is None:
            print(f"Warning: Could not read coordinates for run {run_num}")
            continue
        
        stoch_coords.append(coords_stoch)
        det_coords.append(coords_det)
    
    if len(stoch_coords) != num_runs or len(det_coords) != num_runs:
        print(f"ERROR: Could not load all {num_runs} runs!")
        print(f"  Loaded {len(stoch_coords)} stochastic and {len(det_coords)} deterministic runs")
        sys.exit(1)
    
    print("=" * 60)
    print("BETWEEN MODES: Stochastic vs Deterministic")
    print("=" * 60)
    print()
    
    # Compare between modes (stochastic vs deterministic)
    between_distances = []
    between_rmsds = []
    
    for run_num in range(num_runs):
        mean_dist = calculate_mean_distance(stoch_coords[run_num], det_coords[run_num])
        rmsd = calculate_rmsd(stoch_coords[run_num], det_coords[run_num])
        
        if mean_dist is not None and rmsd is not None:
            between_distances.append(float(mean_dist))
            between_rmsds.append(float(rmsd))
            print(f"Run {run_num + 1}: Mean distance = {mean_dist:.4f} Å, RMSD = {rmsd:.4f} Å")
    
    print()
    if between_distances:
        avg_mean_dist = np.mean(between_distances)
        std_mean_dist = np.std(between_distances)
        avg_rmsd = np.mean(between_rmsds)
        std_rmsd = np.std(between_rmsds)
        
        print("Summary (Between Modes):")
        print(f"  Mean Distance - Average: {avg_mean_dist:.4f} Å, Std Dev: {std_mean_dist:.4f} Å")
        print(f"  RMSD - Average: {avg_rmsd:.4f} Å, Std Dev: {std_rmsd:.4f} Å")
        print()
    
    # Compare within stochastic mode (all pairwise comparisons)
    print("=" * 60)
    print("WITHIN STOCHASTIC MODE: Differences between runs")
    print("=" * 60)
    print()
    
    stoch_within_distances = []
    stoch_within_rmsds = []
    
    for i in range(num_runs):
        for j in range(i + 1, num_runs):
            mean_dist = calculate_mean_distance(stoch_coords[i], stoch_coords[j])
            rmsd = calculate_rmsd(stoch_coords[i], stoch_coords[j])
            
            if mean_dist is not None and rmsd is not None:
                stoch_within_distances.append(float(mean_dist))
                stoch_within_rmsds.append(float(rmsd))
                print(f"Run {i + 1} vs Run {j + 1}: Mean distance = {mean_dist:.4f} Å, RMSD = {rmsd:.4f} Å")
    
    print()
    if stoch_within_distances:
        avg_stoch_dist = np.mean(stoch_within_distances)
        std_stoch_dist = np.std(stoch_within_distances)
        avg_stoch_rmsd = np.mean(stoch_within_rmsds)
        std_stoch_rmsd = np.std(stoch_within_rmsds)
        
        print("Summary (Within Stochastic Mode):")
        print(f"  Mean Distance - Average: {avg_stoch_dist:.4f} Å, Std Dev: {std_stoch_dist:.4f} Å")
        print(f"  RMSD - Average: {avg_stoch_rmsd:.4f} Å, Std Dev: {std_stoch_rmsd:.4f} Å")
        print(f"  Min: {np.min(stoch_within_distances):.4f} Å, Max: {np.max(stoch_within_distances):.4f} Å")
        print()
    
    # Compare within deterministic mode (all pairwise comparisons)
    print("=" * 60)
    print("WITHIN DETERMINISTIC MODE: Differences between runs")
    print("=" * 60)
    print()
    
    det_within_distances = []
    det_within_rmsds = []
    
    for i in range(num_runs):
        for j in range(i + 1, num_runs):
            mean_dist = calculate_mean_distance(det_coords[i], det_coords[j])
            rmsd = calculate_rmsd(det_coords[i], det_coords[j])
            
            if mean_dist is not None and rmsd is not None:
                det_within_distances.append(float(mean_dist))
                det_within_rmsds.append(float(rmsd))
                print(f"Run {i + 1} vs Run {j + 1}: Mean distance = {mean_dist:.4f} Å, RMSD = {rmsd:.4f} Å")
    
    print()
    if det_within_distances:
        avg_det_dist = np.mean(det_within_distances)
        std_det_dist = np.std(det_within_distances)
        avg_det_rmsd = np.mean(det_within_rmsds)
        std_det_rmsd = np.std(det_within_rmsds)
        
        print("Summary (Within Deterministic Mode):")
        print(f"  Mean Distance - Average: {avg_det_dist:.4f} Å, Std Dev: {std_det_dist:.4f} Å")
        print(f"  RMSD - Average: {avg_det_rmsd:.4f} Å, Std Dev: {std_det_rmsd:.4f} Å")
        print(f"  Min: {np.min(det_within_distances):.4f} Å, Max: {np.max(det_within_distances):.4f} Å")
        print()
    
    # Overall summary
    print("=" * 60)
    print("OVERALL SUMMARY")
    print("=" * 60)
    print()
    print("Between Modes (Stochastic vs Deterministic):")
    if between_distances:
        print(f"  Mean Distance: {np.mean(between_distances):.4f} ± {np.std(between_distances):.4f} Å")
        print(f"  RMSD: {np.mean(between_rmsds):.4f} ± {np.std(between_rmsds):.4f} Å")
    print()
    print("Within Stochastic Mode (Run-to-Run Variation):")
    if stoch_within_distances:
        print(f"  Mean Distance: {np.mean(stoch_within_distances):.4f} ± {np.std(stoch_within_distances):.4f} Å")
        print(f"  RMSD: {np.mean(stoch_within_rmsds):.4f} ± {np.std(stoch_within_rmsds):.4f} Å")
    print()
    print("Within Deterministic Mode (Run-to-Run Variation):")
    if det_within_distances:
        print(f"  Mean Distance: {np.mean(det_within_distances):.4f} ± {np.std(det_within_distances):.4f} Å")
        print(f"  RMSD: {np.mean(det_within_rmsds):.4f} ± {np.std(det_within_rmsds):.4f} Å")
    print()
    
    # Save results to JSON
    if between_distances:
        results = {
            "num_runs": int(num_runs),
            "query_id": str(query_id),
            "seed": int(seed),
            "between_modes": {
                "mean_distances": between_distances,
                "rmsds": between_rmsds,
                "avg_mean_distance": float(np.mean(between_distances)),
                "std_mean_distance": float(np.std(between_distances)),
                "avg_rmsd": float(np.mean(between_rmsds)),
                "std_rmsd": float(np.std(between_rmsds)),
            },
            "within_stochastic": {
                "mean_distances": stoch_within_distances,
                "rmsds": stoch_within_rmsds,
                "avg_mean_distance": float(np.mean(stoch_within_distances)) if stoch_within_distances else None,
                "std_mean_distance": float(np.std(stoch_within_distances)) if stoch_within_distances else None,
                "avg_rmsd": float(np.mean(stoch_within_rmsds)) if stoch_within_rmsds else None,
                "std_rmsd": float(np.std(stoch_within_rmsds)) if stoch_within_rmsds else None,
            },
            "within_deterministic": {
                "mean_distances": det_within_distances,
                "rmsds": det_within_rmsds,
                "avg_mean_distance": float(np.mean(det_within_distances)) if det_within_distances else None,
                "std_mean_distance": float(np.std(det_within_distances)) if det_within_distances else None,
                "avg_rmsd": float(np.mean(det_within_rmsds)) if det_within_rmsds else None,
                "std_rmsd": float(np.std(det_within_rmsds)) if det_within_rmsds else None,
            },
        }
        
        results_file = Path(stochastic_dir).parent / "results" / "distance_results.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to: {results_file}")
    else:
        print("ERROR: No successful comparisons!")
        sys.exit(1)
PYEOF

# Find query ID from first successful run
FIRST_STOCH_DIR="${STOCHASTIC_DIR}/run_1"
if [ -d "$FIRST_STOCH_DIR" ]; then
    # Try to find the query ID from directory structure
    FOUND_QUERY_ID=$(find "$FIRST_STOCH_DIR" -type d -name "seed_${SEED}" | head -1 | xargs dirname | xargs basename 2>/dev/null || echo "$QUERY_ID")
    if [ "$FOUND_QUERY_ID" != "$QUERY_ID" ] && [ -n "$FOUND_QUERY_ID" ]; then
        QUERY_ID="$FOUND_QUERY_ID"
    fi
fi

# Run distance calculation
python3 "$PYTHON_SCRIPT" "$STOCHASTIC_DIR" "$DETERMINISTIC_DIR" "$QUERY_ID" "$SEED" "$NUM_RUNS"

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "Comparison completed successfully!"
    echo "========================================="
    echo ""
    echo "Output directories:"
    echo "  Stochastic:    $STOCHASTIC_DIR"
    echo "  Deterministic:  $DETERMINISTIC_DIR"
    echo "  Results:        $RESULTS_DIR"
    echo ""
else
    echo ""
    echo "========================================="
    echo "Error during distance calculation!"
    echo "========================================="
    exit 1
fi
