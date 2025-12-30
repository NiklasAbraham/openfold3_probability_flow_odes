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
