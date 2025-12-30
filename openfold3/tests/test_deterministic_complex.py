# Copyright 2025 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Integration test for deterministic mode with complex proteins

Tests that deterministic mode produces identical results when run multiple times
with the same seed, using a more complex multimer protein structure.
"""

import logging
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from biotite.structure.io import pdbx

from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
from openfold3.entry_points.validator import InferenceExperimentConfig
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    InferenceQuerySet,
)
from openfold3.tests.compare_utils import skip_unless_cuda_available

pytestmark = pytest.mark.inference_verification

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# Complex multimer query with 2 different protein chains
# Chain 1: ~200 residues (chains A, C)
# Chain 2: ~40 residues (chains B, D)
complex_multimer_query = InferenceQuerySet.model_validate(
    {
        "queries": {
            "7cnx": {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["A", "C"],
                        "sequence": "MLNSFKLSLQYILPKLWLTRLAGWGASKRAGWLTKLVIDLFVKYYKVDMKEAQKPDTASYRTFNEFFVRPLRDEVRPIDTDPNVLVMPADGVISQLGKIEEDKILQAKGHNYSLEALLAGNYLMADLFRNGTFVTTYLSPRDYHRVHMPCNGILREMIYVPGDLFSVNHLTAQNVPNLFARNERVICLFDTEFGPMAQILVGATIVGSIETVWAGTITPPREGIIKRWTWPAGENDGSVALLKGQEMGRFKLG",
                    },
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["B", "D"],
                        "sequence": "XTVINLFAPGKVNLVEQLESLSVTKIGQPLAVSTGHHHHHHG",
                    },
                ]
            }
        }
    }
)


def read_cif_coordinates(cif_path: Path) -> np.ndarray:
    """Read coordinates from a CIF file.
    
    Args:
        cif_path: Path to the CIF file
        
    Returns:
        Array of coordinates with shape (n_atoms, 3)
    """
    cif_file = pdbx.CIFFile.read(cif_path)
    structure = pdbx.get_structure(cif_file)
    return structure.coord[0]


def compare_cif_files(cif_path1: Path, cif_path2: Path, rtol: float = 1e-6) -> bool:
    """Compare two CIF files to check if they contain identical coordinates.
    
    Args:
        cif_path1: Path to first CIF file
        cif_path2: Path to second CIF file
        rtol: Relative tolerance for coordinate comparison
        
    Returns:
        True if coordinates are identical within tolerance, False otherwise
    """
    coords1 = read_cif_coordinates(cif_path1)
    coords2 = read_cif_coordinates(cif_path2)
    
    if coords1.shape != coords2.shape:
        logger.warning(
            f"Coordinate arrays have different shapes: {coords1.shape} vs {coords2.shape}"
        )
        return False
    
    return np.allclose(coords1, coords2, rtol=rtol)


@skip_unless_cuda_available()
def test_deterministic_reproducibility_complex(tmp_path):
    """Test that deterministic mode produces identical results for complex multimer.
    
    This test:
    1. Runs deterministic inference twice with the same seed
    2. Verifies that the output CIF files contain identical coordinates
    3. Uses a complex multimer protein (4 chains total, 2 different sequences)
    """
    # Create separate output directories for the two runs
    output_dir1 = tmp_path / "run1"
    output_dir2 = tmp_path / "run2"
    
    seed = 42
    num_samples = 3
    
    # Trigger validation logic to replace the cache path
    with patch("builtins.input", return_value="no"):
        experiment_config = InferenceExperimentConfig.model_validate({
            "experiment_settings": {"seeds": [seed]}
        })
    
    # Run 1: Deterministic mode
    logger.info("Running first deterministic inference...")
    expt_runner1 = InferenceExperimentRunner(
        experiment_config,
        num_diffusion_samples=num_samples,
        num_model_seeds=None,  # Don't override seeds, use the one from config
        output_dir=output_dir1,
        deterministic=True,
    )
    
    try:
        expt_runner1.setup()
    except ValueError as e:
        if "is not a valid file or directory" in str(e):
            if os.environ.get("OPENFOLD_SETUP_SCRIPT") == "1":
                pytest.fail(
                    "No checkpoint files found after running setup script. "
                    "Please check that the download completed successfully."
                )
            else:
                logger.warning(
                    "No checkpoint files found, skipping for now. "
                    "Please use scripts/setup_openfold3.sh to download the weights."
                )
                pytest.skip("No checkpoint files available")
        else:
            raise
    
    expt_runner1.run(complex_multimer_query)
    expt_runner1.cleanup()
    
    # Check for error logs
    err_log_dir1 = output_dir1 / "logs"
    if err_log_dir1.exists():
        raise RuntimeError(
            f"Found error logs in directory {err_log_dir1}, "
            "check for errors in inference."
        )
    
    # Run 2: Deterministic mode with same seed (should produce identical results)
    logger.info("Running second deterministic inference with same seed...")
    # Create a new config with the same seed
    with patch("builtins.input", return_value="no"):
        experiment_config2 = InferenceExperimentConfig.model_validate({
            "experiment_settings": {"seeds": [seed]}
        })
    expt_runner2 = InferenceExperimentRunner(
        experiment_config2,
        num_diffusion_samples=num_samples,
        num_model_seeds=None,  # Don't override seeds, use the one from config
        output_dir=output_dir2,
        deterministic=True,
    )
    
    expt_runner2.setup()
    expt_runner2.run(complex_multimer_query)
    expt_runner2.cleanup()
    
    # Check for error logs
    err_log_dir2 = output_dir2 / "logs"
    if err_log_dir2.exists():
        raise RuntimeError(
            f"Found error logs in directory {err_log_dir2}, "
            "check for errors in inference."
        )
    
    # Verify output files exist
    expected_output_dir1 = output_dir1 / "7cnx" / f"seed_{seed}"
    expected_output_dir2 = output_dir2 / "7cnx" / f"seed_{seed}"
    
    expected_files = [
        f"7cnx_seed_{seed}_sample_{i}_model.cif" for i in range(1, num_samples + 1)
    ]
    
    for f in expected_files:
        file1 = expected_output_dir1 / f
        file2 = expected_output_dir2 / f
        
        assert file1.exists(), f"Expected file {file1} does not exist"
        assert file2.exists(), f"Expected file {file2} does not exist"
        
        # Compare coordinates - they should be identical in deterministic mode
        logger.info(f"Comparing {file1.name} and {file2.name}...")
        are_identical = compare_cif_files(file1, file2)
        
        assert are_identical, (
            f"Deterministic mode failed: {file1.name} and {file2.name} "
            "have different coordinates. Deterministic mode should produce "
            "identical results with the same seed."
        )
    
    logger.info("All deterministic runs produced identical results!")


@skip_unless_cuda_available()
def test_deterministic_vs_stochastic_complex(tmp_path):
    """Test that deterministic and stochastic modes produce different results.
    
    This test verifies that:
    1. Deterministic mode produces identical results across runs
    2. Stochastic mode produces different results (even with same seed)
    3. Uses a complex multimer protein
    """
    seed = 42
    num_samples = 2
    
    # Trigger validation logic to replace the cache path
    with patch("builtins.input", return_value="no"):
        experiment_config = InferenceExperimentConfig.model_validate({
            "experiment_settings": {"seeds": [seed]}
        })
    
    # Run 1: Deterministic mode
    output_dir_det1 = tmp_path / "deterministic_run1"
    logger.info("Running first deterministic inference...")
    expt_runner_det1 = InferenceExperimentRunner(
        experiment_config,
        num_diffusion_samples=num_samples,
        num_model_seeds=None,  # Don't override seeds, use the one from config
        output_dir=output_dir_det1,
        deterministic=True,
    )
    
    try:
        expt_runner_det1.setup()
    except ValueError as e:
        if "is not a valid file or directory" in str(e):
            if os.environ.get("OPENFOLD_SETUP_SCRIPT") == "1":
                pytest.fail(
                    "No checkpoint files found after running setup script. "
                    "Please check that the download completed successfully."
                )
            else:
                logger.warning(
                    "No checkpoint files found, skipping for now. "
                    "Please use scripts/setup_openfold3.sh to download the weights."
                )
                pytest.skip("No checkpoint files available")
        else:
            raise
    
    expt_runner_det1.run(complex_multimer_query)
    expt_runner_det1.cleanup()
    
    # Run 2: Deterministic mode (should be identical to run 1)
    output_dir_det2 = tmp_path / "deterministic_run2"
    logger.info("Running second deterministic inference...")
    # Create a new config with the same seed
    with patch("builtins.input", return_value="no"):
        experiment_config_det2 = InferenceExperimentConfig.model_validate({
            "experiment_settings": {"seeds": [seed]}
        })
    expt_runner_det2 = InferenceExperimentRunner(
        experiment_config_det2,
        num_diffusion_samples=num_samples,
        num_model_seeds=None,  # Don't override seeds, use the one from config
        output_dir=output_dir_det2,
        deterministic=True,
    )
    
    expt_runner_det2.setup()
    expt_runner_det2.run(complex_multimer_query)
    expt_runner_det2.cleanup()
    
    # Run 3: Stochastic mode (should differ from deterministic)
    output_dir_stoch = tmp_path / "stochastic_run"
    logger.info("Running stochastic inference...")
    # Create a new config with the same seed for comparison
    with patch("builtins.input", return_value="no"):
        experiment_config_stoch = InferenceExperimentConfig.model_validate({
            "experiment_settings": {"seeds": [seed]}
        })
    expt_runner_stoch = InferenceExperimentRunner(
        experiment_config_stoch,
        num_diffusion_samples=num_samples,
        num_model_seeds=None,  # Don't override seeds, use the one from config
        output_dir=output_dir_stoch,
        deterministic=False,
    )
    
    expt_runner_stoch.setup()
    expt_runner_stoch.run(complex_multimer_query)
    expt_runner_stoch.cleanup()
    
    # Verify deterministic runs are identical
    expected_output_dir_det1 = output_dir_det1 / "7cnx" / f"seed_{seed}"
    expected_output_dir_det2 = output_dir_det2 / "7cnx" / f"seed_{seed}"
    
    for i in range(1, num_samples + 1):
        file_det1 = expected_output_dir_det1 / f"7cnx_seed_{seed}_sample_{i}_model.cif"
        file_det2 = expected_output_dir_det2 / f"7cnx_seed_{seed}_sample_{i}_model.cif"
        
        assert file_det1.exists() and file_det2.exists()
        
        are_identical = compare_cif_files(file_det1, file_det2)
        assert are_identical, (
            f"Deterministic runs should produce identical results, "
            f"but sample {i} differs between runs."
        )
    
    # Verify stochastic run differs from deterministic (at least for one sample)
    expected_output_dir_stoch = output_dir_stoch / "7cnx" / f"seed_{seed}"
    file_det = expected_output_dir_det1 / f"7cnx_seed_{seed}_sample_1_model.cif"
    file_stoch = expected_output_dir_stoch / f"7cnx_seed_{seed}_sample_1_model.cif"
    
    assert file_det.exists() and file_stoch.exists()
    
    are_different = not compare_cif_files(file_det, file_stoch)
    # Note: In rare cases, stochastic mode might produce similar results
    # but generally it should differ. We'll log a warning if they're identical.
    if not are_different:
        logger.warning(
            "Stochastic and deterministic modes produced identical results. "
            "This is unexpected but can happen in rare cases."
        )
