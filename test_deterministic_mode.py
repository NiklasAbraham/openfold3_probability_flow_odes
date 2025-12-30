#!/usr/bin/env python3
"""
Simple test script to verify deterministic mode is properly configured.
This doesn't run a full inference, just checks that the configuration
and code paths are correct.
"""

import sys
import torch
from openfold3.projects.of3_all_atom.config.model_config import model_config
from openfold3.core.model.structure.diffusion_module import SampleDiffusion, DiffusionModule


def test_config_has_deterministic():
    """Test that the config has the deterministic parameter."""
    print("Testing configuration...")
    
    sample_diffusion_config = model_config["architecture"]["sample_diffusion"]
    
    assert "deterministic" in sample_diffusion_config, \
        "Config missing 'deterministic' parameter"
    
    assert isinstance(sample_diffusion_config["deterministic"], bool), \
        "'deterministic' parameter should be a boolean"
    
    print("  Config has deterministic parameter: OK")
    return True


def test_sample_diffusion_class():
    """Test that SampleDiffusion class accepts deterministic parameter."""
    print("Testing SampleDiffusion class...")
    
    # Create a minimal DiffusionModule config
    diffusion_config = model_config["architecture"]["diffusion_module"]
    
    # Create DiffusionModule instance
    dm = DiffusionModule(config=diffusion_config)
    
    # Test creating SampleDiffusion with deterministic=False
    sd_stochastic = SampleDiffusion(
        gamma_0=0.8,
        gamma_min=1.0,
        noise_scale=1.003,
        step_scale=1.5,
        diffusion_module=dm,
        deterministic=False,
    )
    
    assert not sd_stochastic.deterministic, \
        "Stochastic mode should have deterministic=False"
    
    print("  SampleDiffusion with deterministic=False: OK")
    
    # Test creating SampleDiffusion with deterministic=True
    sd_deterministic = SampleDiffusion(
        gamma_0=0.8,
        gamma_min=1.0,
        noise_scale=1.003,
        step_scale=1.5,
        diffusion_module=dm,
        deterministic=True,
    )
    
    assert sd_deterministic.deterministic, \
        "Deterministic mode should have deterministic=True"
    
    print("  SampleDiffusion with deterministic=True: OK")
    
    return True


def test_inference_experiment_runner():
    """Test that InferenceExperimentRunner can accept deterministic parameter."""
    print("Testing InferenceExperimentRunner...")
    
    try:
        from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
        
        # Check that __init__ signature includes deterministic
        import inspect
        sig = inspect.signature(InferenceExperimentRunner.__init__)
        params = sig.parameters
        
        assert "deterministic" in params, \
            "InferenceExperimentRunner.__init__ missing 'deterministic' parameter"
        
        assert params["deterministic"].default == False, \
            "deterministic parameter should default to False"
        
        print("  InferenceExperimentRunner signature: OK")
        
        # Check that set_deterministic_mode method exists
        assert hasattr(InferenceExperimentRunner, "set_deterministic_mode"), \
            "InferenceExperimentRunner missing 'set_deterministic_mode' method"
        
        print("  InferenceExperimentRunner.set_deterministic_mode: OK")
        
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def test_cli_has_deterministic():
    """Test that the CLI has the deterministic option."""
    print("Testing CLI...")
    
    try:
        with open("openfold3/run_openfold.py", "r") as f:
            content = f.read()
            
        assert "--deterministic" in content, \
            "CLI missing '--deterministic' option"
        
        assert "deterministic: bool = False" in content, \
            "predict function missing deterministic parameter"
        
        print("  CLI has --deterministic option: OK")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("Deterministic Mode Verification Tests")
    print("=" * 60)
    print()
    
    tests = [
        ("Configuration", test_config_has_deterministic),
        ("SampleDiffusion class", test_sample_diffusion_class),
        ("InferenceExperimentRunner", test_inference_experiment_runner),
        ("CLI options", test_cli_has_deterministic),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"ERROR in {test_name}: {e}")
            results.append((test_name, False))
        print()
    
    print("=" * 60)
    print("Test Results")
    print("=" * 60)
    
    all_passed = True
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False
    
    print()
    if all_passed:
        print("All tests passed!")
        return 0
    else:
        print("Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
