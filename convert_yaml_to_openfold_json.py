#!/usr/bin/env python3
"""
Convert YAML query files to OpenFold3 JSON format.

This script converts YAML files in the nele_selected_data_run format
to OpenFold3 inference query JSON format.
"""

import json
import yaml
from pathlib import Path
from typing import Any, Dict, List, Union


def parse_chain_id(chain_id: Union[str, List[str]]) -> List[str]:
    """Convert chain ID to list format."""
    if isinstance(chain_id, list):
        return chain_id
    return [chain_id]


def convert_modifications_to_non_canonical(modifications: List[Dict[str, Any]]) -> Dict[str, str]:
    """Convert modifications list to non_canonical_residues dict."""
    if not modifications:
        return None
    
    non_canonical = {}
    for mod in modifications:
        position = str(mod.get("position", ""))
        ccd = mod.get("ccd", "")
        if position and ccd:
            non_canonical[position] = ccd
    
    return non_canonical if non_canonical else None


def find_msa_files(base_dir: Path, query_name: str, chain_idx: int) -> Dict[str, List[str]]:
    """
    Find MSA files for a given chain.
    
    Returns dict with 'main_msa_file_paths' and 'paired_msa_file_paths' if found.
    """
    msa_dir = base_dir / "msa"
    msa_paths = {
        "main_msa_file_paths": [],
        "paired_msa_file_paths": []
    }
    
    # Check for unpaired MSA files
    unpaired_dir = msa_dir / f"{query_name}_unpaired_tmp_env"
    if unpaired_dir.exists():
        # Look for common MSA file names
        msa_files = [
            "uniref.a3m",
            "bfd.mgnify30.metaeuk30.smag30.a3m",
        ]
        for msa_file in msa_files:
            msa_path = unpaired_dir / msa_file
            if msa_path.exists():
                msa_paths["main_msa_file_paths"].append(str(msa_path.absolute()))
    
    # Check for paired MSA files
    paired_dir = msa_dir / f"{query_name}_paired_tmp_pairgreedy-env"
    if paired_dir.exists():
        paired_file = paired_dir / "pair.a3m"
        if paired_file.exists():
            msa_paths["paired_msa_file_paths"].append(str(paired_file.absolute()))
    
    # Return None if no MSAs found (will use MSA server)
    if not msa_paths["main_msa_file_paths"] and not msa_paths["paired_msa_file_paths"]:
        return None
    
    # Return None for empty lists
    if not msa_paths["main_msa_file_paths"]:
        msa_paths.pop("main_msa_file_paths")
    if not msa_paths["paired_msa_file_paths"]:
        msa_paths.pop("paired_msa_file_paths")
    
    return msa_paths if msa_paths else None


def convert_yaml_to_openfold_json(
    yaml_path: Path,
    output_path: Path = None,
    msa_base_dir: Path = None,
    use_precomputed_msa: bool = True
) -> Dict[str, Any]:
    """
    Convert a YAML file to OpenFold3 JSON format.
    
    Args:
        yaml_path: Path to input YAML file
        output_path: Path to output JSON file (optional)
        msa_base_dir: Base directory for MSA files (default: yaml_path.parent)
        use_precomputed_msa: Whether to include MSA file paths if found
    
    Returns:
        Dictionary in OpenFold3 JSON format
    """
    # Load YAML
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    # Extract query name from filename (e.g., "5sbj-assembly1.yaml" -> "5sbj-assembly1")
    query_name = yaml_path.stem
    
    # Set MSA base directory
    if msa_base_dir is None:
        msa_base_dir = yaml_path.parent
    
    # Convert sequences to chains
    chains = []
    sequences = data.get("sequences", [])
    
    for chain_idx, seq_data in enumerate(sequences):
        chain = {}
        
        if "protein" in seq_data:
            # Protein chain
            protein_data = seq_data["protein"]
            chain["molecule_type"] = "PROTEIN"
            chain["chain_ids"] = parse_chain_id(protein_data.get("id", "A"))
            chain["sequence"] = protein_data.get("sequence", "")
            chain["description"] = None
            
            # Handle modifications
            modifications = protein_data.get("modifications", [])
            non_canonical = convert_modifications_to_non_canonical(modifications)
            if non_canonical:
                chain["non_canonical_residues"] = non_canonical
            else:
                chain["non_canonical_residues"] = None
            
            chain["smiles"] = None
            chain["ccd_codes"] = None
            
            # Add MSA file paths if available
            if use_precomputed_msa:
                msa_files = find_msa_files(msa_base_dir, query_name, chain_idx)
                if msa_files:
                    if "main_msa_file_paths" in msa_files:
                        chain["main_msa_file_paths"] = msa_files["main_msa_file_paths"]
                    if "paired_msa_file_paths" in msa_files:
                        chain["paired_msa_file_paths"] = msa_files["paired_msa_file_paths"]
                    chain["template_alignment_file_path"] = None
                    chain["template_entry_chain_ids"] = None
                else:
                    # No precomputed MSAs - will use MSA server
                    chain["main_msa_file_paths"] = None
                    chain["paired_msa_file_paths"] = None
                    chain["template_alignment_file_path"] = None
                    chain["template_entry_chain_ids"] = None
            else:
                chain["main_msa_file_paths"] = None
                chain["paired_msa_file_paths"] = None
                chain["template_alignment_file_path"] = None
                chain["template_entry_chain_ids"] = None
            
            chain["sdf_file_path"] = None
            
        elif "ligand" in seq_data:
            # Ligand chain
            ligand_data = seq_data["ligand"]
            chain["molecule_type"] = "LIGAND"
            chain["chain_ids"] = parse_chain_id(ligand_data.get("id", "B"))
            
            # Check for CCD code or SMILES
            ccd = ligand_data.get("ccd", None)
            smiles = ligand_data.get("smiles", None)
            
            if ccd:
                chain["ccd_codes"] = ccd
                chain["smiles"] = None
            elif smiles:
                chain["smiles"] = smiles
                chain["ccd_codes"] = None
            else:
                raise ValueError(f"Ligand chain {chain['chain_ids']} must have either 'ccd' or 'smiles'")
            
            chain["sequence"] = None
            chain["description"] = None
            chain["non_canonical_residues"] = None
            chain["main_msa_file_paths"] = None
            chain["paired_msa_file_paths"] = None
            chain["template_alignment_file_path"] = None
            chain["template_entry_chain_ids"] = None
            chain["sdf_file_path"] = None
        
        chains.append(chain)
    
    # Build OpenFold3 JSON structure
    openfold_json = {
        "seeds": [42],
        "queries": {
            query_name: {
                "query_name": query_name,
                "chains": chains,
                "use_msas": True,
                "use_paired_msas": True,
                "use_main_msas": True,
                "covalent_bonds": None
            }
        }
    }
    
    # Write to file if output path provided
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(openfold_json, f, indent=4)
        print(f"Converted {yaml_path} -> {output_path}")
    
    return openfold_json


def convert_all_yamls(
    input_dir: Path,
    output_dir: Path = None,
    use_precomputed_msa: bool = True
):
    """Convert all YAML files in a directory."""
    if output_dir is None:
        output_dir = input_dir / "json_output"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    yaml_files = list(input_dir.glob("*.yaml"))
    
    if not yaml_files:
        print(f"No YAML files found in {input_dir}")
        return
    
    print(f"Found {len(yaml_files)} YAML files to convert")
    
    for yaml_file in yaml_files:
        json_file = output_dir / f"{yaml_file.stem}.json"
        try:
            convert_yaml_to_openfold_json(
                yaml_file,
                json_file,
                msa_base_dir=input_dir,
                use_precomputed_msa=use_precomputed_msa
            )
        except Exception as e:
            print(f"Error converting {yaml_file}: {e}")
    
    print(f"\nConversion complete! Output directory: {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Convert YAML query files to OpenFold3 JSON format"
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input YAML file or directory containing YAML files"
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output JSON file or directory (default: input_dir/json_output or input_file.json)"
    )
    parser.add_argument(
        "--no-msa",
        action="store_true",
        help="Don't include precomputed MSA file paths (use MSA server instead)"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if not input_path.exists():
        print(f"Error: {input_path} does not exist")
        exit(1)
    
    if input_path.is_file():
        # Single file conversion
        if args.output is None:
            output_path = input_path.with_suffix('.json')
        else:
            output_path = Path(args.output)
        
        convert_yaml_to_openfold_json(
            input_path,
            output_path,
            use_precomputed_msa=not args.no_msa
        )
    elif input_path.is_dir():
        # Directory conversion
        convert_all_yamls(
            input_path,
            args.output,
            use_precomputed_msa=not args.no_msa
        )
    else:
        print(f"Error: {input_path} is not a file or directory")
        exit(1)
