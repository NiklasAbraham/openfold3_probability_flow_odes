#!/usr/bin/env python3
"""
cif_to_af3json_and_yaml.py

Convert an mmCIF/.cif file to:
  - AlphaFold-3 JSON (per DeepMind input.md),
  - Boltz-style YAML (schema provided by user).

Behavior:
  - By default writes both JSON and YAML (same basename).
  - Control outputs with --json / --yaml flags.
  - YAML contains NO constraints and omits templates/properties (per user).
  - RDKit is optional (used to derive ligand SMILES if possible).

Requirements:
  pip install gemmi pyyaml
  (optional) RDKit via conda: conda install -c conda-forge rdkit

Example:
  python cif_to_af3json_and_yaml.py input.cif
  python cif_to_af3json_and_yaml.py input.cif --no-json --yaml-only
  python cif_to_af3json_and_yaml.py input.cif --out outbasename --no-yaml

Notes:
  - The script tries to detect protein/DNA/RNA chains using common 3-letter codes.
  - Ligands are collected by residue name (ccd code). If RDKit and chem_comp loops are present,
    the script attempts to construct SMILES and attaches it to ligand entries (smiles exclusive with ccd).
"""

from __future__ import annotations
import argparse
import json
import os
from collections import OrderedDict, defaultdict
from typing import List, Dict, Any

try:
    import gemmi
except Exception as e:
    raise SystemExit("gemmi is required. Install with: pip install gemmi") from e

try:
    import yaml
except Exception as e:
    raise SystemExit("PyYAML is required. Install with: pip install pyyaml") from e

# RDKit optional
try:
    from rdkit import Chem
    from rdkit.Chem import rdmolfiles
    RDKit_AVAILABLE = True
except Exception:
    RDKit_AVAILABLE = False

# Basic residue sets (extend if you need more exhaustive mapping)
AA3 = {
    "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS",
    "ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
    "MSE"
}
DNA3 = {"DA","DT","DG","DC","DI"}
RNA3 = {"A","C","G","U","URA","PSU","I"}

def is_protein_resname(rn: str) -> bool:
    return rn.upper() in AA3

def is_dna_resname(rn: str) -> bool:
    return rn.upper() in DNA3

def is_rna_resname(rn: str) -> bool:
    return rn.upper() in RNA3

def chain_sequence_from_chain(chain) -> str:
    """Return simple 1-letter sequence for a Gemmi chain. Non-standard -> X."""
    three_to_one = {
        "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
        "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
        "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"
    }
    seq_chars = []
    for res in chain:
        rn = res.name.strip().upper()
        if rn in three_to_one:
            seq_chars.append(three_to_one[rn])
        elif is_dna_resname(rn) or is_rna_resname(rn):
            seq_chars.append(rn[-1])
        else:
            seq_chars.append("X")
    return "".join(seq_chars)

def collect_entities(cif_path: str):
    """
    Parse mmCIF and return:
      - sequences_list: list of AF3 JSON 'sequences' entries (proteins/rna/dna/ligand)
      - yaml_sequences: list of YAML 'sequences' entries following schema
    """
    struct = gemmi.read_structure(cif_path)

    proteins = []
    rnas = []
    dnas = []
    ligands_by_resname = OrderedDict()

    # Classify chains
    for model in struct:
        for chain in model:
            aa_count = dna_count = rna_count = 0
            for res in chain:
                rn = res.name.strip().upper()
                if is_protein_resname(rn):
                    aa_count += 1
                elif is_dna_resname(rn):
                    dna_count += 1
                elif is_rna_resname(rn):
                    rna_count += 1
            chain_id = getattr(chain, "name", None) or getattr(chain, "chain_id", None) or "?"
            if aa_count >= max(dna_count, rna_count, 1) and aa_count > 0:
                proteins.append((chain_id, chain))
            elif rna_count >= max(aa_count, dna_count, 1) and rna_count > 0:
                rnas.append((chain_id, chain))
            elif dna_count > 0:
                dnas.append((chain_id, chain))
            else:
                # treat residues in this chain as ligands/hetero
                for res in chain:
                    rn = res.name.strip().upper()
                    if rn in ("HOH", "WAT"):
                        continue
                    ligands_by_resname.setdefault(rn, []).append((res, chain_id, res.seqid.num))

    # Also detect hetero residues inside polymer chains
    for model in struct:
        for chain in model:
            for res in chain:
                rn = res.name.strip().upper()
                if (not is_protein_resname(rn)) and (not is_dna_resname(rn)) and (not is_rna_resname(rn)):
                    if rn in ("HOH", "WAT"):
                        continue
                    ligands_by_resname.setdefault(rn, []).append((res, chain.name, res.seqid.num))

    # Build AF3 JSON 'sequences' entries and YAML 'sequences' entries
    af3_sequences = []
    yaml_sequences = []

    # polymers: proteins
    for chain_id, chain in proteins:
        seq = chain_sequence_from_chain(chain)
        protein_entry = {"protein": {"id": chain_id, "sequence": seq}}
        # detect simple modifications: non-standard residue at a position
        mods = []
        pos = 0
        for res in chain:
            pos += 1
            rn = res.name.strip().upper()
            if not is_protein_resname(rn):
                mods.append({"ptmType": rn, "ptmPosition": pos})
        if mods:
            protein_entry["protein"]["modifications"] = mods
        af3_sequences.append(protein_entry)

        # YAML polymer entry
        yaml_item = {
            "protein": {
                "id": chain_id,
                "sequence": seq,
                # 'msa' left empty unless user provides; omit field if None
                "cyclic": False
            }
        }
        if mods:
            # map to YAML modifications: position (1-based), ccd
            yaml_item["protein"]["modifications"] = []
            for m in mods:
                yaml_item["protein"]["modifications"].append({
                    "position": int(m["ptmPosition"]),
                    "ccd": m["ptmType"]
                })
        yaml_sequences.append(yaml_item)

    # RNA
    for chain_id, chain in rnas:
        seq = "".join([r.name.strip()[0] for r in chain])
        rna_entry = {"rna": {"id": chain_id, "sequence": seq}}
        mods = []
        pos = 0
        for res in chain:
            pos += 1
            rn = res.name.strip().upper()
            if not is_rna_resname(rn):
                mods.append({"modificationType": rn, "basePosition": pos})
        if mods:
            rna_entry["rna"]["modifications"] = mods
        af3_sequences.append(rna_entry)

        yaml_item = {
            "rna": {
                "id": chain_id,
                "sequence": seq,
                "cyclic": False
            }
        }
        if mods:
            yaml_item["rna"]["modifications"] = []
            for m in mods:
                yaml_item["rna"]["modifications"].append({
                    "position": int(m["basePosition"]),
                    "ccd": m["modificationType"]
                })
        yaml_sequences.append(yaml_item)

    # DNA
    for chain_id, chain in dnas:
        seq = "".join([r.name.strip()[-1] for r in chain])
        dna_entry = {"dna": {"id": chain_id, "sequence": seq}}
        mods = []
        pos = 0
        for res in chain:
            pos += 1
            rn = res.name.strip().upper()
            if not is_dna_resname(rn):
                mods.append({"modificationType": rn, "basePosition": pos})
        if mods:
            dna_entry["dna"]["modifications"] = mods
        af3_sequences.append(dna_entry)

        yaml_item = {
            "dna": {
                "id": chain_id,
                "sequence": seq,
                "cyclic": False
            }
        }
        if mods:
            yaml_item["dna"]["modifications"] = []
            for m in mods:
                yaml_item["dna"]["modifications"].append({
                    "position": int(m["basePosition"]),
                    "ccd": m["modificationType"]
                })
        yaml_sequences.append(yaml_item)

    # Ligands
    base_ord = ord('G')
    offset = 0
    ligand_meta = []  # store mapping to allow later SMILES assignment {ccd: (yaml_index, af3_index,...)}
    for rn, instances in ligands_by_resname.items():
        count = len(instances)
        if count == 1:
            lid = chr(base_ord + offset)
        else:
            lid = [f"{chr(base_ord + offset)}{j+1}" for j in range(count)]
        offset += 1

        # AF3 ligand entry: include ccdCodes (and maybe smiles later)
        lig_entry = {"ligand": {"id": lid, "ccdCodes": [rn], "description": f"Auto-extracted from mmCIF: {rn} (occurrences={count})"}}
        af3_index = len(af3_sequences)
        af3_sequences.append(lig_entry)

        # YAML ligand entry: use smiles if available later, otherwise ccd
        yaml_lig = {
            "ligand": {
                "id": lid,
                # include ccd now; if we later have SMILES we will replace ccd with smiles per "exclusive" rule
                "ccd": rn,
                "cyclic": False
            }
        }
        yaml_index = len(yaml_sequences)
        yaml_sequences.append(yaml_lig)

        # record residue instances for possible SMILES building or constraints (we won't add constraints)
        ligand_meta.append({
            "ccd": rn,
            "instances": instances,
            "af3_idx": af3_index,
            "yaml_idx": yaml_index
        })

    # Try to construct SMILES from chem_comp loops if RDKit is available and chem_comp info present
    if RDKit_AVAILABLE:
        try:
            doc = gemmi.cif.read_file(cif_path)
            block = doc.sole_block()
            # use block.find with prefixes for chem_comp_atom and chem_comp_bond
            atom_table = block.find("_chem_comp_atom.", ["comp_id", "atom_id", "type_symbol"])  # may be None
            bond_table = block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])  # may be None

            comp_atoms = defaultdict(list)
            if atom_table is not None:
                for row in atom_table:
                    # row can be accessed by keys or indices; handle both
                    try:
                        comp = row["comp_id"].strip().upper()
                        atom_id = row["atom_id"].strip()
                        type_symbol = row["type_symbol"].strip()
                    except Exception:
                        comp = row[0].strip().upper(); atom_id = row[1].strip(); type_symbol = row[2].strip()
                    comp_atoms[comp].append((atom_id, type_symbol))

            comp_bonds = defaultdict(list)
            if bond_table is not None:
                for row in bond_table:
                    try:
                        comp = row["comp_id"].strip().upper()
                        a1 = row["atom_id_1"].strip()
                        a2 = row["atom_id_2"].strip()
                        vo = row["value_order"].strip()
                    except Exception:
                        comp = row[0].strip().upper(); a1 = row[1].strip(); a2 = row[2].strip(); vo = row[3].strip()
                    comp_bonds[comp].append((a1, a2, vo))
        except Exception:
            comp_atoms = {}
            comp_bonds = {}

        # mapping for bond orders
        order_map = {
            "1": Chem.BondType.SINGLE, "SINGLE": Chem.BondType.SINGLE,
            "2": Chem.BondType.DOUBLE, "DOUBLE": Chem.BondType.DOUBLE,
            "3": Chem.BondType.TRIPLE, "TRIPLE": Chem.BondType.TRIPLE,
            "AROMATIC": Chem.BondType.AROMATIC
        }

        for meta in ligand_meta:
            comp_id = meta["ccd"].upper()
            if comp_id not in comp_atoms:
                continue
            atoms = comp_atoms[comp_id]
            bonds = comp_bonds.get(comp_id, [])

            # build RWMol
            try:
                rw = Chem.RWMol()
                atomid_to_idx = {}
                for atom_id, type_sym in atoms:
                    # normalize type_sym to element symbol: take first alpha chars (simple heuristic)
                    el = ''.join([c for c in type_sym if c.isalpha()])
                    if not el:
                        el = 'C'
                    # RDKit expects proper element symbols: capitalize first letter, lower second if present
                    el = el.capitalize()
                    try:
                        atom = Chem.Atom(el)
                    except Exception:
                        atom = Chem.Atom("C")
                    idx = rw.AddAtom(atom)
                    atomid_to_idx[atom_id] = idx

                ok = True
                for a1, a2, vo in bonds:
                    if a1 not in atomid_to_idx or a2 not in atomid_to_idx:
                        ok = False
                        break
                    i1 = atomid_to_idx[a1]
                    i2 = atomid_to_idx[a2]
                    bt = order_map.get(vo.upper(), Chem.BondType.SINGLE)
                    rw.AddBond(i1, i2, bt)

                mol = None
                if ok:
                    mol = rw.GetMol()
                    Chem.SanitizeMol(mol)  # may raise
                if mol is None:
                    # fallback: try infer from coordinates using RDKit PDB parser on whole structure
                    try:
                        pdb_block = struct.make_string(fmt="pdb")
                        mol_from_pdb = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
                        if mol_from_pdb:
                            try:
                                Chem.SanitizeMol(mol_from_pdb)
                                mol = mol_from_pdb
                            except Exception:
                                mol = None
                    except Exception:
                        mol = None

                if mol is not None:
                    smiles = Chem.MolToSmiles(mol)
                    # attach SMILES to AF3 and YAML; remove ccd from YAML (exclusive)
                    af3_idx = meta["af3_idx"]
                    yaml_idx = meta["yaml_idx"]
                    # attach to af3 sequence
                    af3_sequences[af3_idx]["ligand"]["smiles"] = smiles
                    # Update YAML: replace 'ccd' key with 'smiles' (exclusive)
                    if "ligand" in yaml_sequences[yaml_idx]:
                        yaml_sequences[yaml_idx]["ligand"].pop("ccd", None)
                        yaml_sequences[yaml_idx]["ligand"]["smiles"] = smiles
            except Exception:
                # don't fail on RDKit errors
                continue

    return af3_sequences, yaml_sequences

def build_af3_json_wrapper(sequences_list: List[Dict[str, Any]], job_name="cif_job", seeds: List[int]=None, version: int=4, user_ccd_path: str=None) -> Dict[str, Any]:
    if seeds is None or len(seeds) == 0:
        seeds = [1]
    out = {
        "name": job_name,
        "modelSeeds": seeds,
        "sequences": sequences_list,
        "dialect": "alphafold3",
        "version": version
    }
    if user_ccd_path:
        out["userCCDPath"] = user_ccd_path
    return out

def write_yaml(yaml_sequences: List[Dict[str, Any]], out_path: str):
    """Write YAML using user's schema: top-level 'sequences' key; omit constraints/templates/properties."""
    data = {"sequences": yaml_sequences}
    # use safe_dump, preserve order
    with open(out_path, "w") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=False)

def main():
    p = argparse.ArgumentParser(
        description="Convert mmCIF/.cif to AlphaFold-3 JSON and Boltz-style YAML"
    )
    p.add_argument("cif", help="Input mmCIF/.cif file OR a directory containing .cif files")
    p.add_argument("--out", "-o", help="Output base name (only applies if a single CIF is processed)", default=None)

    # Output control
    p.add_argument("--no-json", action="store_true", help="Do NOT write AlphaFold-3 JSON output")
    p.add_argument("--no-yaml", action="store_true", help="Do NOT write YAML output")

    # JSON-specific options
    p.add_argument("--seeds", nargs="+", type=int, default=[1], help="Model seeds for AF3 JSON")
    p.add_argument("--version", type=int, default=4, help="AF3 JSON version")
    p.add_argument("--user-ccd-path", default=None, help="Optional userCCDPath for AF3 JSON")

    args = p.parse_args()

    path = args.cif
    write_json = not args.no_json
    write_yaml_flag = not args.no_yaml

    # -------------------------------
    # Determine whether input is file or directory
    # -------------------------------
    if path.endswith(".cif") and os.path.isfile(path):
        cif_files = [path]
        multi_mode = False
    else:
        if not os.path.isdir(path):
            raise SystemExit(f"Error: '{path}' is neither a .cif file nor a directory.")
        cif_files = sorted([os.path.join(path, f) for f in os.listdir(path) if f.endswith(".cif")])
        multi_mode = True
        if not cif_files:
            raise SystemExit(f"No .cif files found in directory: {path}")

    errors = []

    # -------------------------------
    # Loop through CIF files
    # -------------------------------
    for cif_file in cif_files:
        try:
            base = (
                args.out
                if args.out and not multi_mode   # --out applies only in single-file mode
                else os.path.splitext(os.path.basename(cif_file))[0]
            )

            json_path = base + ".af3.json"
            yaml_path = base + ".boltz.yaml"

            # Skip if outputs exist (your code behavior)
            if os.path.exists(json_path) and os.path.exists(yaml_path):
                print(f"Skipping {cif_file} — outputs already exist.")
                continue

            print(f"\nProcessing: {cif_file}")

            # Collect entities (polymers + ligands)
            af3_seqs, yaml_seqs = collect_entities(cif_file)

            # -------------------------------
            # Write AF3 JSON
            # -------------------------------
            if write_json:
                af3 = build_af3_json_wrapper(
                    af3_seqs,
                    job_name=base,
                    seeds=args.seeds,
                    version=args.version,
                    user_ccd_path=args.user_ccd_path,
                )
                with open(json_path, "w") as fh:
                    json.dump(af3, fh, indent=2)
                print(f"  ✓ Wrote AlphaFold-3 JSON: {json_path}")

            # -------------------------------
            # Write YAML
            # -------------------------------
            if write_yaml_flag:
                write_yaml(yaml_seqs, yaml_path)
                print(f"  ✓ Wrote Boltz-style YAML: {yaml_path}")

        except Exception as e:
            msg = f"Error processing {cif_file}: {type(e).__name__} — {e}"
            errors.append(msg)

    # -------------------------------
    # Report errors after loop
    # -------------------------------
    if errors:
        print("\nErrors occurred during processing:")
        for err in errors:
            print(" -", err)


if __name__ == "__main__":
    main()
