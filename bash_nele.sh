#!/bin/bash
#SBATCH --job-name=boltz-inference
#SBATCH --gpus=4            # this also allocates 72 CPU cores and 115GB memory
#SBATCH --time=12:00:00
#SBATCH --output=boltz_inference_%j.out
#SBATCH --error=boltz_inference_%j.err


source ~/miniforge3/bin/activate
conda activate cuda_env
cd ~/projects/OpenFlow/boltz-hackathon-template/

nvidia-smi 		# check CUDA is working

boltz predict ../../Data/fold_bench_inputs/boltz_yaml/ --num_workers 48 --predict_mode deterministic --seed 42 --msa_dir /scratch/s5h/npqst.s5h/OpenFlow/msa/ --use_msa_server --out_dir /scratch/s5h/npqst.s5h/OpenFlow/boltz/deterministic_results/sample_steps_100_seed_42/ --sampling_steps 100 --devices 2 --write_full_pae --write_full_pde --recycling_steps 1 --diffusion_samples 25 