#!/bin/bash
 
#SBATCH --account ldgiffune
#SBATCH --mail-user=ldgiffune@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J train_nerf
#SBATCH --output=slurm_outputs/test.out
#SBATCH --error=slurm_outputs/test.err

#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_b:1
#SBATCH -p quick
#SBATCH -t 9:00:00
#SBATCH -A cs595

python3 Phase2/Wrapper.py --mode test --checkpoint_path ./Phase2/checkpoint_new_sigma/ship/ckpt_10000.ckpt --images_path ./Phase2/rendered_output/ship  --n_rays_batch 4096
