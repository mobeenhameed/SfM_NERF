#!/bin/bash
 
#SBATCH --account ldgiffune
#SBATCH --mail-user=ldgiffune@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J train_nerf
#SBATCH --output=/home/mhameed/Phase2/nerf_test_%j.log
#SBATCH --error=/home/mhameed/Phase2/nerf_test_%j.err

#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_b:1
#SBATCH -p quick
#SBATCH -t 9:00:00
#SBATCH -A cs595

python3 Phase2/Wrapper.py --mode test --checkpoint_path ./Phase2/checkpoint_new_sigma/lego/model.ckpt --images_path ./Phase2/rendered_output/lego  --n_rays_batch 4096
