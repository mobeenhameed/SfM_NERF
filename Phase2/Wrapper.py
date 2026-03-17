import argparse
import glob
from tqdm import tqdm
import random
from torch.utils.tensorboard import SummaryWriter
import imageio
import torch
import matplotlib.pyplot as plt
import os
from torch.nn import functional as F
from torch.optim import AdamW

from NeRFModel import *
from load_blender import load_blender_data
from rays import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(0)

def loadDataset(data_path, mode):
    """
    Input:
        data_path: dataset path
        mode: train or test
    Outputs:
        camera_info: image width, height, camera matrix 
        images: images
        pose: corresponding camera pose in world frame
    """
    images, pose, camera_info = load_blender_data(data_path, mode)
    return images, pose, camera_info

# def PixelToRay(camera_info, pose, pixelPosition, args):
#     """
#     Input:
#         camera_info: image width, height, camera matrix 
#         pose: camera pose in world frame
#         pixelPoition: pixel position in the image
#         args: get near and far range, sample rate ...
#     Outputs:
#         ray origin and direction
#     """

def generateBatch(images, poses, camera_info, args):
    """
    Input:
        images: all images in dataset
        poses: corresponding camera pose in world frame
        camera_info: image width, height, camera matrix
        args: get batch size related information
    Outputs:
        A set of rays
    """
    H, W, F = camera_info
    poses = torch.from_numpy(poses).to(device)
    
    rays_o, rays_d, i, j = get_rays_batch(H, W, F, poses)
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)
    i = i.reshape(-1)
    j = j.reshape(-1)

    idx = torch.randint(0, rays_o.shape[0], (args.n_rays_batch,), device=device)
    rays_o_batch = rays_o[idx]
    rays_d_batch = rays_d[idx]
    i_batch = i[idx].cpu()
    j_batch = j[idx].cpu()

    gt = torch.from_numpy(images[idx.cpu() //(H*W), i_batch, j_batch, :3]).float().to(device)

    
    return rays_o_batch, rays_d_batch, gt


def render(model, rays_origin, rays_direction, args):
    """
    Input:
        model: NeRF model
        rays_origin:    [N, 3] ray origins in world space
        rays_direction: [N, 3] ray directions (unit vectors) in world space
        args: near/far bounds, n_sample, etc.
    Outputs:
        rgb_map: [N, 3] composited RGB colour for each ray
    """
    near = getattr(args, 'near', 2.0)
    far  = getattr(args, 'far',  6.0)

    # Stratified sampling along each ray
    # pts: [N, S, 3]   z_vals: [N, S]
    pts, z_vals = sample_points_along_rays(
        rays_origin, rays_direction, near, far, args.n_sample,
        perturb=model.training
    )

    N, S = pts.shape[:2]

    # Flatten (N, S) → (N*S,) so we can run a single forward pass
    pts_flat  = pts.reshape(N * S, 3)
    dirs_flat = rays_direction[:, None, :].expand(N, S, 3).reshape(N * S, 3)

    # Model output: [N*S, 4] → columns are (R, G, B, σ)
    raw = model(pts_flat, dirs_flat).reshape(N, S, 4)

    rgb_raw   = raw[..., :3]   # [N, S, 3]  already sigmoid'd in model
    sigma_raw = raw[..., 3]    # [N, S]     raw (unbounded) density

    # Inter-sample distances δ_i  (last bin is open → very large δ)
    deltas = z_vals[..., 1:] - z_vals[..., :-1]                                  # [N, S-1]
    deltas = torch.cat([deltas, torch.full_like(deltas[..., :1], 1e10)], dim=-1) # [N, S]

    # α_i = 1 − exp(−ReLU(σ_i) · δ_i)
    alpha = 1.0 - torch.exp(-F.relu(sigma_raw) * deltas)  # [N, S]

    # Accumulated transmittance T_i = ∏_{j<i} (1 − α_j)
    ones = torch.ones(N, 1, device=alpha.device)
    T = torch.cumprod(torch.cat([ones, 1.0 - alpha[:, :-1] + 1e-10], dim=-1), dim=-1)  # [N, S]

    # Rendering weights w_i = T_i · α_i
    weights = T * alpha  # [N, S]

    # Composite colour:  C = Σ_i w_i · c_i
    rgb_map = (weights.unsqueeze(-1) * rgb_raw).sum(dim=1)  # [N, 3]

    return rgb_map

def loss(groundtruth, prediction):
    loss = torch.nn.MSELoss()
    return loss(prediction, groundtruth)

def train(images, poses, camera_info, args):
    model = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lrate)

    losses = []

    for iter in tqdm(range(args.max_iters), desc='Iteration', position=0):
        points, directions, gt = generateBatch(images, poses, camera_info, args)
        pred = render(model, points, directions, args)
        loss_this_iteration = loss(gt, pred)
        optimizer.zero_grad()
        loss_this_iteration.backward()
        optimizer.step()
        losses.append(loss_this_iteration.item())
        if iter % 1000 == 0:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'iter': iter,
            }, f'ckpt_{iter}.ckpt')
                
    torch.save(model.state_dict(), f"model.ckpt")

    plt.figure(figsize=(8,5))
    plt.plot(losses)
    plt.title("NeRF Training Loss")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig("training_loss.png", dpi=200)
    plt.close()



def test(images, poses, camera_info, args):
    H, W, F = camera_info

    model = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    os.makedirs(args.images_path, exist_ok=True)

    psnrs = []
    chunk = 1024

    with torch.no_grad():
        for img_idx in tqdm(range(len(poses)), desc="Rendering test images"):
            pose = torch.from_numpy(poses[img_idx]).float().to(device)

            rays_o, rays_d = get_rays(H, W, F, pose)   # [H, W, 3]
            rays_o = rays_o.reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)

            rgb_chunks = []
            for i in range(0, rays_o.shape[0], chunk):
                rgb_chunk = render(model, rays_o[i:i+chunk], rays_d[i:i+chunk], args)
                rgb_chunks.append(rgb_chunk)

            rgb = torch.cat(rgb_chunks, dim=0).reshape(H, W, 3)   # [H, W, 3]
            rgb_np = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

            imageio.imwrite(os.path.join(args.images_path, f"render_{img_idx:03d}.png"), rgb_np)

            # PSNR against ground-truth RGB (strip alpha channel)
            gt_rgb = images[img_idx, :, :, :3]   # [H, W, 3]  float32 in [0,1]
            mse = np.mean((rgb.cpu().numpy() - gt_rgb) ** 2)
            psnr = -10.0 * np.log10(mse + 1e-10)
            psnrs.append(psnr)
            tqdm.write(f"  img {img_idx:03d}  PSNR = {psnr:.2f} dB")

    print(f"\nMean PSNR over {len(psnrs)} test images: {np.mean(psnrs):.2f} dB")

def main(args):
    # load data
    print("Loading data...")
    images, poses, camera_info = loadDataset(args.data_path, args.mode)

    if args.mode == 'train':
        print("Start training")
        train(images, poses, camera_info, args)
    elif args.mode == 'test':
        print("Start testing")
        args.load_checkpoint = True
        test(images, poses, camera_info, args)

def configParser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path',default="./Phase2/Data/lego/",help="dataset path")
    parser.add_argument('--mode',default='train',help="train/test/val")
    parser.add_argument('--lrate',default=5e-4,type=float,help="training learning rate")
    parser.add_argument('--n_pos_freq',default=10,type=int,help="number of positional encoding frequencies for position")
    parser.add_argument('--n_dirc_freq',default=4,type=int,help="number of positional encoding frequencies for viewing direction")
    parser.add_argument('--n_rays_batch',default=32*32*4,type=int,help="number of rays per batch")
    parser.add_argument('--n_sample',default=64,type=int,help="number of sample per ray")
    parser.add_argument('--near',default=2.0,type=float,help="near bound for ray sampling")
    parser.add_argument('--far',default=6.0,type=float,help="far bound for ray sampling")
    parser.add_argument('--max_iters',default=10000,type=int,help="number of max iterations for training")
    parser.add_argument('--logs_path',default="./logs/",help="logs path")
    parser.add_argument('--checkpoint_path',default="./Phase2/checkpoints/model.ckpt",help="path to checkpoint file")
    parser.add_argument('--load_checkpoint',default=True,type=bool,help="whether to load checkpoint or not")
    parser.add_argument('--save_ckpt_iter',default=1000,type=int,help="num of iteration to save checkpoint")
    parser.add_argument('--images_path', default="./image/",help="folder to store images")
    return parser

if __name__ == "__main__":
    parser = configParser()
    args = parser.parse_args()
    main(args)