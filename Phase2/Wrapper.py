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


def volume_render(rgb_raw, sigma_raw, z_vals, noise_std=0.0):
    """
    Alpha compositing along rays (Eq. 3 from the NeRF paper).

    Args:
        rgb_raw:    [N, S, 3]  per-sample RGB (already sigmoid'd)
        sigma_raw:  [N, S]     per-sample raw density (unbounded)
        z_vals:     [N, S]     sample depths
        noise_std:  float      std of noise added to sigma during training (0 at inference)

    Returns:
        rgb_map: [N, 3]   composited colour per ray
        weights: [N, S]   rendering weights w_i = T_i * alpha_i
    """
    N = rgb_raw.shape[0]

    if noise_std > 0.0:
        sigma_raw = sigma_raw + torch.randn_like(sigma_raw) * noise_std

    deltas = z_vals[..., 1:] - z_vals[..., :-1]                                  # [N, S-1]
    deltas = torch.cat([deltas, torch.full_like(deltas[..., :1], 1e10)], dim=-1) # [N, S]

    alpha   = 1.0 - torch.exp(-F.relu(sigma_raw) * deltas)                       # [N, S]
    ones    = torch.ones(N, 1, device=alpha.device)
    T       = torch.cumprod(torch.cat([ones, 1.0 - alpha[:, :-1] + 1e-10], dim=-1), dim=-1)  # [N, S]
    weights = T * alpha                                                            # [N, S]

    rgb_map = (weights.unsqueeze(-1) * rgb_raw).sum(dim=1)                        # [N, 3]
    return rgb_map, weights


def render(model_coarse, model_fine, rays_o, rays_d, args, perturb=True):
    """
    Full hierarchical NeRF render: coarse pass → importance sampling → fine pass.

    Args:
        model_coarse: coarse NeRF network
        model_fine:   fine   NeRF network
        rays_o: [N, 3]  ray origins
        rays_d: [N, 3]  ray directions (unit vectors)
        args:   namespace with near, far, n_coarse, n_fine
        perturb: bool – stratified perturbation (True during training)

    Returns:
        rgb_coarse: [N, 3]
        rgb_fine:   [N, 3]
    """
    near, far        = args.near, args.far
    n_coarse, n_fine = args.n_coarse, args.n_fine
    N                = rays_o.shape[0]
    noise_std        = args.noise_std if perturb else 0.0

    # ── Coarse pass ──────────────────────────────────────────────────────────
    pts_c, z_c = sample_points_along_rays(rays_o, rays_d, near, far, n_coarse, perturb)

    raw_c = model_coarse(
        pts_c.reshape(N * n_coarse, 3),
        rays_d[:, None, :].expand(N, n_coarse, 3).reshape(N * n_coarse, 3),
    ).reshape(N, n_coarse, 4)

    rgb_coarse, weights_c = volume_render(raw_c[..., :3], raw_c[..., 3], z_c, noise_std)

    # ── Importance sampling for fine points ──────────────────────────────────
    z_mids = 0.5 * (z_c[:, :-1] + z_c[:, 1:])                        # [N, n_coarse-1]
    z_f    = sample_pdf(z_mids, weights_c[:, 1:-1], n_fine, perturb)  # [N, n_fine]

    # Merge coarse and fine samples and sort along each ray
    z_all, _ = torch.sort(torch.cat([z_c, z_f], dim=-1), dim=-1)      # [N, n_coarse+n_fine]

    # ── Fine pass ─────────────────────────────────────────────────────────────
    n_all = z_all.shape[-1]
    pts_f = rays_o[:, None, :] + rays_d[:, None, :] * z_all[:, :, None]

    raw_f = model_fine(
        pts_f.reshape(N * n_all, 3),
        rays_d[:, None, :].expand(N, n_all, 3).reshape(N * n_all, 3),
    ).reshape(N, n_all, 4)

    rgb_fine, _ = volume_render(raw_f[..., :3], raw_f[..., 3], z_all, noise_std)

    return rgb_coarse, rgb_fine


def train(images, poses, camera_info, args):
    model_coarse = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)
    model_fine   = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)

    # Paper: Adam with β1=0.9, β2=0.999, ε=1e-7; LR 5e-4 → 5e-5 (exponential decay)
    params    = list(model_coarse.parameters()) + list(model_fine.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lrate, betas=(0.9, 0.999), eps=1e-7)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda i: 0.1 ** (i / args.max_iters)
    )

    start_iter = 0
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model_coarse.load_state_dict(ckpt['model_coarse_state_dict'])
        model_fine.load_state_dict(ckpt['model_fine_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_iter = ckpt['iter'] + 1
        print(f"  Resumed at iteration {start_iter}")

    val_images, val_poses, _ = load_blender_data(args.data_path, 'val')

    writer = SummaryWriter(log_dir=args.logs_path)
    os.makedirs(args.save_dir, exist_ok=True)

    train_losses = []
    val_losses   = []

    for iter in tqdm(range(start_iter, args.max_iters), desc='Iteration', position=0):
        model_coarse.train()
        model_fine.train()

        rays_o, rays_d, gt = generateBatch(images, poses, camera_info, args)
        rgb_c, rgb_f       = render(model_coarse, model_fine, rays_o, rays_d, args, perturb=True)

        # Paper loss: MSE on both coarse and fine renderings (Eq. 6)
        loss_c     = F.mse_loss(rgb_c, gt)
        loss_f     = F.mse_loss(rgb_f, gt)
        total_loss = loss_c + loss_f

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        train_losses.append(total_loss.item())
        writer.add_scalar('Loss/train',        total_loss.item(), iter)
        writer.add_scalar('Loss/train_coarse', loss_c.item(),     iter)
        writer.add_scalar('Loss/train_fine',   loss_f.item(),     iter)

        if iter % args.save_ckpt_iter == 0 and iter > 0:
            model_coarse.eval()
            model_fine.eval()
            with torch.no_grad():
                vp, vd, vgt   = generateBatch(val_images, val_poses, camera_info, args)
                _, val_rgb    = render(model_coarse, model_fine, vp, vd, args, perturb=False)
                val_loss_val  = F.mse_loss(val_rgb, vgt).item()
            val_losses.append((iter, val_loss_val))
            writer.add_scalar('Loss/val', val_loss_val, iter)
            tqdm.write(f"  iter {iter:6d}  train={total_loss.item():.4f}  val={val_loss_val:.4f}  lr={scheduler.get_last_lr()[0]:.2e}")

            torch.save({
                'model_coarse_state_dict': model_coarse.state_dict(),
                'model_fine_state_dict':   model_fine.state_dict(),
                'optimizer_state_dict':    optimizer.state_dict(),
                'scheduler_state_dict':    scheduler.state_dict(),
                'iter': iter,
            }, os.path.join(args.save_dir, f'ckpt_{iter}.ckpt'))

    writer.close()
    torch.save({
        'model_coarse_state_dict': model_coarse.state_dict(),
        'model_fine_state_dict':   model_fine.state_dict(),
    }, os.path.join(args.save_dir, "model.ckpt"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(train_losses)
    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("MSE Loss (coarse + fine)")
    axes[0].grid(True)

    if val_losses:
        val_iters, val_vals = zip(*val_losses)
        axes[1].plot(val_iters, val_vals, marker='o')
        axes[1].set_title("Validation Loss (fine)")
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("MSE Loss")
        axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("training_loss.png", dpi=200)
    plt.close()


def test(images, poses, camera_info, args):
    H, W, F = camera_info

    model_coarse = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)
    model_fine   = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)

    ckpt = torch.load(args.checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and 'model_fine_state_dict' in ckpt:
        model_coarse.load_state_dict(ckpt['model_coarse_state_dict'])
        model_fine.load_state_dict(ckpt['model_fine_state_dict'])
    elif isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        # backward-compat: old single-model checkpoint
        model_coarse.load_state_dict(ckpt['model_state_dict'])
        model_fine.load_state_dict(ckpt['model_state_dict'])
    else:
        model_coarse.load_state_dict(ckpt)
        model_fine.load_state_dict(ckpt)

    model_coarse.eval()
    model_fine.eval()

    os.makedirs(args.images_path, exist_ok=True)

    psnrs = []
    chunk = 1024

    with torch.no_grad():
        for img_idx in tqdm(range(len(poses)), desc="Rendering test images"):
            pose   = torch.from_numpy(poses[img_idx]).float().to(device)
            rays_o, rays_d = get_rays(H, W, F, pose)
            rays_o = rays_o.reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)

            rgb_chunks = []
            for i in range(0, rays_o.shape[0], chunk):
                _, rgb_fine = render(
                    model_coarse, model_fine,
                    rays_o[i:i+chunk], rays_d[i:i+chunk],
                    args, perturb=False,
                )
                rgb_chunks.append(rgb_fine)

            rgb    = torch.cat(rgb_chunks, dim=0).reshape(H, W, 3)
            rgb_np = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            imageio.imwrite(os.path.join(args.images_path, f"render_{img_idx:03d}.png"), rgb_np)

            gt_rgb = images[img_idx, :, :, :3]
            mse    = np.mean((rgb.cpu().numpy() - gt_rgb) ** 2)
            psnr   = -10.0 * np.log10(mse + 1e-10)
            psnrs.append(psnr)
            tqdm.write(f"  img {img_idx:03d}  PSNR = {psnr:.2f} dB")

    print(f"\nMean PSNR over {len(psnrs)} test images: {np.mean(psnrs):.2f} dB")


def main(args):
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
    parser.add_argument('--data_path',        default="./Phase2/Data/lego/",             help="dataset path")
    parser.add_argument('--mode',             default='train',                            help="train/test/val")
    parser.add_argument('--lrate',            default=5e-4,   type=float,                help="initial learning rate")
    parser.add_argument('--n_pos_freq',       default=10,     type=int,                  help="positional encoding frequencies for position (L=10)")
    parser.add_argument('--n_dirc_freq',      default=4,      type=int,                  help="positional encoding frequencies for direction (L=4)")
    parser.add_argument('--n_rays_batch',     default=32*32*4, type=int,                 help="rays per batch (paper: 4096)")
    parser.add_argument('--n_coarse',         default=64,     type=int,                  help="coarse samples per ray (paper: Nc=64)")
    parser.add_argument('--n_fine',           default=128,    type=int,                  help="fine samples per ray (paper: Nf=128)")
    parser.add_argument('--noise_std',        default=1.0,    type=float,                help="sigma noise std during training (0 = disabled)")
    parser.add_argument('--near',             default=2.0,    type=float,                help="near bound")
    parser.add_argument('--far',              default=6.0,    type=float,                help="far bound")
    parser.add_argument('--max_iters',        default=100000, type=int,                  help="training iterations (paper: 100-300k)")
    parser.add_argument('--logs_path',        default="./logs/",                         help="tensorboard logs path")
    parser.add_argument('--checkpoint_path',  default="./Phase2/checkpoints/model.ckpt",     help="checkpoint to load for test")
    parser.add_argument('--resume',           default="",                                      help="path to checkpoint to resume training from")
    parser.add_argument('--load_checkpoint',  default=True,   type=bool,                 help="load checkpoint")
    parser.add_argument('--save_ckpt_iter',   default=1000,   type=int,                  help="checkpoint save interval")
    parser.add_argument('--images_path',      default="./Phase2/rendered_output/",       help="rendered image output folder")
    parser.add_argument('--save_dir',         default="./Phase2/checkpoints/",           help="checkpoint save folder")
    return parser


if __name__ == "__main__":
    parser = configParser()
    args   = parser.parse_args()
    main(args)
