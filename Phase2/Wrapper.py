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
    poses = torch.from_numpy(poses)
    
    rays_o, rays_d, i, j = get_rays_batch(H, W, F, poses)
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)
    i = i.reshape(-1)
    j = j.reshape(-1)

    idx = torch.randint(0, rays_o.shape[0], (args.n_rays_batch,))
    rays_o_batch = rays_o[idx]
    rays_d_batch = rays_d[idx]
    i_batch = i[idx]
    j_batch = j[idx]

    pts, z = sample_points_along_rays(rays_o_batch, rays_d_batch, 0, 1, args.n_sample)
    B, S = args.n_rays_batch, args.n_sample
    x = pts.reshape(B*S, 3)
    d = rays_d_batch[:, None, :].expand(B, S, 3).reshape(B*S, 3)
    gt = images[idx //(H*W), i_batch, j_batch]

    
    return x, d, z, gt


def render(model, rays_origin, rays_direction, args):
    """
    Input:
        model: NeRF model
        rays_origin: origins of input rays
        rays_direction: direction of input rays
    Outputs:
        rgb values of input rays
    """

def loss(groundtruth, prediction):
    loss = torch.nn.MSELoss()
    return loss(prediction, groundtruth)

def train(images, poses, camera_info, args):
    model = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lrate)

    for iter in tqdm(range(args.max_iters), desc='Iteration', position=0):
        points, directions, z, gt = generateBatch(images, poses, camera_info, args)
        pred = render(model, points, directions)
        loss_this_iteration = loss(gt, pred)
        optimizer.zero_grad()
        loss_this_iteration.backward()
        optimizer.step()

def test(images, poses, camera_info, args):
    return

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
    parser.add_argument('--lrate',default=5e-4,help="training learning rate")
    parser.add_argument('--n_pos_freq',default=10,help="number of positional encoding frequencies for position")
    parser.add_argument('--n_dirc_freq',default=4,help="number of positional encoding frequencies for viewing direction")
    parser.add_argument('--n_rays_batch',default=32*32*4,help="number of rays per batch")
    parser.add_argument('--n_sample',default=400,help="number of sample per ray")
    parser.add_argument('--max_iters',default=10000,help="number of max iterations for training")
    parser.add_argument('--logs_path',default="./logs/",help="logs path")
    parser.add_argument('--checkpoint_path',default="./Phase2/example_checkpoint/",help="checkpoints path")
    parser.add_argument('--load_checkpoint',default=True,help="whether to load checkpoint or not")
    parser.add_argument('--save_ckpt_iter',default=1000,help="num of iteration to save checkpoint")
    parser.add_argument('--images_path', default="./image/",help="folder to store images")
    return parser

if __name__ == "__main__":
    parser = configParser()
    args = parser.parse_args()
    main(args)