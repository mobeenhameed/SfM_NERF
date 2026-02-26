import os
import glob
import numpy as np
import cv2
from IO import read_matching, draw_matches, read_K
from GetInlierRANSAC import ransac
from EstimateFundementalMatrix import estimate_F
from EssentialMatrixFromFundamentalMatrix import estimate_E
from ExtractCameraPose import extract_camera_pose
            
def main():
    data_dir  = 'Phase1/Data/'
    image_paths = sorted(glob.glob(os.path.join(data_dir, '*.png')), key = lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    file_paths = sorted(glob.glob(os.path.join(data_dir, 'matching*.txt')), key = lambda p: int(os.path.splitext(os.path.basename(p))[0].replace('matching', '')))
    num_images = len(image_paths)

    matches = [[[] for _ in range(num_images)] for _ in range(num_images)]

    for i in range(num_images-1):
        matches_i = read_matching(file_paths[i], num_images)
        matches[i] = matches_i

    # TESTING ------------------------------------------------------------------
    m = matches[0][1]
    p = ransac(m, e=0.2)
    o = list(set(m) - set(p))

    F = estimate_F(matches[0][1])
    print('F:\n', F)

    K = read_K(os.path.join(data_dir, 'calibration.txt'))
    print('K:\n', K)

    E = estimate_E(F, K)
    print('E:\n', E)

    centers, rotations =  extract_camera_pose(E)
    print('Centers:\n', centers, 'Rotations:\n', rotations)

    img1 = cv2.imread(image_paths[0])
    img2 = cv2.imread(image_paths[1])

    cv2.imwrite('matches.png', draw_matches(img1, img2, m))
    cv2.imwrite('ransac.png', draw_matches(img1, img2, p, outliers=o))
    

if __name__ == '__main__':
    main()