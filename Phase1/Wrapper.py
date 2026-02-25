import os
import glob
import numpy as np
import cv2
from IO import read_matching, draw_matches 
from GetInlierRANSAC import ransac
            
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

    p = ransac(matches[0][1])
    o = list(set(matches[0][1]) - set(p))

    # F = estimate_F(matches[0][1])
    # print(np.linalg.det(F), F)

    img1 = cv2.imread(image_paths[0])
    img2 = cv2.imread(image_paths[1])
    

    cv2.imwrite('matches.png', draw_matches(img1, img2, matches[0][1]))
    cv2.imwrite('ransac.png', draw_matches(img1, img2, p, outliers=o))
    

if __name__ == '__main__':
    main()