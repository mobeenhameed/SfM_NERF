import os
import glob
import numpy as np
import cv2
from IO import draw_reproj, plot_3d, plot_3d_all, read_matching, draw_matches, read_K
from GetInlierRANSAC import ransac
from EstimateFundementalMatrix import estimate_F
from EssentialMatrixFromFundamentalMatrix import estimate_E
from ExtractCameraPose import extract_camera_pose
from LinearTriangulation import triangulate
from DisambiguateCameraPose import disambiguate
from NonlinearTriangulation import refine
from NonlinearPnP import NonlinearPnP
from BuildVisibilityMatrix import build_visibility_matrix
from PnPRANSAC import PnPRANSAC

def reproj(points, K, R, C):
    rep = []
    P = K @ np.hstack((R, -R @ C.reshape((3, 1))))
    for X in points:
        # print(X.shape, P.shape)
        x = P @ np.append(X, 1)
        x = x[:2]/x[2]
        rep.append(x)
    return np.array(rep)

def common(X, x1, x2):
    # print(len(X), len(x1))
    X_ret = []
    x_ret = []
    for i in range(len(x1)):
        for p in x2:
            if x1[i] == p.id:
                X_ret.append(X[i][:3])
                x_ret.append(p.src_point)
    return X_ret, x_ret
            
def main():
    data_dir  = 'Phase1/Data/'
    image_paths = sorted(glob.glob(os.path.join(data_dir, '*.png')), key = lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    file_paths = sorted(glob.glob(os.path.join(data_dir, 'matching*.txt')), key = lambda p: int(os.path.splitext(os.path.basename(p))[0].replace('matching', '')))
    num_images = len(image_paths)

    matches = [[[] for _ in range(num_images)] for _ in range(num_images)]
    images = []

    for i in range(num_images-1):
        matches[i] = read_matching(file_paths[i], num_images)
        images.append(cv2.imread(image_paths[i]))

    K = read_K(os.path.join(data_dir, 'calibration.txt'))

    for i in range(len(matches)):
        print(f'RANSAC matchfile {i}')
        for j in range(len(matches[i])):
            matches[i][j] = ransac(matches[i][j], m=5000, e=0.1, max_pct=95)
    
    F = estimate_F(matches[0][1])
    E = estimate_E(F, K)
    Cset, Rset = extract_camera_pose(E)
    Xset = []
    xset = []
    idset = []
    for i in range(4):
        world, x, ids = triangulate(matches[0][1], (np.zeros((1, 3)), np.identity(3)), (Cset[i], Rset[i]), K)
        Xset.append(world)
        xset.append(x)
        idset.append(ids)

    best_idx = disambiguate(Xset, Cset, Rset)
    C, R, X0 = Cset[best_idx], Rset[best_idx], Xset[best_idx]
    ids = idset[best_idx]
    X = refine(X0, (np.zeros((1, 3)), np.identity(3)), (C, R), matches[0][1], K)
    Cset = [C]
    Rset = [R]

    plot_3d_all(Xset)
    plot_3d(X0)
    plot_3d(np.array(X), 'proj_refined.png')

    orig = {tuple(p.src_point) for p in matches[0][1]}
    cv2.imwrite('matches_ransac.png', draw_matches(images[0], images[1], matches[0][1]))
    # cv2.imwrite('reproj.png', draw_reproj(images[0].copy(), orig, reproj(X0, K, R, C)))
    cv2.imwrite('reproj0.png', draw_reproj(images[0].copy(), orig, reproj(X, K, R, C)))

    for i in range(1, num_images):
        Xset = [X]
        print(f'register camera {i}')
        # print(i)
        Xnew, xnew = common(Xset[-1], ids, matches[i-1][i])
        # print(len(X), len(x))
        # Cnew, Rnew = linear_pnp(X, x, K)
        Cnew, Rnew = PnPRANSAC(Xnew, xnew, K)
        Cnew, Rnew = NonlinearPnP(Xnew, xnew, K, Cnew, Rnew)
        Cset.append(Cnew)
        Rset.append(Rnew)
        Xnew, xnew, ids = triangulate(matches[i-1][i], (Cset[i-1], Rset[i-1]), (Cnew, Rnew), K)
        Xnew = refine(Xnew, (Cset[i-1], Rset[i-1]), (Cnew, Rnew), matches[i-1][i], K)
        cv2.imwrite(f'reproj{i}.png', draw_reproj(images[i-1], xnew, reproj(Xnew, K, Rnew, Cnew)))
        Xset = np.append(Xset, Xnew)
        camera_indices = []
        point_indices = []

        # for pt in range(len(Xset)):

            
        # V = build_visibility_matrix()

if __name__ == '__main__':
    main()