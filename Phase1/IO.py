import cv2
import numpy as np
import matplotlib.pyplot as plt


class Match:
    def __init__(self, src_point, dst_point, id):
        self.src_point = src_point
        self.dst_point= dst_point
        self.id = id

    def __repr__(self):
        return f'(ID {self.id}: {self.src_point[0]:.3f}, {self.src_point[1]:.3f})-->({self.dst_point[0]:.3f}, {self.dst_point[1]:.3f})'

def read_matching(matchfile, num_images):
    matches = [[] for _ in range(num_images)]
    with open(matchfile) as f:
        lines = f.readlines()
        nfeatures = int(lines[0][11:])
        id = 0
        for l in lines[1:]:
            fields = l.split(' ')
            nmatches = np.int32(fields[0])-1
            src_point = np.float32((fields[4], fields[5]))
            i = 0
            while i < 3*nmatches:
                dst = np.int32(fields[6+i])-1
                dst_point = np.float32((fields[7+i], fields[8+i]))
                m = Match(src_point, dst_point, id)
                matches[dst].append(m)
                i += 3
            id += 1
    return matches

def read_K(calibration_file):
    K = []
    with open(calibration_file) as f:
        for l in f.readlines():
            K.append(l.split(' '))

    return np.float32(K)


def draw_matches_internal(out, pts, xshift, color):
        for p in pts:
            (x1, y1), (x2, y2) = np.int32((p.src_point, p.dst_point))
            x2_shifted = x2 + xshift

            cv2.circle(out, (x1, y1), 4, (0,0,255), -1)
            cv2.circle(out, (x2_shifted, y2), 4, (0,0,255), -1)
            cv2.line(out, (x1, y1), (x2_shifted, y2), color, 1)
        return out

def draw_matches(img1, img2, pts, outliers=None, color=(0,255,0), outlier_color=(0, 0, 255)):
    h = max(img1.shape[0], img2.shape[0])
    w = img1.shape[1] + img2.shape[1]
    out = np.zeros((h, w, 3), dtype=np.uint8)

    out[:img1.shape[0], :img1.shape[1]] = img1
    out[:img2.shape[0], img1.shape[1]:] = img2
    
    out = draw_matches_internal(out, pts, img1.shape[1], color)

    if outliers:
        out = draw_matches_internal(out, outliers, img1.shape[1], outlier_color)

    return out

def plot_3d(pts, filename='proj.png'):
    # colors = ['red', 'green', 'blue', 'magenta']
    plt.figure(figsize=(7, 7))
    plt.xlabel('x')
    plt.ylabel('z')
    plt.axis('equal')
    plt.title(filename[:-4])

    # for p, c in zip(pts, colors):
        # x = p[:, 0]
        # z = p[:, 2]

        # plt.scatter(x, z, color=c, s=1)
    x = pts[:, 0]
    z = pts[:, 2]

    plt.scatter(x, z, s=1)

    plt.savefig(filename)
    # plt.show()

def plot_3d_all(pts, filename='proj_all.png'):
    colors = ['red', 'green', 'blue', 'magenta']
    plt.figure(figsize=(7, 7))
    plt.xlabel('x')
    plt.ylabel('z')
    plt.axis('equal')
    plt.title(filename[:-4])

    for p, c in zip(pts, colors):
        x = p[:, 0]
        z = p[:, 2]

        plt.scatter(x, z, color=c, s=1)
    plt.savefig(filename)
    # plt.show()

def draw_reproj(out, pts, reproj):
    for p, r in zip(pts, reproj):
        p = np.int32(p)
        r = np.int32(r)
        cv2.circle(out, p, 2, (0, 255 ,0), -1)
        cv2.circle(out, r, 2, (0,0,255), -1)
    return out