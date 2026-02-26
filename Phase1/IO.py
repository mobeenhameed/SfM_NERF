import cv2
import numpy as np


class Match:
    def __init__(self, src_point, dst_point):
        self.src_point = src_point
        self.dst_point= dst_point

    def __repr__(self):
        return f'({self.src_point[0]:.3f}, {self.src_point[1]:.3f})-->({self.dst_point[0]:.3f}, {self.dst_point[1]:.3f})'

def read_matching(matchfile, num_images):
    matches = [[] for _ in range(num_images)]
    with open(matchfile) as f:
        lines = f.readlines()
        nfeatures = int(lines[0][11:])
        for l in lines[1:]:
            fields = l.split(' ')
            nmatches = np.int32(fields[0])
            src_point = np.float32((fields[4], fields[5]))
            i = 0
            while i*3 < nmatches:
                dst = np.int32(fields[6+i])-1
                dst_point = np.float32((fields[7+i], fields[8+i]))
                m = Match(src_point, dst_point)
                matches[dst].append(m)
                i += 3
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

