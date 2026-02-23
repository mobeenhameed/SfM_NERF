import os
import glob
import numpy as np
import cv2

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

import cv2
import numpy as np

def draw_matches(img1, pts1, img2, pts2, color=(0,255,0)):
    pts1 = np.int32(pts1)
    pts2 = np.int32(pts2)

    h = max(img1.shape[0], img2.shape[0])
    w = img1.shape[1] + img2.shape[1]
    out = np.zeros((h, w, 3), dtype=np.uint8)

    out[:img1.shape[0], :img1.shape[1]] = img1
    out[:img2.shape[0], img1.shape[1]:] = img2

    for (x1, y1), (x2, y2) in zip(pts1, pts2):
        x2_shifted = x2 + img1.shape[1]

        cv2.circle(out, (x1, y1), 4, (0,0,255), -1)
        cv2.circle(out, (x2_shifted, y2), 4, (0,0,255), -1)
        cv2.line(out, (x1, y1), (x2_shifted, y2), color, 1)

    return out
            
def main():
    data_dir  = 'Phase1/Data/'
    image_paths = sorted(glob.glob(os.path.join(data_dir, '*.png')), key = lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    file_paths = sorted(glob.glob(os.path.join(data_dir, 'matching*.txt')), key = lambda p: int(os.path.splitext(os.path.basename(p))[0].replace('matching', '')))
    num_images = len(image_paths)

    matches = [[[] for _ in range(num_images)] for _ in range(num_images)]

    for i in range(num_images-1):
        matches_i = read_matching(file_paths[i], num_images)
        matches[i] = matches_i

    img1 = cv2.imread(image_paths[0])
    img2 = cv2.imread(image_paths[1])

    pts1 = []
    pts2 = []
    for m in matches[0][1]:
        pts1.append(m.src_point)
        pts2.append(m.dst_point)
    
    out = draw_matches(img1, pts1, img2, pts2)
    cv2.imwrite('out.png', out)
    

if __name__ == '__main__':
    main()