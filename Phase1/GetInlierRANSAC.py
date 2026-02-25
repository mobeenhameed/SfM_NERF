import numpy as np

from EstimateFundementalMatrix import estimate_F


def ransac(matches, m=100, e=0.1):
    s_in = []
    n = 0

    for _ in range(m):
        corr = np.array(matches)[np.random.choice(len(matches), 8, replace=False)]
        F = estimate_F(corr)
        s = []
        for j in matches:
            if np.abs(np.append(j.src_point, 1).T @ F @ np.append(j.dst_point, 1)) < e:
                s.append(j)
        if n < len(s):
            n = len(s)
            s_in = s
    
    return s_in