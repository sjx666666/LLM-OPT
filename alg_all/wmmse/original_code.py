import numpy as np
import math
import time
import scipy.io as sio
import warnings

warnings.filterwarnings("ignore")


# Functions for objective (sum-rate) calculation
def obj_IA_sum_rate(H, p, var_noise, K):
    y = 0.0
    for i in range(K):
        s = var_noise
        for j in range(K):
            if j != i:
                s = s + H[i, j] ** 2 * p[j]
        y = y + math.log2(1 + H[i, i] ** 2 * p[i] / s)
    return y


# Functions for WMMSE algorithm
def WMMSE_sum_rate(p_int, H, Pmax, var_noise):
    K = np.size(p_int)
    vnew = 0
    b = np.sqrt(p_int)
    f = np.zeros(K)
    w = np.zeros(K)
    for i in range(K):
        f[i] = H[i, i] * b[i] / (np.square(H[i, :]) @ np.square(b) + var_noise)
        w[i] = 1 / (1 - f[i] * b[i] * H[i, i])
        vnew = vnew + math.log2(w[i])

    VV = np.zeros(100)
    for iter in range(100):
        vold = vnew
        for i in range(K):
            btmp = w[i] * f[i] * H[i, i] / sum(w * np.square(f) * np.square(H[:, i]))
            b[i] = min(btmp, np.sqrt(Pmax)) + max(btmp, 0) - btmp

        vnew = 0
        for i in range(K):
            f[i] = H[i, i] * b[i] / ((np.square(H[i, :])) @ (np.square(b)) + var_noise)
            w[i] = 1 / (1 - f[i] * b[i] * H[i, i])
            vnew = vnew + math.log2(w[i])

        VV[iter] = vnew
        if vnew - vold <= 1e-3:
            break

    p_opt = np.square(b)
    return p_opt


# Functions for performance evaluation
def perf_eval(H, Py_p, K, var_noise=1):
    num_sample = H.shape[2]
    pyrate = np.zeros(num_sample)
    for i in range(num_sample):
        pyrate[i] = obj_IA_sum_rate(H[:, :, i], Py_p[:, i], var_noise, K)
    print("Sum-rate: WMMSE: %0.5f" % (sum(pyrate) / num_sample))
    return 0


# Functions for data generation, Gaussian IC case
def generate_Gaussian(K, num_H, seed=2017, Pmax=1, Pmin=0):
    # print('Generate Data ... (seed = %d)' % seed)
    np.random.seed(seed)
    Pini = Pmax * np.ones(K)
    var_noise = 1
    X = np.zeros((K**2, num_H))
    Y = np.zeros((K, num_H))
    for loop in range(num_H):
        CH = 1 / np.sqrt(2) * (np.random.randn(K, K) + 1j * np.random.randn(K, K))
        H = abs(CH)
        X[:, loop] = np.reshape(H, (K**2,), order="F")
        H = np.reshape(X[:, loop], (K, K), order="F")
        Y[:, loop] = WMMSE_sum_rate(Pini, H, Pmax, var_noise)
    # print("wmmse time: %0.2f s" % total_time)
    return X, Y


if __name__ == "__main__":

    for K in [10, 20, 30]:
        # Problem Setup, K: number of users.
        print("Gaussian IC Case: K=%d" % K)
        
        start_time=time.perf_counter()
        # Generate Testing Data
        num_test = 100  # number of testing samples
        X, Y = generate_Gaussian(K, num_test, seed=101)

        # Evaluate Performance of DNN and WMMSE
        H = np.reshape(X, (K, K, X.shape[1]), order="F")
        perf_eval(H, Y, K)
        
        wmmsetime =time.perf_counter()-start_time
        print("wmmse time: %0.6f s" % (wmmsetime))
