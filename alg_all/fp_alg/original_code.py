import json
import numpy as np
import random
import scipy.io as sio
import time


def get_codebook():
    """load the codebook file"""
    mdict = sio.loadmat("D://llm-opt-code-new//alg_all//fp_alg//codebook.mat")
    code_book = mdict["W"]
    return code_book


def dB2num(dB):
    num = 10 ** (dB / 10)
    return num


class Config:
    def __init__(self):
        self.n_antennas = get_codebook().shape[0]
        self.codebook_size = get_codebook().shape[1]
        self.bs_power = 38
        self.noise_power = dB2num(-114)
        self.n_links = 19
        self.random_seed = 0
        self.total_slots = 10


def cal_throughput(H, W, noise_power):
    """calculate the average throughput, given the global CSI, noise power and beamformer of each BS"""

    M = H.shape[0]
    r_power = np.zeros((M, M))
    SINR = np.zeros(M)
    for i in range(M):
        for j in range(M):
            r_power[i, j] = np.square(abs(np.matmul(H[i, j, :], W[:, i])))

    for i in range(M):
        IN = noise_power
        for j in range(M):
            if j != i:
                IN += r_power[j, i]
        SINR[i] = r_power[i, i] / IN
    U = np.log2(1 + SINR)
    return sum(U) / M


def fp(M, K, H, W_in, p_max, noise_power):
    y, y_next = np.zeros(M, dtype=np.complex128), np.zeros(M, dtype=np.complex128)
    W_next = np.zeros((K, M), dtype=np.complex128)
    W = W_in
    gamma, gamma_next = np.zeros(M), np.zeros(M)

    sum_throughput, sum_throughput_next = 0, 0
    for i in range(M):
        gamma[i] = np.square(abs(np.matmul(H[i, i, :], W[:, i]))) / (
            np.square(np.linalg.norm(np.diag(np.matmul(H[:, i, :], W))))
            + noise_power
            - np.square(abs(np.matmul(H[i, i, :], W[:, i])))
        )
        y[i] = (
            np.sqrt(1 + gamma[i])
            * np.matmul(H[i, i, :], W[:, i])
            / (
                np.square(np.linalg.norm(np.diag(np.matmul(H[:, i, :], W))))
                + noise_power
            )
        )

    sum_throughput = cal_throughput(H, W, noise_power)
    n_iter1 = 0
    while abs(sum_throughput - sum_throughput_next) > 1e-2 and n_iter1 < 100:
        sum_throughput = sum_throughput_next
        # update y
        for i in range(M):
            y_next[i] = (
                np.sqrt(1 + gamma[i])
                * np.matmul(H[i, i, :], W[:, i])
                / (
                    np.square(np.linalg.norm(np.diag(np.matmul(H[:, i, :], W))))
                    + noise_power
                )
            )
        # update W
        for i in range(M):

            eta_min, eta_max = 0, 1e4
            f_min, f_max = 0, 100
            n_iter2 = 0
            while abs(f_max - f_min) > 1e-2 and n_iter2 < 100:
                eta = eta_min
                m = eta * np.eye(K)
                for j in range(M):
                    x = H[i, j, :].reshape(1, K)
                    m = m + np.square(np.linalg.norm(y[j])) * np.matmul(x.conj().T, x)

                W_next[:, i] = np.matmul(
                    np.linalg.inv(m),
                    np.sqrt(1 + gamma[i]) * y_next[i] * H[i, i, :].conj().T,
                )
                f_min = np.square(np.linalg.norm(W_next[:, i]))

                eta = eta_max
                m = eta * np.eye(K)
                for j in range(M):
                    x = H[i, j, :].reshape(1, K)
                    m = m + np.square(np.linalg.norm(y[j])) * np.matmul(x.conj().T, x)

                W_next[:, i] = np.matmul(
                    np.linalg.inv(m),
                    np.sqrt(1 + gamma[i]) * y_next[i] * H[i, i, :].conj().T,
                )
                f_max = np.square(np.linalg.norm(W_next[:, i]))

                eta_mid = (eta_max + eta_min) / 2
                eta = eta_mid
                m = eta * np.eye(K)
                for j in range(M):
                    x = H[i, j, :].reshape(1, K)
                    m = m + np.square(np.linalg.norm(y[j])) * np.matmul(x.conj().T, x)

                W_next[:, i] = np.matmul(
                    np.linalg.inv(m),
                    np.sqrt(1 + gamma[i]) * y_next[i] * H[i, i, :].conj().T,
                )
                f_mid = np.square(np.linalg.norm(W_next[:, i]))

                if f_mid > p_max:
                    eta_min = eta_mid
                else:
                    eta_max = eta_mid

                n_iter2 = n_iter2 + 1
        # update gamma
        for i in range(M):
            gamma_next[i] = np.square(abs(np.matmul(H[i, i, :], W_next[:, i]))) / (
                np.square(np.linalg.norm(np.diag(np.matmul(H[:, i, :], W_next))))
                + noise_power
                - np.square(abs(np.matmul(H[i, i, :], W_next[:, i])))
            )
        y = y_next
        W = W_next
        gamma = gamma_next
        sum_throughput_next = cal_throughput(H, W, noise_power)
        n_iter1 = n_iter1 + 1
    return W, sum_throughput_next


if __name__ == "__main__":
    """ideal FP algorithm for the formulated DDBC problem"""
    c = Config()
    K = c.n_antennas
    M = c.n_links
    p_max = dB2num(c.bs_power)
    codebook = get_codebook()
    noise_power = c.noise_power
    fp_output = []
    fp_time = []
    Z = np.zeros((K, M), dtype=np.complex128)
    random.seed(c.random_seed)
    np.random.seed(c.random_seed)  # control the random seed for every cycle
    for i in range(M):
        Z[:, i] = codebook[:, 0] * random.random() * np.sqrt(p_max)  # fix initialize W
    for i in [100, 101, 102, 103, 104]:
        loaded_data = sio.loadmat(
            f"D:/llm-opt-code-new/alg_all/fp_alg/test_{c.n_links}/matrix_3d_{i}.mat"
        )
        H = loaded_data["matrix_3d"]
        # fp algorithm
        start = time.time()
        W, sum_throughput = fp(M, K, H, Z, p_max, noise_power)
        end = time.time()
        fp_output.append(sum_throughput)
        fp_time.append(end - start)
    print("time:" + str(fp_time))
    print("sum_rate average:" + str(fp_output))
    print(np.mean(fp_time))
