import math
import random
import time

import numpy as np
import numba
from cvxopt import matrix, solvers


np.random.seed(888)


class User:
    def __init__(
        self,
        tid,
        tdecode_order=-1,
        tp_max=1.0,
        tg=0.5,
        tw=1,
        td=1,
    ):
        self.id = tid
        self.decode_order = tdecode_order
        self.p_max = tp_max
        self.g_hat = tg
        self.w_hat = tw
        self.g = tg
        self.w = tw
        self.d = td


def sort_by_decode_order(users=None, decode_order=None, need_order=False):
    if users is None:
        users = []

    if decode_order is None:
        decode_order = list(range(len(users)))
        random.shuffle(decode_order)

    users_order = [users[i] for i in decode_order]

    if need_order:
        return users_order, decode_order

    return users_order


def duibi_g_order_asc(users=None, alpha=None, noise=3.981e-15):
    if users is None:
        users = []

    # 保持原始代码行为：按照 g 从大到小排序
    user_info = [
        (i, user.g)
        for i, user in enumerate(users)
    ]

    user_info = sorted(
        user_info,
        key=lambda item: -item[1],
    )

    decode_order = [
        i
        for i, _ in user_info
    ]

    return sort_by_decode_order(
        users=users,
        decode_order=decode_order,
    )


def generate_topology(
    user_number=10,
    d_min=20,
    d_max=100,
    w_min=1,
    w_max=32,
    max_num=0,
):
    d = [
        (td + 1) * (d_max - d_min) / user_number + d_min
        for td in range(user_number)
    ]

    g = [
        4.11 * (
            3e8 / (4 * math.pi * 915e6 * td)
        ) ** 2.8
        for td in d
    ]

    w_possible = [1, 2, 4, 8, 16, 32]
    w_index = np.random.randint(
        0,
        len(w_possible),
        size=user_number,
    )

    w = [
        w_possible[index]
        for index in w_index
    ]

    p_max_possible = [1]
    p_max_index = np.random.randint(
        0,
        len(p_max_possible),
        size=user_number,
    )

    p_max = [
        p_max_possible[index]
        for index in p_max_index
    ]

    users = []

    for i in range(user_number):
        users.append(
            User(
                tid=i,
                tp_max=p_max[i],
                tg=g[i],
                tw=w[i],
                td=d[i],
            )
        )

    for i in range(user_number, max_num):
        users.append(
            User(
                tid=i,
                tp_max=0,
                tg=0,
                tw=0,
                td=0,
            )
        )

    return users


# ============================================================
# Numba 加速的数值计算核心
# 不使用 fastmath，尽量保持与原始 NumPy 计算结果一致
# ============================================================

@numba.njit(cache=True)
def calc_f_df(x, g, w, noise, n):
    """
    计算目标函数值和梯度。
    不计算 Hessian。
    """
    m = n
    e_x = np.exp(x)

    f = np.zeros(
        m + 1,
        dtype=np.float64,
    )

    df = np.zeros(
        (m + 1, 2 * n),
        dtype=np.float64,
    )

    tnoise = noise

    for idx in range(n - 1, -1, -1):
        ti = idx - n
        txi = idx - n
        tyi = idx - 2 * n

        f[0] -= x[txi]
        df[0, txi] -= 1.0

        tsignal = g[idx] * e_x[tyi]

        a = np.exp(x[txi] / w[idx])
        b = 2.0 ** a
        c = b - 1.0

        f[ti] += (
            np.log(tnoise / tsignal)
            + np.log(c)
        )

        df[ti, tyi] -= 1.0

        for tyj in range(-n - 1, tyi, -1):
            df[ti, tyj] += (
                e_x[tyj]
                * g[tyj + n]
                / tnoise
            )

        df[ti, txi] += (
            np.log(2.0)
            / w[idx]
            * a
            * b
            / c
        )

        tnoise += tsignal

    return f, df


@numba.njit(cache=True)
def calc_f_df_h(x, g, w, noise, n, z):
    """
    计算目标函数值、梯度和 Hessian。
    """
    m = n
    e_x = np.exp(x)

    f = np.zeros(
        m + 1,
        dtype=np.float64,
    )

    df = np.zeros(
        (m + 1, 2 * n),
        dtype=np.float64,
    )

    h = np.zeros(
        (2 * n, 2 * n),
        dtype=np.float64,
    )

    tnoise = noise

    for idx in range(n - 1, -1, -1):
        ti = idx - n
        txi = idx - n
        tyi = idx - 2 * n

        f[0] -= x[txi]
        df[0, txi] -= 1.0

        tsignal = g[idx] * e_x[tyi]

        a = np.exp(x[txi] / w[idx])
        b = 2.0 ** a
        c = b - 1.0

        f[ti] += (
            np.log(tnoise / tsignal)
            + np.log(c)
        )

        df[ti, tyi] -= 1.0

        for tyj in range(-n - 1, tyi, -1):
            df[ti, tyj] += (
                e_x[tyj]
                * g[tyj + n]
                / tnoise
            )

            for tyk in range(-n - 1, tyi, -1):
                h[tyj, tyk] -= (
                    z[ti]
                    * e_x[tyj]
                    * g[tyj + n]
                    / tnoise
                    * e_x[tyk]
                    * g[tyk + n]
                    / tnoise
                )

                if tyj == tyk:
                    h[tyj, tyk] += (
                        z[ti]
                        * e_x[tyj]
                        * g[tyj + n]
                        / tnoise
                    )

        df[ti, txi] += (
            np.log(2.0)
            / w[idx]
            * a
            * b
            / c
        )

        h[txi, txi] += (
            z[ti]
            * (
                np.log(2.0)
                / (w[idx] ** 2)
            )
            * a
            * b
            * (
                b
                - np.log(2.0) * a
                - 1.0
            )
            / (c * c)
        )

        tnoise += tsignal

    return f, df, h


@numba.njit(cache=True)
def calc_weighted_sum_rate(g, p, w, noise, n):
    """
    计算加权和速率，使用自然对数。
    """
    tnoise = noise
    result = 0.0

    for idx in range(n - 1, -1, -1):
        signal = g[idx] * p[idx]

        result += (
            w[idx]
            * np.log(
                np.log2(
                    1.0 + signal / tnoise
                )
            )
        )

        tnoise += signal

    return result


@numba.njit(cache=True)
def calc_user_throughput_list(g, p, w, noise, n):
    """
    计算每个用户的加权吞吐量。
    输出顺序与原始 Python 循环一致：
    idx = n-1, ..., 0
    """
    tnoise = noise

    result = np.empty(
        n,
        dtype=np.float64,
    )

    output_index = 0

    for idx in range(n - 1, -1, -1):
        signal = g[idx] * p[idx]

        result[output_index] = (
            w[idx]
            * np.log(
                np.log2(
                    1.0 + signal / tnoise
                )
            )
        )

        tnoise += signal
        output_index += 1

    return result


# ============================================================
# CVXOPT 优化部分
# CVXOPT 本身不能放进 Numba，因此保留 Python 包装器。
# 目标函数、梯度和 Hessian 的数值计算由 Numba 完成。
# ============================================================

def _get_optimal_p_alpha_1(
    users=None,
    alpha=None,
    noise=3.981e-15,
):
    if users is None:
        users = []

    user_number = len(users)

    g_arr = np.asarray(
        [user.g for user in users],
        dtype=np.float64,
    )

    w_arr = np.asarray(
        [user.w for user in users],
        dtype=np.float64,
    )

    n = user_number

    def F(x=None, z=None):
        m = user_number

        if x is None:
            x0 = np.zeros(
                2 * n,
                dtype=np.float64,
            )
            return m, matrix(x0)

        x_np = np.asarray(
            x,
            dtype=np.float64,
        ).reshape(-1)

        if z is None:
            f, df = calc_f_df(
                x_np,
                g_arr,
                w_arr,
                noise,
                n,
            )

            return matrix(f), matrix(df)

        z_np = np.asarray(
            z,
            dtype=np.float64,
        ).reshape(-1)

        f, df, h = calc_f_df_h(
            x_np,
            g_arr,
            w_arr,
            noise,
            n,
            z_np,
        )

        return (
            matrix(f),
            matrix(df),
            matrix(h),
        )

    tG_np = np.zeros(
        (2 * n, 2 * n),
        dtype=np.float64,
    )

    th_np = np.zeros(
        (2 * n, 1),
        dtype=np.float64,
    )

    for i, user in enumerate(users):
        # p_i <= p_max_i，变量使用 log(p_i)
        tG_np[i, i] = 1.0
        th_np[i, 0] = math.log(user.p_max)

        # y_i <= 100
        tG_np[i + n, i + n] = 1.0
        th_np[i + n, 0] = 100.0

    solvers.options["show_progress"] = False
    solvers.options["refinement"] = 2
    solvers.options["abstol"] = 1e-6
    solvers.options["reltol"] = 1e-5
    solvers.options["feastol"] = 1e-6

    solution = solvers.cp(
        F,
        matrix(tG_np),
        matrix(th_np),
    )

    y_x = solution["x"]

    optimal_p = [
        math.exp(float(y_x[i]))
        for i in range(n)
    ]

    return optimal_p


def _get_sum_weighted_ln_throughput(
    users=None,
    p=None,
    noise=3.981e-15,
    need_user_throughput_list=False,
):
    if users is None:
        users = []

    n = len(users)

    g_arr = np.asarray(
        [user.g for user in users],
        dtype=np.float64,
    )

    w_arr = np.asarray(
        [user.w for user in users],
        dtype=np.float64,
    )

    p_arr = np.asarray(
        p,
        dtype=np.float64,
    )

    if need_user_throughput_list:
        result = calc_user_throughput_list(
            g_arr,
            p_arr,
            w_arr,
            noise,
            n,
        )

        return result.tolist()

    return float(
        calc_weighted_sum_rate(
            g_arr,
            p_arr,
            w_arr,
            noise,
            n,
        )
    )


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    users = generate_topology(
        user_number=30
    )

    users = duibi_g_order_asc(users)

    time_all = []
    optimal_p = None
    weighted_sum_rate = None

    for _ in range(10):
        start_time = time.time()

        optimal_p = _get_optimal_p_alpha_1(
            users
        )

        weighted_sum_rate = (
            _get_sum_weighted_ln_throughput(
                users,
                optimal_p,
            )
        )

        end_time = time.time()
        time_all.append(end_time - start_time)

    print(
        "weighted_sum_rate:"
        + str(weighted_sum_rate)
    )

    print(
        "time_cost:"
        + str(sum(time_all) / len(time_all))
    )

    print(time_all)