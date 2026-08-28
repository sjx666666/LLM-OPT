import copy
import numpy as np
from cvxopt import matrix, solvers
import math
import random
import time


np.random.seed(888)

class User:
    def __init__(self, tid, tdecode_order=-1, tp_max=1., tg=0.5, tw=1, td=1):
        self.id = tid  # 编号
        self.decode_order = tdecode_order  # 解码顺序
        self.p_max = tp_max  # 最大的发射功率
        self.g_hat = tg  # 上行平均信道增益，在每个帧都要乘以一个服从瑞利分布的随机数
        self.w_hat = tw
        self.g = tg  #  实际用于优化的信道增益（当前直接等于 g_hat）
        self.w = tw  # 吞吐量权重（在目标函数中作为权重使用）
        self.d = td  # 到基站的距离

def sort_by_decode_order(users=[], decode_order=None, need_order=False):
    # 根据给定的解码顺序 decode_order 对用户列表进行重排。
    # 若 decode_order 为空，则随机打乱用户顺序。
    if decode_order is None:
        decode_order = list(range(len(users)))
        random.shuffle(decode_order)
    users_order = [users[i] for i in decode_order]
    if need_order:
        return users_order, decode_order
    return users_order


def duibi_g_order_asc(users=[], alpha=None, noise=3.981e-15):
    # 按照信道增益 g 从大到小对用户排序（强信道用户排在前面）。
    # 后续在吞吐量和优化中会对 users[::-1] 进行遍历，
    # 对应 NOMA/SIC 中“弱用户先解码，强用户后解码”的顺序。
    a = [(i, tuser.g) for i, tuser in enumerate(users)]
    a = sorted(a, key=lambda ta: -ta[1])
    decode_order = [i for i, _ in a]
    users_order = sort_by_decode_order(users=users, decode_order=decode_order)
    return users_order


def generate_topology(user_number=10, d_min=20, d_max=100, w_min=1,
                      w_max=32, max_num=0):
    # 生成一个简单的上行拓扑：
    # - 用户距离在 [d_min, d_max] 之间线性分布
    # - 根据信道模型计算大尺度信道增益 g
    # - 为每个用户随机分配一个吞吐量权重 w ∈ {1,2,4,8,16,32}
    # - 为每个用户分配最大功率 p_max（当前固定为 1）
    # - 如果 max_num > user_number，则补充若干“空用户”（功率、增益、权重为 0）
    d = [(td + 1) * (d_max - d_min) / (user_number) + d_min for td in range(user_number)]
    # 简单路径损耗模型：g ∝ (1/d)^2.8
    g = [4.11 * (3e8 / (4 * math.pi * 915e6 * td)) ** 2.8 for td in d]
    w = np.ones(user_number)
    w_possible = [1, 2, 4, 8, 16, 32]
    # 随机选择权重
    w_index = np.random.randint(0, len(w_possible), size=user_number)
    w = [w_possible[index] for index in w_index]
    # 最大功率集合（当前只有 1）
    p_max_possible = [1]
    p_max_index = np.random.randint(0, len(p_max_possible), size=user_number)
    p_max = [p_max_possible[index] for index in p_max_index]
    users = []
    # 构造真实用户
    for i in range(user_number):
        users.append(User(tid=i, tp_max=p_max[i], tg=g[i], tw=w[i], td=d[i]))
    # 如有需要，补充空用户（占位）
    for i in range(user_number, max_num):
        users.append(User(tid=i, tp_max=0, tg=0, tw=0, td=0))
    return users


def _get_optimal_p_alpha_1(users=[], alpha=None, noise=3.981e-15):
    # 使用 cvxopt 的 cp 接口求解功率分配问题：
    # - 决策变量维度：2 * user_number
    #   * 前 user_number 个变量：x_p[i] = ln(p_i)，即用户 i 的对数功率
    #   * 后 user_number 个变量：x_y[i]，为辅助变量（与干扰/噪声的指数形式相关）
    # - 目标：在 cp 框架下最小化一个凸函数 f[0]，
    #   该函数通过对 log(log2(1+SINR)) 的变换/近似来实现通信意义上的
    #   “最大化加权 ln(log2(1+SINR))”。
    # - 约束：
    #   * x_p[i] <= ln(p_max[i])  （每个用户的最大功率约束）
    #   * x_y[i] <= 100           （辅助变量的宽松上界）
    user_number = len(users)
    # 预先缓存常量和索引，减少循环中的开销
    ln2 = math.log(2.0)
    noise_val = noise
    # 反向用户列表，用于与原逻辑保持一致
    users_rev = users[::-1]
    # 预先提取 g 和 w，减少属性访问
    g_list = [u.g for u in users_rev]
    w_list = [u.w for u in users_rev]

    def F(x=None, z=None):
        m = user_number
        n = user_number * 2
        if x is None:
            # 初始点：所有变量设为 0
            x0 = np.zeros(n, dtype=float)
            return m, matrix(x0)

        # 将 x 转为 NumPy 数组以便快速运算
        x_np = np.array(x, dtype=float).reshape(-1)
        # 对所有变量取指数，后续频繁使用
        e_x = np.exp(x_np)

        # f_np[0] 是目标函数值，其余 f_np[1..m] 是非线性约束项
        f_np = np.zeros(m + 1, dtype=float)
        # df_np[k][j] = ∂f_k / ∂x_j
        df_np = np.zeros((m + 1, n), dtype=float)
        # Hessian 初始化（仅在需要时使用）
        if z is not None:
            h_np = np.zeros((n, n), dtype=float)

        tnoise = noise_val

        # 逆序遍历用户，对应 SIC 解码顺序（弱用户先解码）
        # 在 users_rev 中，第 i 个元素对应原来的 users[-i-1]
        for i in range(user_number):
            # 当前用户在 users_rev 中的索引 i，对应原 users 中的索引 -i-1
            # 变量索引：txi 为 ln(p)，tyi 为辅助变量
            txi = user_number - 1 - i          # 等价于 -i-1
            tyi = txi + user_number            # 对应后半部分变量
            ti = user_number - i               # f_np 中的索引（等价于 -i-1）

            tuser_g = g_list[i]
            tuser_w = w_list[i]

            # 目标函数中包含 -x[txi] 项
            f_np[0] -= x_np[txi]
            df_np[0, txi] -= 1.0

            # tsignal: 当前用户的“信号功率”项（与辅助变量指数相关）
            tsignal = tuser_g * e_x[tyi]

            # a = exp( ln(p_i)/w_i )
            a = math.exp(x_np[txi] / tuser_w)
            # b = 2^a = exp(a * ln 2)
            b = math.exp(a * ln2)
            # c = 2^a - 1
            c = b - 1.0

            # f_np[ti] 对应当前用户的非线性约束项：
            # log(tnoise / tsignal) + log(c)
            f_np[ti] += math.log(tnoise / tsignal) + math.log(c)

            # 对辅助变量 x_y 的导数：-1（来自 log(tsignal)）
            df_np[ti, tyi] -= 1.0

            # 对所有“之前”用户的辅助变量的导数（干扰项）
            # 在原代码中，这里使用负索引遍历；我们用等价的正索引实现
            if i > 0:
                # tyj 从最后一个辅助变量索引 (2*user_number-1) 递减到 tyi+1
                for tyj in range(2 * user_number - 1, tyi, -1):
                    # 对应的用户索引（在 users 中）为 tyj - user_number
                    idx_user = tyj - user_number
                    g_j = users[idx_user].g
                    contrib = e_x[tyj] * g_j / tnoise
                    df_np[ti, tyj] += contrib
                    if z is None:
                        continue
                    z_ti = z[ti]
                    if z_ti == 0:
                        continue
                    # Hessian 中干扰项的二阶导数
                    for tyk in range(2 * user_number - 1, tyi, -1):
                        idx_user_k = tyk - user_number
                        g_k = users[idx_user_k].g
                        val = -z_ti * e_x[tyj] * g_j / tnoise * e_x[tyk] * g_k / tnoise
                        h_np[tyj, tyk] += val
                        if tyj == tyk:
                            h_np[tyj, tyk] += z_ti * e_x[tyj] * g_j / tnoise

            # 对 ln(p) 变量的导数，来自 log(c) 部分
            df_np[ti, txi] += ln2 / tuser_w * a * b / c

            # 累加噪声+信号，用于下一个用户（SIC 中后解码用户的干扰更少）
            tnoise += tsignal

            if z is None:
                continue

            z_ti = z[ti]
            if z_ti == 0:
                continue
            # 对 ln(p) 的二阶导数（Hessian 对角线）
            # h_np[txi][txi] += z[ti] * math.log(2) / tuser.w ** 2 * a * b * (b - math.log(2) * a - 1) / c ** 2
            h_np[txi, txi] += (
                z_ti
                * ln2
                / (tuser_w ** 2)
                * a
                * b
                * (b - ln2 * a - 1.0)
                / (c ** 2)
            )

        f = matrix(f_np)
        df = matrix(df_np)
        if z is None:
            return f, df
        h = matrix(h_np)
        return f, df, h

    # 线性约束 Gx <= h
    # 这里 G 为 2*user_number 维的单位矩阵，对每个变量给出一个上界
    tG_np = np.zeros((2 * user_number, 2 * user_number), dtype=float)
    th_np = np.zeros((2 * user_number, 1), dtype=float)
    for i, tuser in enumerate(users):
        # 对 ln(p_i) 的上界：ln(p_max)
        tG_np[i, i] = 1.0
        th_np[i, 0] = math.log(tuser.p_max)
        # 对辅助变量 x_y[i] 的上界：100（非常宽松的数值上界）
        tG_np[i + user_number, i + user_number] = 1.0
        th_np[i + user_number, 0] = 100.0
    tG = matrix(tG_np)
    th = matrix(th_np)
    # 配置求解器精度与输出
    solvers.options['show_progress'] = False
    solvers.options['refinement'] = 2  # default 1
    solvers.options['abstol'] = 1e-6  # defau 1e-7
    solvers.options['reltol'] = 1e-5  # default 1e-6
    solvers.options['feastol'] = 1e-6  # default 1e-7
    # 调用 cp 求解器：在 cp 框架下是“最小化” f[0]
    y_x = solvers.cp(F, tG, th)['x']
    # 取前 user_number 个变量的指数，得到最优功率 p_i = exp(ln(p_i))
    e_y = [math.exp(ty) for ty in y_x[:user_number]]
    return e_y


def _get_sum_weighted_ln_throughput(users=[], p=None, noise=3.981e-15, need_user_throughput_list=False):
    # 根据给定的功率向量 p 计算：
    # sum_i w_i * ln( log2(1 + SINR_i) )
    # 其中 SINR_i 按照 NOMA/SIC 的顺序计算：
    # - 逆序遍历 users[::-1]，即弱用户先解码，强用户后解码
    # - tnoise 初始为噪声功率，随后逐步累加已解码用户的信号功率
    tnoise = noise
    sum_weighted_ln_throughput = 0.0
    user_throughput_list = []
    for i, tuser in enumerate(users[::-1]):
        tindex = -i - 1
        # 当前用户的加权 ln(log2(1+SINR))，作为效用函数的一部分
        val = tuser.w * math.log(math.log2(1.0 + tuser.g * p[tindex] / tnoise))
        user_throughput_list.append(val)
        sum_weighted_ln_throughput += val
        # 将当前用户的信号功率加入“噪声+干扰”中，供后续用户使用（SIC）
        tnoise += tuser.g * p[tindex]
    if need_user_throughput_list:
        return user_throughput_list
    return sum_weighted_ln_throughput


if __name__ == "__main__":
    # 生成拓扑：10 个用户
    users = generate_topology(user_number=10)
    # 按信道增益从大到小排序（强用户在前）
    users = duibi_g_order_asc(users)

    start_time = time.time()
    # 求解最优功率分配（在 cp 中是最小化一个凸目标，对应通信意义上的最大化效用）
    optimal_p = _get_optimal_p_alpha_1(users)
    end_time = time.time()
    # 计算对应的加权 ln(log2(1+SINR)) 总和
    weighted_sum_rate = _get_sum_weighted_ln_throughput(users, optimal_p)
    print("weighted_sum_rate:" + str(weighted_sum_rate))
    print("time_cost:" + str(end_time - start_time))
    print("optimal_powers" + str(optimal_p))