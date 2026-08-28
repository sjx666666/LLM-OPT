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
        self.g = tg  # 
        self.w = tw  # 吞吐量权重
        self.d = td  # 到基站的距离

def sort_by_decode_order(users=[], decode_order=None, need_order=False):
    if decode_order is None:
        decode_order = list(range(len(users)))
        random.shuffle(decode_order)
    users_order = [users[i] for i in decode_order]
    if need_order:
        return users_order, decode_order
    return users_order


def duibi_g_order_asc(users=[], alpha=None, noise=3.981e-15):
    a = [(i, tuser.g) for i, tuser in enumerate(users)]
    a = sorted(a, key=lambda ta: -ta[1])
    decode_order = [i for i, _ in a]
    users_order = sort_by_decode_order(users=users, decode_order=decode_order)
    return users_order


def generate_topology(user_number=10, d_min=20, d_max=100, w_min=1,
                      w_max=32,max_num=0 ):
    d = [(td+1) * (d_max - d_min) / (user_number) + d_min for td in range(user_number)]
    g = [4.11 * (3e8 / (4 * math.pi * 915e6 * td)) ** 2.8 for td in d]
    w = np.ones(user_number)
    w_possible = [1, 2, 4, 8, 16, 32]
    w_index = np.random.randint(0, len(w_possible), size=user_number)
    w = [w_possible[index] for index in w_index]
    p_max_possible = [1]
    p_max_index = np.random.randint(0, len(p_max_possible), size=user_number)
    p_max = [p_max_possible[index] for index in p_max_index]
    users = []
    for i in range(user_number):
        users.append(User(tid=i, tp_max=p_max[i], tg=g[i], tw=w[i], td=d[i]))
    for i in range(user_number,max_num):
        users.append(User(tid=i, tp_max=0, tg=0, tw=0, td=0))
    return users


def _get_optimal_p_alpha_1(users=[], alpha=None, noise=3.981e-15):
    user_number = len(users)
    users_g = [(tuser.g, tuser.w) for i,tuser in enumerate(users)]
    # print('users_g',users_g)

    def F(x=None, z=None):
        m = user_number
        n = user_number * 2 
        if x is None:
            x0 = np.ones([n])
            x0[:user_number] *= 0
            x0[user_number:] *= 0
            return m, matrix(x0)
        e_x = [math.e ** tx for tx in x]
        f_np = np.zeros([m + 1])
        df_np = np.zeros([m + 1, n])
        h_np = np.zeros([n, n])
        tnoise = noise
        # print('tnoise',tnoise)
        for i, tuser in enumerate(users[::-1]):
            ti = -i - 1 
            txi = -i - 1  
            tyi = txi - user_number  
            f_np[0] -= x[txi]
            df_np[0][txi] -= 1
            tsignal = tuser.g * e_x[tyi]
            a = math.e ** (x[txi] / tuser.w)
            b = 2 ** a
            c = b - 1
            f_np[ti] += math.log(tnoise / tsignal) + math.log(c)
            df_np[ti][tyi] -= 1
            for tyj in range(-user_number - 1, tyi, -1):
                df_np[ti][tyj] += e_x[tyj] * users[tyj + user_number].g / tnoise
                if z is None:
                    continue
                for tyk in range(-user_number - 1, tyi, -1):
                    h_np[tyj][tyk] -= z[ti] * e_x[tyj] * users[tyj + user_number].g / tnoise * e_x[tyk] * \
                                      users[tyk + user_number].g / tnoise
                    if tyj == tyk:
                        h_np[tyj][tyk] += z[ti] * e_x[tyj] * users[tyj + user_number].g / tnoise
            df_np[ti][txi] += math.log(2) / tuser.w * a * b / c
            tnoise += tsignal
            if z is None:
                continue
            h_np[txi][txi] += z[ti] * math.log(2) / tuser.w ** 2 * a * b * (b - math.log(2) * a - 1) / c ** 2
        f = matrix(f_np)
        df = matrix(df_np)
        if z is None:
            return f, df
        h = matrix(h_np)
        
        return f, df, h

    tG_np = np.zeros([2 * user_number, 2 * user_number])
    th_np = np.zeros([2 * user_number, 1])
    for i, tuser in enumerate(users):
        tG_np[i][i] = 1
        th_np[i] = math.log(tuser.p_max)
        tG_np[i + user_number][i + user_number] = 1
        th_np[i + user_number] = 100  
    tG = matrix(tG_np)
    th = matrix(th_np)
    solvers.options['show_progress'] = False
    solvers.options['refinement'] = 2  # default 1
    solvers.options['abstol'] = 1e-6  # defau 1e-7
    solvers.options['reltol'] = 1e-5  # default 1e-6
    solvers.options['feastol'] = 1e-6  # default 1e-7
    y_x = solvers.cp(F, tG, th)['x']
    e_y = [math.e ** ty for ty in y_x[:user_number]]
    # print(f'e_y={e_y}')
    return e_y


def _get_sum_weighted_ln_throughput(users=[], p=None, noise=3.981e-15, need_user_throughput_list=False):
    tnoise = noise
    sum_weighted_ln_throughput = 0
    user_throughput_list = []
    for i, tuser in enumerate(users[::-1]):
        tindex = -i - 1
        user_throughput_list.append(tuser.w * math.log(math.log2(1 + tuser.g * p[tindex] / tnoise)))
        # # 把目标值改小 【有效果，但不太合理，不好叙述。不如直接把高斯白噪声调了】
        # user_throughput_list.append(tuser.w * math.log(math.log2(1 + tuser.g * p[tindex] / (tnoise*3))))
        sum_weighted_ln_throughput += user_throughput_list[-1]
        # print(f'math.log(math.log2(1 + tuser.g * p[tindex] / tnoise))={math.log(math.log2(1 + tuser.g * p[tindex] / tnoise))}')
        # print(f'tuser.g={tuser.g},p[tindex]={p[tindex]}')
        tnoise += tuser.g * p[tindex]
    if need_user_throughput_list:
        return user_throughput_list
    # print(f'sum_weighted_ln_throughput={sum_weighted_ln_throughput}')
    return sum_weighted_ln_throughput


if __name__=="__main__":    
    users=generate_topology(user_number=30)
    users=duibi_g_order_asc(users)

    start_time=time.time()
    optimal_p=_get_optimal_p_alpha_1(users)
    weighted_sum_rate=_get_sum_weighted_ln_throughput(users,optimal_p)
    end_time=time.time()
    print("weighted_sum_rate:"+str(weighted_sum_rate))
    print("time_cost:"+str(end_time-start_time))