import copy
import numpy as np
from cvxopt import matrix, solvers
import math
import random
import time

# Set random seed for reproducibility of topology generation
np.random.seed(888)

class User:
    """
    Class representing a wireless uplink user with transmission parameters
    """
    def __init__(self, tid, tdecode_order=-1, tp_max=1., tg=0.5, tw=1, td=1):
        self.id = tid  # Unique user identifier
        self.decode_order = tdecode_order  # Order in which the user is decoded at the base station
        self.p_max = tp_max  # Maximum allowed transmit power
        self.g_hat = tg  # Average uplink channel gain (base value before fading)
        self.w_hat = tw  # Nominal throughput weight
        self.g = tg  # Instantaneous channel gain used in current optimization
        self.w = tw  # Throughput weight used in current optimization
        self.d = td  # Distance from user to base station (meters)

def sort_by_decode_order(users=[], decode_order=None, need_order=False):
    """
    Sort users according to a specified decode order, or generate a random order if not provided
    Args:
        users: List of User objects to sort
        decode_order: List of user indices defining the decode order
        need_order: Flag to return the decode order along with sorted users
    Returns:
        Sorted list of User objects, optionally with the decode order
    """
    if decode_order is None:
        decode_order = list(range(len(users)))
        random.shuffle(decode_order)
    users_order = [users[i] for i in decode_order]
    if need_order:
        return users_order, decode_order
    return users_order

def duibi_g_order_asc(users=[], alpha=None, noise=3.981e-15):
    """
    Sort users in descending order of instantaneous channel gain for SIC decoding
    Args:
        users: List of User objects to sort
        alpha: Placeholder parameter (not used)
        noise: Placeholder parameter (not used)
    Returns:
        List of User objects sorted by descending channel gain
    """
    # Create list of (user index, channel gain) pairs
    a = [(i, tuser.g) for i, tuser in enumerate(users)]
    # Sort in descending order of channel gain
    a = sorted(a, key=lambda ta: -ta[1])
    decode_order = [i for i, _ in a]
    # Sort users using the generated decode order
    users_order = sort_by_decode_order(users=users, decode_order=decode_order)
    return users_order

def generate_topology(user_number=10, d_min=20, d_max=100, w_min=1, w_max=32, max_num=0):
    """
    Generate a wireless network topology with specified user parameters
    Args:
        user_number: Number of active users in the network
        d_min: Minimum distance from user to base station (meters)
        d_max: Maximum distance from user to base station (meters)
        w_min: Placeholder for minimum weight (not used directly)
        w_max: Placeholder for maximum weight (not used directly)
        max_num: Total number of users (including inactive users with zero parameters)
    Returns:
        List of User objects representing the network topology
    """
    # Generate linearly spaced distances between d_min and d_max
    d = [(td+1) * (d_max - d_min) / (user_number) + d_min for td in range(user_number)]
    # Calculate channel gain using path loss model: 4.11*(c/(4πfd))^2.8
    g = [4.11 * (3e8 / (4 * math.pi * 915e6 * td)) ** 2.8 for td in d]
    # Sample weights from predefined discrete values
    w_possible = [1, 2, 4, 8, 16, 32]
    w_index = np.random.randint(0, len(w_possible), size=user_number)
    w = [w_possible[index] for index in w_index]
    # All users have maximum transmit power of 1.0
    p_max_possible = [1]
    p_max_index = np.random.randint(0, len(p_max_possible), size=user_number)
    p_max = [p_max_possible[index] for index in p_max_index]
    # Create active user instances
    users = []
    for i in range(user_number):
        users.append(User(tid=i, tp_max=p_max[i], tg=g[i], tw=w[i], td=d[i]))
    # Add inactive users if max_num exceeds user_number
    for i in range(user_number, max_num):
        users.append(User(tid=i, tp_max=0, tg=0, tw=0, td=0))
    return users

def _get_optimal_p_alpha_1(users=[], alpha=None, noise=3.981e-15):
    """
    Solve for optimal transmit powers using convex optimization for alpha=1 scenario
    Args:
        users: List of User objects sorted in decode order
        alpha: Placeholder parameter (not used)
        noise: Background noise power
    Returns:
        List of optimal transmit powers for each user
    """
    user_number = len(users)
    # Precompute channel gains and weights for fast access
    g_list = [tuser.g for tuser in users]
    w_list = [tuser.w for tuser in users]
    log2 = math.log(2)  # Precompute constant for repeated use

    # Define objective function, gradient, and Hessian for convex optimization
    def F(x=None, z=None):
        m = user_number  # Number of inequality constraints
        n = user_number * 2  # Total variables: y_i (ln(p_i)) and x_i (weighted throughput term)
        if x is None:
            # Initial guess: all zeros (more efficient than ones then zeroing)
            x0 = np.zeros(n)
            return m, matrix(x0)
        # Compute exponential of y_i variables only (first user_number elements)
        e_y = [math.e ** x[j] for j in range(user_number)]
        f_np = np.zeros([m + 1])  # f_np[0] = objective, f_np[1..m] = inequality constraints
        df_np = np.zeros([m + 1, n])  # Gradient matrix
        h_np = np.zeros([n, n]) if z is not None else None
        tnoise = noise  # Accumulated noise + interference from subsequent users

        # Iterate over users in reverse decode order (weakest to strongest)
        for i in range(user_number):
            ti = -i - 1  # Constraint index (negative for reverse access)
            txi = -i - 1  # Index of x_i variable (last user_number variables)
            tyi = txi - user_number  # Index of y_i variable (first user_number variables)
            
            # Convert negative indices to positive for list access
            pos_tyi = 2 * user_number + tyi
            pos_txi = 2 * user_number + txi
            g_i = g_list[pos_tyi]
            w_i = w_list[pos_tyi]
            p_i = e_y[pos_tyi]

            # Objective function: minimize -sum(x_i)
            f_np[0] -= x[pos_txi]
            df_np[0][pos_txi] -= 1

            tsignal = g_i * p_i
            # Compute constraint transformation terms
            x_i_over_w = x[pos_txi] / w_i
            a = math.e ** x_i_over_w
            b = math.exp(a * log2)  # Equivalent to 2**a with precomputed log2
            c = b - 1

            # Transformed constraint: ln(noise/(g_i p_i)) + ln(2^(exp(x_i/w_i)) -1) ≤ 0
            f_np[ti] += math.log(tnoise / tsignal) + math.log(c)
            # Gradient of constraint with respect to y_i
            df_np[ti][tyi] -= 1

            # Gradient contributions from interference users (y_j)
            for tyj in range(-user_number - 1, tyi, -1):
                pos_tyj = 2 * user_number + tyj
                term_j = e_y[pos_tyj] * g_list[pos_tyj] / tnoise
                df_np[ti][tyj] += term_j

                if z is None:
                    continue
                # Hessian contributions from interference terms
                for tyk in range(-user_number - 1, tyi, -1):
                    pos_tyk = 2 * user_number + tyk
                    term_k = e_y[pos_tyk] * g_list[pos_tyk] / tnoise
                    # Second derivative w.r.t y_j and y_k
                    h_np[tyj][tyk] -= z[ti] * term_j * term_k
                    if tyj == tyk:
                        h_np[tyj][tyk] += z[ti] * term_j

            # Gradient of constraint with respect to x_i
            df_np[ti][txi] += log2 / w_i * a * b / c

            if z is not None:
                # Hessian contribution from x_i variable
                h_np[txi][txi] += z[ti] * (log2 ** 2) / (w_i ** 2) * a * b * (b - log2 * a - 1) / (c ** 2)

            # Update accumulated noise + interference
            tnoise += tsignal

        # Convert numpy arrays to cvxopt matrices
        f = matrix(f_np)
        df = matrix(df_np)
        if z is None:
            return f, df
        h = matrix(h_np)
        return f, df, h

    # Define inequality constraints Gx ≤ h
    tG_np = np.zeros([2 * user_number, 2 * user_number])
    th_np = np.zeros([2 * user_number, 1])
    for i, tuser in enumerate(users):
        # Constraint: y_i ≤ ln(p_max_i) → p_i ≤ p_max_i
        tG_np[i][i] = 1
        th_np[i] = math.log(tuser.p_max)
        # Constraint: x_i ≤ 100 (numerical stability bound)
        tG_np[i + user_number][i + user_number] = 1
        th_np[i + user_number] = 100
    tG = matrix(tG_np)
    th = matrix(th_np)

    # Configure solver options
    solvers.options['show_progress'] = False
    solvers.options['refinement'] = 2
    solvers.options['abstol'] = 1e-6
    solvers.options['reltol'] = 1e-5
    solvers.options['feastol'] = 1e-6

    # Solve convex programming problem
    y_x = solvers.cp(F, tG, th)['x']
    # Convert y_i back to p_i = exp(y_i)
    e_y = [math.e ** ty for ty in y_x[:user_number]]
    return e_y

def _get_sum_weighted_ln_throughput(users=[], p=None, noise=3.981e-15, need_user_throughput_list=False):
    """
    Calculate the weighted sum of ln(log2(1 + SINR_i)) for all users
    Args:
        users: List of User objects sorted in decode order
        p: List of transmit powers for each user
        noise: Background noise power
        need_user_throughput_list: Flag to return per-user throughput values
    Returns:
        Sum of weighted ln throughput, or per-user list if requested
    """
    user_number = len(users)
    g_list = [tuser.g for tuser in users]
    w_list = [tuser.w for tuser in users]
    tnoise = noise
    sum_weighted = 0.0
    user_throughput_list = []

    # Iterate in reverse decode order (weakest to strongest) without list reversal
    for i in range(user_number - 1, -1, -1):
        g_i = g_list[i]
        w_i = w_list[i]
        p_i = p[i]
        sinr = g_i * p_i / tnoise
        
        # Compute per-user weighted logarithmic throughput
        throughput = w_i * math.log(math.log2(1 + sinr))
        if need_user_throughput_list:
            user_throughput_list.append(throughput)
        sum_weighted += throughput
        
        # Update accumulated noise + interference
        tnoise += g_i * p_i

    if need_user_throughput_list:
        return user_throughput_list
    return sum_weighted

if __name__=="__main__":    
    # Generate network topology with 30 active users
    users=generate_topology(user_number=30)
    # Sort users for SIC decoding
    users=duibi_g_order_asc(users)

    # Measure optimization time
    start_time=time.time()
    optimal_p=_get_optimal_p_alpha_1(users)
    end_time=time.time()
    # Calculate performance metric
    weighted_sum_rate=_get_sum_weighted_ln_throughput(users,optimal_p)
    # Print results with correct formatting
    print("weighted_sum_rate:"+str(weighted_sum_rate))
    print("time_cost:"+str(end_time-start_time))