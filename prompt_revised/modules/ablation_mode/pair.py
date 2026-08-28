import logging
import os

import concurrent
import threading 
subprocess_lock = threading.Lock()

import variables.config as cfg
import function.general_function as gf
import function.llm_interface as llm_interface
import modules.result_check as rc
import modules.code_fix as cf


def pair_combination(
    sys_prompt_file, optimized_code, optimized_points, all_original_result
):
    ratio_all = []
    cfg.ABLATION_EXPERIMENTS_PAIR = cfg.ABLATION_EXPERIMENTS_TARGET + "//pair"
    os.makedirs(cfg.ABLATION_EXPERIMENTS_PAIR)
    os.makedirs(cfg.ABLATION_EXPERIMENTS_PAIR + "//ablation_fix")
    original_code = gf.read_content(cfg.ALG_FILE)
    all_optimized_points = gf.read_lines_to_array(
        cfg.ABLATION_EXPERIMENTS_TARGET + "//optimized_points.txt"
    )
    for current_point_1 in range(0, len(all_optimized_points)):
        for current_point_2 in range(current_point_1 + 1, len(all_optimized_points)):
            max_ablation_experiment = cfg.MAX_ABLATION_EXPERIMENTS
            success_sign = False
            while max_ablation_experiment > 0 and not success_sign:
                logging.info(
                    f"ablation experiment, pair:{current_point_1+1}+{current_point_2+1}, time{cfg.MAX_ABLATION_EXPERIMENTS-max_ablation_experiment+1}"
                )
                sys_prompt, user_prompt = gf.pure_set_prompt(
                    sys_prompt_file, "ablation_experiments_pair_query.txt"
                )
                user_prompt = user_prompt.replace("$original_code$", original_code)
                user_prompt = user_prompt.replace("$optimized_code$", optimized_code)
                user_prompt = user_prompt.replace("$optimized_point$", optimized_points)
                user_prompt = user_prompt.replace(
                    "$optimized_point1$", all_optimized_points[current_point_1]
                )
                user_prompt = user_prompt.replace(
                    "$optimized_point2$", all_optimized_points[current_point_2]
                )
                result = llm_interface.call_llm(sys_prompt, user_prompt)
                loo_code = gf.extract_python_code_from_text(result, "python")
                gf.write_code_to_file(
                    loo_code,
                    cfg.ABLATION_EXPERIMENTS_PAIR
                    + f"//{current_point_1+1}{current_point_2+1}.py",
                )
                status, fix_time = cf.code_fixing_ablation(
                    "fix_code_sys.txt",
                    "fix_code_query.txt",
                    cfg.ABLATION_EXPERIMENTS_PAIR,
                    (current_point_1 + 1) * 10 + (current_point_2 + 1),
                )  # must ensure points<10
                if status != "pass":
                    logging.info(f"ablation code fail to pass")
                    max_ablation_experiment = max_ablation_experiment - 1
                    continue
                else:
                    logging.info(f"ablation code pass, checking validation")
                    speedup_ratio, accept = rc.check_ablation_validation(
                        "code_validation_sys.txt",
                        "code_validation_query.txt",
                        cfg.ABLATION_EXPERIMENTS_PAIR,
                        (current_point_1 + 1) * 10 + (current_point_2 + 1),
                        all_original_result,
                    )
                    if not accept:
                        logging.info(f"fail to check")
                        max_ablation_experiment = max_ablation_experiment - 1
                        continue
                    else:
                        ratio_all.append(speedup_ratio)
                        success_sign = True
                        break
            if max_ablation_experiment == 0 and success_sign == False:
                ratio_all.append(-1)

    return ratio_all


def pair_combination_mutil_thread(
    sys_prompt_file, optimized_code, optimized_points, all_original_result
):
    # 初始化目录（线程安全）
    cfg.ABLATION_EXPERIMENTS_PAIR = cfg.ABLATION_EXPERIMENTS_TARGET + "//pair"
    os.makedirs(cfg.ABLATION_EXPERIMENTS_PAIR, exist_ok=True)
    os.makedirs(cfg.ABLATION_EXPERIMENTS_PAIR + "//ablation_fix", exist_ok=True)

    # 共享只读数据
    original_code = gf.read_content(cfg.ALG_FILE)
    all_optimized_points = gf.read_lines_to_array(
        cfg.ABLATION_EXPERIMENTS_TARGET + "//optimized_points.txt"
    )
    n = len(all_optimized_points)

    # 生成所有点对 (i, j) 的索引列表，用于顺序保持
    pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]
    total_pairs = len(pair_indices)

    # ---------- 单个点对的处理函数 ----------
    def process_pair(i: int, j: int) -> float:
        """处理一个优化点对，返回加速比（失败返回 -1）"""
        max_ablation_experiment = cfg.MAX_ABLATION_EXPERIMENTS
        success_sign = False
        ratio = -1

        # 生成该点对的唯一标识（用于文件和日志）
        pair_id = (i + 1) * 10 + (j + 1)  # 假设点编号 < 10，否则需改用其他编码
        file_suffix = f"{i+1}{j+1}"  # 字符串拼接作为文件名

        while max_ablation_experiment > 0 and not success_sign:
            logging.info(
                f"ablation experiment, pair:{i+1}+{j+1}, time{cfg.MAX_ABLATION_EXPERIMENTS - max_ablation_experiment + 1}"
            )

            # 1. 构造并调用 LLM
            sys_prompt, user_prompt = gf.pure_set_prompt(
                sys_prompt_file, "ablation_experiments_pair_query.txt"
            )
            user_prompt = user_prompt.replace("$original_code$", original_code)
            user_prompt = user_prompt.replace("$optimized_code$", optimized_code)
            user_prompt = user_prompt.replace("$optimized_point$", optimized_points)
            user_prompt = user_prompt.replace(
                "$optimized_point1$", all_optimized_points[i]
            )
            user_prompt = user_prompt.replace(
                "$optimized_point2$", all_optimized_points[j]
            )
            result = llm_interface.call_llm(sys_prompt, user_prompt)

            # 2. 提取并保存代码（文件名唯一）
            pair_code = gf.extract_python_code_from_text(result, "python")
            gf.write_code_to_file(
                pair_code, cfg.ABLATION_EXPERIMENTS_PAIR + f"//{file_suffix}.py"
            )

            status, fix_time = cf.code_fixing_ablation(
                "fix_code_sys.txt",
                "fix_code_query.txt",
                cfg.ABLATION_EXPERIMENTS_PAIR,
                pair_id,
            )
            if status != "pass":
                logging.info(f"ablation code fail to pass")
                max_ablation_experiment -= 1
                continue

            # 4. 验证加速比
            logging.info(f"ablation code pass, checking validation")
            speedup_ratio, accept = rc.check_ablation_validation(
                "code_validation_sys.txt",
                "code_validation_query.txt",
                cfg.ABLATION_EXPERIMENTS_PAIR,
                pair_id,
                all_original_result,
            )
            if not accept:
                logging.info(f"fail to check")
                max_ablation_experiment -= 1
                continue

            # 成功
            ratio = speedup_ratio
            success_sign = True
            break

        return ratio

    ratio_all = [None] * total_pairs  # 预分配，保持顺序

    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.MAX_WORKERS) as executor:
        future_to_idx = {}
        for idx, (i, j) in enumerate(pair_indices):
            future = executor.submit(process_pair, i, j)
            future_to_idx[future] = idx

        # 收集结果
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                result = future.result()
                ratio_all[idx] = result
            except Exception as e:
                logging.error(f"Error processing pair index {idx}: {e}")
                ratio_all[idx] = -1

    return ratio_all
