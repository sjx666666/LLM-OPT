import logging
import os

import concurrent

import variables.config as cfg
import function.general_function as gf
import function.llm_interface as llm_interface
import modules.result_check as rc
import modules.code_fix as cf


def leave_one_out(
    sys_prompt_file, optimized_code, optimized_points, all_original_result
):
    ratio_all = []
    cfg.ABLATION_EXPERIMENTS_LOO = cfg.ABLATION_EXPERIMENTS_TARGET + "//loo"
    os.makedirs(cfg.ABLATION_EXPERIMENTS_LOO)
    os.makedirs(cfg.ABLATION_EXPERIMENTS_LOO + "//ablation_fix")
    original_code = gf.read_content(cfg.ALG_FILE)
    all_optimized_points = gf.read_lines_to_array(
        cfg.ABLATION_EXPERIMENTS_TARGET + "//optimized_points.txt"
    )
    for current_point in range(0, len(all_optimized_points)):
        max_ablation_experiment = cfg.MAX_ABLATION_EXPERIMENTS
        success_sign = False
        while max_ablation_experiment > 0 and not success_sign:
            logging.info(
                f"ablation experiment, loo:{current_point}, time{cfg.MAX_ABLATION_EXPERIMENTS-max_ablation_experiment+1}"
            )
            sys_prompt, user_prompt = gf.pure_set_prompt(
                sys_prompt_file, "ablation_experiments_loo_query.txt"
            )
            user_prompt = user_prompt.replace("$original_code$", original_code)
            user_prompt = user_prompt.replace("$optimized_code$", optimized_code)
            user_prompt = user_prompt.replace("$optimized_point$", optimized_points)
            user_prompt = user_prompt.replace(
                "$leave_optimized_point$", all_optimized_points[current_point]
            )
            result = llm_interface.call_llm(sys_prompt, user_prompt)
            loo_code = gf.extract_python_code_from_text(result, "python")
            gf.write_code_to_file(
                loo_code, cfg.ABLATION_EXPERIMENTS_LOO + f"//{current_point+1}.py"
            )
            
            status, fix_time = cf.code_fixing_ablation(
                "fix_code_sys.txt",
                "fix_code_query.txt",
                cfg.ABLATION_EXPERIMENTS_LOO,
                current_point + 1,
            )
            if status != "pass":
                logging.info(f"ablation code fail to pass")
                max_ablation_experiment = max_ablation_experiment - 1
                continue
            else:
                logging.info(f"ablation code pass, checking validation")
                speedup_ratio, accept = rc.check_ablation_validation(
                    "code_validation_sys.txt",
                    "code_validation_query.txt",
                    cfg.ABLATION_EXPERIMENTS_LOO,
                    current_point + 1,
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


def leave_one_out_multi_thread(
    sys_prompt_file, optimized_code, optimized_points, all_original_result
):
    cfg.ABLATION_EXPERIMENTS_LOO = cfg.ABLATION_EXPERIMENTS_TARGET + "//loo"
    os.makedirs(cfg.ABLATION_EXPERIMENTS_LOO, exist_ok=True)
    os.makedirs(cfg.ABLATION_EXPERIMENTS_LOO + "//ablation_fix", exist_ok=True)

    original_code = gf.read_content(cfg.ALG_FILE)
    all_optimized_points = gf.read_lines_to_array(
        cfg.ABLATION_EXPERIMENTS_TARGET + "//optimized_points.txt"
    )

    def process_point(current_point: int) -> float:
        max_ablation_experiment = cfg.MAX_ABLATION_EXPERIMENTS
        success_sign = False
        ratio = -1

        while max_ablation_experiment > 0 and not success_sign:
            logging.info(
                f"ablation experiment, loo:{current_point}, time{cfg.MAX_ABLATION_EXPERIMENTS - max_ablation_experiment + 1}"
            )

            # 1. 构造提示并调用 LLM
            sys_prompt, user_prompt = gf.pure_set_prompt(
                sys_prompt_file, "ablation_experiments_loo_query.txt"
            )
            user_prompt = user_prompt.replace("$original_code$", original_code)
            user_prompt = user_prompt.replace("$optimized_code$", optimized_code)
            user_prompt = user_prompt.replace("$optimized_point$", optimized_points)
            # 关键区别：替换为 leave 的占位符
            user_prompt = user_prompt.replace(
                "$leave_optimized_point$", all_optimized_points[current_point]
            )
            result = llm_interface.call_llm(sys_prompt, user_prompt)

            loo_code = gf.extract_python_code_from_text(result, "python")
            gf.write_code_to_file(
                loo_code, cfg.ABLATION_EXPERIMENTS_LOO + f"//{current_point+1}.py"
            )
            status, fix_time = cf.code_fixing_ablation(
                "fix_code_sys.txt",
                "fix_code_query.txt",
                cfg.ABLATION_EXPERIMENTS_LOO,
                current_point + 1,
            )
            if status != "pass":
                logging.info(f"ablation code fail to pass")
                max_ablation_experiment -= 1
                continue

            logging.info(f"ablation code pass, checking validation")
            speedup_ratio, accept = rc.check_ablation_validation(
                "code_validation_sys.txt",
                "code_validation_query.txt",
                cfg.ABLATION_EXPERIMENTS_LOO,
                current_point + 1,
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

    # ---------- 多线程并发执行 ----------
    total_points = len(all_optimized_points)
    ratio_all = [None] * total_points  # 保持顺序
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(process_point, i): i for i in range(total_points)
        }
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                result = future.result()
                ratio_all[idx] = result
            except Exception as e:
                logging.error(f"Error processing point {idx}: {e}")
                ratio_all[idx] = -1

    return ratio_all
