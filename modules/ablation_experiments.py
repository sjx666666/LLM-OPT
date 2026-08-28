import logging
import os

import variables.config as cfg
import function.general_function as gf
import function.llm_interface as llm_interface
import modules.concluded_points as cp
import modules.code_fix as cf
import modules.result_check as rc
import modules.ablation_mode.loo as abl_loo
import modules.ablation_mode.loi as abl_loi
import modules.ablation_mode.pair as abl_pair


def ablation_experiments(sys_prompt_file, ablation_target, mode, all_original_result):
    optimized_points = cp.concluded_optimized_points(
        "concluded_optimized_points_sys.txt",
        "concluded_optimized_points_query.txt",
        ablation_target + "//optimized_point.txt",
        ablation_target + "//optimized_code.py",
    )
    optimized_code = gf.read_content(ablation_target + "//optimized_code.py")
    ablation_path = ablation_target + "//ablation_expeiments"
    if mode["loo"]:
        logging.info("start ablation experiments, mode: leave-one-out")
        if cfg.IF_MUTIL_THREAD:
            ratio_all = abl_loo.leave_one_out_multi_thread(
                sys_prompt_file, optimized_code, optimized_points, all_original_result
            )
        else:
            ratio_all = abl_loo.leave_one_out(
                sys_prompt_file, optimized_code, optimized_points, all_original_result
            )
        logging.info("ablation experiment all speedup ratio" + str(ratio_all))
        logging.info("ablation experiments done, mode: leave-one-out")
    if mode["loi"]:
        logging.info("start ablation experiments, mode: leave-one-in")
        if cfg.IF_MUTIL_THREAD:
            ratio_all = abl_loi.leave_one_in_multi_thread(
                sys_prompt_file, optimized_code, optimized_points, all_original_result
            )
        else:
             ratio_all = abl_loi.leave_one_in(
                sys_prompt_file, optimized_code, optimized_points, all_original_result
            )
        logging.info("ablation experiment all speedup ratio" + str(ratio_all))
        logging.info("ablation experiments done, mode: leave-one-in")
    if mode["pair"]:
        logging.info("start ablation experiments, mode: pair-combination")
        if cfg.IF_MUTIL_THREAD:
            ratio_all = abl_pair.pair_combination_mutil_thread(
                sys_prompt_file, optimized_code, optimized_points, all_original_result
            )
        else:
            ratio_all = abl_pair.pair_combination(
                sys_prompt_file, optimized_code, optimized_points, all_original_result
            )
        logging.info("ablation experiment all speedup ratio" + str(ratio_all))
        logging.info("ablation experiments done, mode: pair-combination")
    return 1
