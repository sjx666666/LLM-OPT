import os
import datetime
import time
import logging

import variables.config as cfg
import function.general_function as gf

import modules.understand_code as cun
import modules.model_reconstruct as mr
import modules.optimize_code as opc
import modules.code_fix as cf
import modules.result_check as rc
import modules.ablation_experiments as abe

if __name__ == "__main__":

    if cfg.IF_USE_PROXY:
        os.environ["HTTP_PROXY"] = (
            "http://127.0.0.1:7993"  # HTTP代理[reference:3][reference:4]
        )
        os.environ["HTTPS_PROXY"] = (
            "http://127.0.0.1:7993"  # HTTPS代理[reference:5][reference:6]
        )

    path = cfg.ALG_POSITION
    current_date = datetime.datetime.today()
    date_string = current_date.strftime("%Y_%m_%d_%H_%M_%S")
    model_name = cfg.MODEL_NAME
    result_path = path + "_result_" + date_string + model_name

    os.makedirs(result_path)  # write result to this path
    os.makedirs(result_path + "//success_optimization")
    os.makedirs(result_path + "//accepatable_optimization")
    os.makedirs(result_path + "//failed_optimization")
    if cfg.IF_FEEDBACK:
        os.makedirs(result_path + "//feedback")  # record feedback
        with open(
            result_path + "//feedback//reflect_right.txt", "x", encoding="utf-8"
        ) as f:
            f.write("")
        with open(
            result_path + "//feedback//reflect_wrong.txt", "x", encoding="utf-8"
        ) as f:
            f.write("")

    max_attempts = cfg.MAX_ATTEMPTS
    use_ablation_experiments = cfg.IF_ABLATION_EXPERIMENTS
    tolerate_rate = cfg.TOLERATE_RATE
    mutiple_infromation = cfg.MUTIPLE_INFORMATION

    ablation_experiment_check = []
    ablation_mode = {"loo": True, "loi": True, "pair": True}
    optimized_first_time = True
    whether_reconstrcut_model = True
    need_merge = False
    previous_optimization = False

    understand_code_dynamic = ""
    algorithm_description_dynamic = ""
    bottleneck_dynamic = ""
    final_optimize_result = ""
    model_llm = ""
    optimized_code_dynamic = ""
    optimized_points_dynamic = ""

    all_judge_result = []
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(result_path + "//app.log"),
            logging.StreamHandler(),
        ],
    )
    # 屏蔽 HTTP 核心库（httpcore）的调试日志
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # 屏蔽 HTTPX 库的访问日志
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # understanding the code
    start_time = time.time()

    logging.info(
        f"executing the original code {cfg.ORIGINAL_CODE_EXECUTION_TIME} times"
    )
    orignal_result_all = gf.original_result_and_set_timeout()
    logging.info(
        f"executing the original code {cfg.ORIGINAL_CODE_EXECUTION_TIME} times done"
    )

    while max_attempts > 0:
        judge_final_optimization_result = {
            "fail_feasibility": False,
            "fail_result": False,
            "speed not quicker": False,
            "optimization success": False,
        }
        # set path
        cfg.PATH_ROOT = result_path
        cfg.PATH_WRITE = gf.set_optimization_path(max_attempts, result_path)
        os.makedirs(cfg.PATH_WRITE + "//optimize_fix")

        # understand the code
        logging.info(
            f"understanding the code, cycle: {cfg.MAX_ATTEMPTS-max_attempts+1}"
        )
        mutiple_infromation["total_understanding_attempts"] = (
            mutiple_infromation["total_understanding_attempts"] + 1
        )
        (
            algorithm_description_dynamic,
            understand_code_dynamic,
            bottleneck_dynamic,
        ) = cun.code_understanding_one_file(
            "understanding_code_sys.txt",
            "understanding_code_query.txt",
            max_attempts,
            algorithm_description_dynamic,
            understand_code_dynamic,
        )  # understand one specific file with extra enhanced feedback
        logging.info(
            f"understanding the code, cycle: {cfg.MAX_ATTEMPTS-max_attempts+1} done!"
        )

        # reconstruct the model base on origianl code
        if whether_reconstrcut_model:
            logging.info(f"mathematical model reconstructing")
            model_llm = mr.mathematical_model_reconstruct(
                "reconstruct_model_sys.txt",
                "reconstruct_model_query.txt",
                understand_code_dynamic,
                algorithm_description_dynamic,
            )
            whether_reconstrcut_model = False
            logging.info(f"mathematical model reconstructing done!")

        optimize_success = False
        max_optimization_attempts = cfg.MAX_OPTIMIZE_ATTEMPTS

        while max_optimization_attempts > 0 and optimize_success == False:
            mutiple_infromation["total_optimization_attempts"] = (
                mutiple_infromation["total_optimization_attempts"] + 1
            )

            # start to optimize the code
            logging.info(
                f"optimizing the code, cycle: {cfg.MAX_ATTEMPTS-max_attempts+1}, inner cycle: {cfg.MAX_OPTIMIZE_ATTEMPTS-max_optimization_attempts+1}"
            )
            optimized_code_dynamic, optimized_points_dynamic = opc.optimize_code(
                "optimize_code_sys.txt",
                "optimize_code_query.txt",
                understand_code_dynamic,
                algorithm_description_dynamic,
                bottleneck_dynamic,
                model_llm,
                optimized_code_dynamic,
                previous_optimization
            )
            logging.info(
                f"optimizing the code, cycle: {cfg.MAX_ATTEMPTS-max_attempts+1}, inner cycle: {cfg.MAX_OPTIMIZE_ATTEMPTS-max_optimization_attempts+1} done!"
            )

            # fix the optimized code
            logging.info(f"start fixing code phase")
            check, fix_time = cf.code_fixing_optimize(
                "fix_code_sys.txt",
                "fix_code_query.txt",
            )
            logging.info(f"fixing code phase done, fixing time: {fix_time}")
            if check != "pass":
                max_optimization_attempts = max_optimization_attempts - 1
                logging.error("failed to fix the code")
                continue

            # check feasibility
            if cfg.IF_FEASIBILITY:
                logging.info("checking the feasibility")
                judge_final_optimization_result["fail_feasibility"] = True
                logging.info("feasibility check done")

            # check validation
            logging.info("checking the validation")
            speedup_ratio, accept = rc.check_validation(
                "code_validation_sys.txt",
                "code_validation_query.txt",
                orignal_result_all,
                algorithm_description_dynamic,
            )
            logging.info(
                f"vaidation check done! Acceptable:{str(accept)}, Speedup ratio: {str(speedup_ratio)}"
            )

            if not accept:
                logging.error("result not acceptable, executing next round")
                judge_final_optimization_result["fail_result"] = True
                optimize_success = False
                break
            sign_speed = gf.check_speedup_ratio(speedup_ratio)
            if sign_speed == "slower" or sign_speed == "unconspicous":
                logging.error("reoptimizing the code")
                judge_final_optimization_result["speed not quicker"] = speedup_ratio
                max_optimization_attempts = max_optimization_attempts - 1
                optimize_success = False
                continue
            if sign_speed == "quicker":
                logging.info("next round!")
                judge_final_optimization_result["optimization success"] = speedup_ratio
                optimize_success = True
                break

        all_judge_result.append(judge_final_optimization_result)
        max_attempts = max_attempts - 1
        previous_optimization = optimize_success

    logging.info("optimization end")
    ratio_all, best_index = gf.show_all_result(all_judge_result)

    if cfg.IF_ABLATION_EXPERIMENTS and best_index != 0:
        logging.info(f"start ablation experiments, time: {best_index}")
        # create and use ablation experiments
        cfg.ABLATION_EXPERIMENTS_PATH = (
            cfg.PATH_ROOT + f"//optimization_time_{best_index}"
        )
        os.makedirs(cfg.ABLATION_EXPERIMENTS_PATH + "//ablation_experiments")
        cfg.ABLATION_EXPERIMENTS_TARGET = (
            cfg.ABLATION_EXPERIMENTS_PATH + "//ablation_experiments"
        )
        abe.ablation_experiments(
            "ablation_experiments_sys.txt",
            cfg.ABLATION_EXPERIMENTS_PATH,
            cfg.ABLATION_MODE,
            orignal_result_all,
        )
        logging.info(f"ablation experiments done, time: {best_index}")
    