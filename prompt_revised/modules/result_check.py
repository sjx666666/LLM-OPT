import function.general_function as gf
import function.llm_interface as llm_interface
import variables.config as cfg


def check_feasibility():

    return 1


def check_validation(
    sys_prompt_file, query_file, original_execution_result, algorithm_description
):
    """"""
    accept = False
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    result_optimize_code_all = ""
    result_original_code_all = ""
    for i in range(0, len(original_execution_result)):
        result_original_code_all += original_execution_result[i]
    for i in range(0, cfg.OPTIMIZATION_VALIDATION_CHECK_TIME):
        status, optimize_code_result = gf.running_python_code(
            cfg.INTERPRETATION_POSITION, cfg.PATH_WRITE + "//optimized_code.py"
        )
        result_optimize_code_all += optimize_code_result

    user_prompt = user_prompt.replace("$times$", str(cfg.ORIGINAL_CODE_EXECUTION_TIME))
    user_prompt = user_prompt.replace("$algorithm_description$", algorithm_description)
    user_prompt = user_prompt.replace("$original_message$", result_original_code_all)
    user_prompt = user_prompt.replace("$optimized_message$", result_optimize_code_all)
    user_prompt = user_prompt.replace("$tolerate_rate$", str(cfg.TOLERATE_RATE))
    result = llm_interface.call_llm(sys_prompt, user_prompt)
    speedup_ratio = gf.extract_ratio(result)
    if "$acceptable$" in result:
        accept = True
    if "$not_acceptable$" in result:
        accept = False
    gf.write_code_to_file(result, cfg.PATH_WRITE + "//code_validation_llm_response.txt")
    return speedup_ratio, accept


def check_ablation_validation(
    sys_prompt_file, query_file, ablation_path, current_point, original_execution_result
):
    accept = False
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    result_optimize_code_all = ""
    result_original_code_all = ""
    for i in range(0, cfg.ABLATION_VALIDATION_CHECK_TIME):
        status, optimize_code_result = gf.running_python_code(
            cfg.INTERPRETATION_POSITION, ablation_path + f"//{current_point}.py"
        )
        result_optimize_code_all += optimize_code_result
    for i in range(0, len(original_execution_result)):
        result_original_code_all += original_execution_result[i]
    user_prompt = user_prompt.replace("$times$", str(cfg.ORIGINAL_CODE_EXECUTION_TIME))
    user_prompt = user_prompt.replace("$original_message$", result_original_code_all)
    user_prompt = user_prompt.replace("$optimized_message$", result_optimize_code_all)
    user_prompt = user_prompt.replace("$tolerate_rate$", str(cfg.TOLERATE_RATE))
    result = llm_interface.call_llm(sys_prompt, user_prompt)
    speedup_ratio = gf.extract_ratio(result)
    if "$acceptable$" in result:
        accept = True
    if "$not_acceptable$" in result:
        accept = False
    gf.write_code_to_file(result, ablation_path + f"//code_validation_llm_response{current_point}.txt")
    return speedup_ratio, accept
