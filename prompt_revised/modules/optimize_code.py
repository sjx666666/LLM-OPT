import function.general_function as gf
import function.llm_interface as llm_interface
import variables.config as cfg
import modules.reflect as ref
import logging


def optimize_code(
    sys_prompt_file,
    query_file,
    code_understand,
    algorithm_description,
    bottleneck,
    model_reconstruct,
    previous_optimize_code,
    previous_right,
):
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)

    try:
        given_model_information=gf.read_content(cfg.ALG_POSITION + "//math_model.txt")
        user_prompt = user_prompt.replace("$given_modeling$", given_model_information)
        logging.info(f"use the mathematical model given in the original folder")
    except:
        logging.info(f"no file, skip original mathematical model")

    user_prompt = user_prompt.replace("$understand_code$", code_understand)
    user_prompt = user_prompt.replace(
        "$understand_code$", algorithm_description + model_reconstruct
    )
    user_prompt = user_prompt.replace("$understand_code$", bottleneck)

    if previous_optimize_code != "" and cfg.IF_FEEDBACK:
        logging.info(f"start reflecting the previous optimized code")
        if not previous_right:
            problem_suggest = ref.reflect_after_wrong_optimization(
                "problem_reflect_sys.txt",
                "problem_reflect_wrong_query.txt",
                previous_optimize_code,
            )
            sys_prompt = sys_prompt.replace("$previous_errors$", problem_suggest)
            improvement=gf.read_content(cfg.PATH_ROOT + "//feedback//reflect_right.txt")
            sys_prompt = sys_prompt.replace("$possible_improvements$", improvement)
        elif previous_right:
            improvement_suggest = ref.reflect_after_right_optimization(
                "problem_reflect_sys.txt",
                "problem_reflect_right_query.txt",
                previous_optimize_code,
            )
            sys_prompt = sys_prompt.replace(
                "$possible_improvements$", improvement_suggest
            )
            problem = gf.read_content(cfg.PATH_ROOT + "//feedback//reflect_wrong.txt")
            sys_prompt = sys_prompt.replace("$previous_errors$", problem)
        logging.info(f"start reflecting the previous optimized code")

    result = llm_interface.call_llm(sys_prompt, user_prompt)
    gf.write_code_to_file(result,cfg.PATH_WRITE + "//optimized_llm_response.txt")
    optimized_point_llm = gf.extract_python_code_from_text(result, "optimize")
    optimized_code_llm = gf.extract_python_code_from_text(result, "python")
    gf.write_code_to_file(optimized_point_llm, cfg.PATH_WRITE + "//optimized_point.txt")
    gf.write_code_to_file(optimized_code_llm, cfg.PATH_WRITE + "//optimized_code.py")

    return optimized_point_llm, optimized_code_llm
