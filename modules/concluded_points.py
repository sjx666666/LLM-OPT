import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import function.general_function as gf
import function.llm_interface as llm_interface
import variables.config as cfg
import logging


def concluded_optimized_points(
    sys_prompt_file, query_file, optimized_points_path, optimized_code_path
):
    optimized_points, points_number = gf.read_content_and_lines(optimized_points_path)
    if points_number <= 6:
        logging.info("skip concluding")
        gf.write_code_to_file(
            optimized_points,
            cfg.ABLATION_EXPERIMENTS_TARGET+"//optimized_points.txt",
        )
        return optimized_points
    logging.info("start concluding")
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    original_code = gf.read_content(cfg.ALG_FILE)
    optimized_code = gf.read_content(optimized_code_path)
    user_prompt = user_prompt.replace("$original_code$", original_code)
    user_prompt = user_prompt.replace("$optimized_code", optimized_code)
    user_prompt = user_prompt.replace("$optimized_points$", optimized_points)

    result = llm_interface.call_llm(sys_prompt, user_prompt)
    new_optimized_points = gf.extract_python_code_from_text(result, "optimized_points")
    gf.write_code_to_file(
        new_optimized_points,
        cfg.ABLATION_EXPERIMENTS_TARGET+"//optimized_points.txt"
    )
    logging.info("concluding done!")
    return new_optimized_points


if __name__ == "__main__":
    ablation_path = "D://llm-opt-code-new//alg_all//asopa_result_2026_07_25_17_30_23deepseek-v4-pro//optimization_time_2"
    print(
        concluded_optimized_points(
            "concluded_optimized_points_sys.txt",
            "concluded_optimized_points_query.txt",
            ablation_path + "//optimized_point.txt",
            ablation_path + "//optimized_code.py",
        )
    )
    os.makedirs(ablation_path+"//ablation_experiments")