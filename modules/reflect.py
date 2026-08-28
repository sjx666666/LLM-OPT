import function.llm_interface as llm_interface
import function.general_function as gf
import variables.config as cfg


def reflect_after_wrong_understanding(
    sys_prompt_file,
    query_file,
    algorithm_description_previous,
    understand_code_previous,
):
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    original_code = gf.read_content(cfg.ALG_FILE)
    user_prompt = user_prompt.replace("$original_code$", original_code)
    user_prompt = user_prompt.replace(
        "$algorithm_description$", algorithm_description_previous
    )
    user_prompt = user_prompt.replace("$understand_code$", understand_code_previous)
    result = llm_interface.call_llm(sys_prompt, user_prompt)
    try:
        result_extract = gf.extract_python_code_from_text(result, "problems")
    except:
        return result
    return result_extract


def reflect_after_wrong_optimization(
    sys_prompt_file, query_file, previous_optimize_code
):
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    original_code = gf.read_content(cfg.ALG_FILE)
    optimize_code = previous_optimize_code
    user_prompt = user_prompt.replace("$original_code$", original_code)
    user_prompt = user_prompt.replace("$optimized_code$", optimize_code)
    result = llm_interface.call_llm(sys_prompt, user_prompt)
    result_extract = gf.extract_python_code_from_text(result, "problems")
    gf.write_code_to_file_a(
        result_extract, cfg.PATH_ROOT + "//feedback//reflect_wrong.txt"
    )
    all_optimization_reflect = gf.read_content(cfg.PATH_ROOT + "//feedback//reflect_wrong.txt")
    return all_optimization_reflect


def reflect_after_right_optimization(
    sys_prompt_file, query_file, previous_optimize_code
):
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    original_code = ""
    optimize_code = previous_optimize_code
    with open(cfg.ALG_FILE, "r", encoding="UTF-8") as f:
        for idx, line in enumerate(f):
            original_code = original_code + line
    user_prompt = user_prompt.replace("$original_code$", original_code)
    user_prompt = user_prompt.replace("$optimized_code$", optimize_code)
    result = llm_interface.call_llm(sys_prompt, user_prompt)
    result_extract = gf.extract_python_code_from_text(result, "improvements")
    gf.write_code_to_file_a(
        result_extract, cfg.PATH_ROOT + "//feedback//reflect_right.txt"
    )
    all_optimization_reflect = gf.read_content(cfg.PATH_ROOT + "//feedback//reflect_right.txt")

    return all_optimization_reflect
