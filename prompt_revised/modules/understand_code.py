import function.llm_interface as llm_interface
import function.general_function as gf
import variables.config as cfg
import modules.reflect as ref


def code_understanding_one_file(
    sys_prompt_file,
    query_file,
    current_attempt,
    algorithm_description_previous,
    understand_code_previous,
):
    """
    understand_feedback: the understanded code last time, use for promopt
    max_attempts: current attempt times
    understand the code from [original_code_text], return the understanded code.
    """
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)

    original_code = gf.read_content(cfg.ALG_FILE)
    problems = ""
    user_prompt = user_prompt.replace("$original_code$", original_code)
    if current_attempt != cfg.MAX_ATTEMPTS:  # not first time understand code
        problems = ref.reflect_after_wrong_understanding(
            "understanding_reflect_sys.txt",
            "understanding_reflect_query.txt",
            algorithm_description_previous,
            understand_code_previous,
        )
    sys_prompt = sys_prompt.replace("$previous_errors$", problems)
    result = llm_interface.call_llm(sys_prompt, user_prompt)
    gf.write_code_to_file(
        result, cfg.PATH_WRITE + "//code_understanding_llm_response.txt"
    )
    algorithm_description_llm = gf.extract_python_code_from_text(result, "algorithm")
    python_llm = gf.extract_python_code_from_text(result, "python")
    bottleneck = gf.extract_python_code_from_text(result, "bottleneck")
    
    gf.write_code_to_file(python_llm, cfg.PATH_WRITE + "//code_understanding.py")
    gf.write_code_to_file(
        algorithm_description_llm, cfg.PATH_WRITE + "//algorithm_description.txt"
    )
    gf.write_code_to_file(bottleneck, cfg.PATH_WRITE + "//bottleneck.txt")
    
    return algorithm_description_llm, python_llm, bottleneck
