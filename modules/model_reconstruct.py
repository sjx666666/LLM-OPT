import function.llm_interface as llm_interface
import variables.config as cfg
import function.general_function as gf


def mathematical_model_reconstruct(
    sys_prompt_file, query_file, code_understand, algorithm_description
):
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    user_prompt = user_prompt.replace("$understanding_code$", code_understand)
    user_prompt = user_prompt.replace("$algorithm_description$", algorithm_description)
    result = llm_interface.call_llm(sys_prompt, user_prompt)
    gf.write_code_to_file(result, cfg.PATH_ROOT + "//modeling_reconstruct.txt")
    gf.write_code_to_file(result, cfg.PATH_WRITE + "//modeling_reconstruct.txt")
    return result
