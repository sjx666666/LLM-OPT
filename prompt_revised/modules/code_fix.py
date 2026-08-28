import function.llm_interface as llm_interface
import function.general_function as gf
import variables.config as cfg
import logging


def code_fixing_optimize(sys_prompt_file, query_file):
    return_type = ""
    content = ""
    fix_time = 0
    for current_fixing_time in range(0, cfg.MAX_CODE_FIX_ATTEMPTS):
        return_type, content = gf.running_python_code(
            cfg.INTERPRETATION_POSITION, cfg.PATH_WRITE + "//optimized_code.py"
        )
        if return_type == "pass":
            logging.info(f"optimized code pass!")
            break
        else:
            if current_fixing_time == 0:
                gf.write_code_to_file(
                    gf.read_content(cfg.PATH_WRITE + "//optimized_code.py"),
                    cfg.PATH_WRITE + f"//optimize_fix//fix{current_fixing_time}.py",
                )
            logging.info(f"fixing time {current_fixing_time+1}, error: {return_type}")
            optimized_code = gf.read_content(cfg.PATH_WRITE + "//optimized_code.py")
            fix_time = fix_time + 1
            sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
            user_prompt = user_prompt.replace("$error_code$", optimized_code)
            user_prompt = user_prompt.replace("$error_message$", content)
            llm_result = llm_interface.call_llm(sys_prompt, user_prompt)
            new_optimized_code = gf.extract_python_code_from_text(llm_result, "python")
            gf.write_code_to_file(
                new_optimized_code,
                cfg.PATH_WRITE + f"//optimize_fix//fix{current_fixing_time+1}.py",
            )
            gf.write_code_to_file(
                new_optimized_code,
                cfg.PATH_WRITE + "//optimized_code.py",
            )
            logging.info(f"fixing time {current_fixing_time+1} done")
    return return_type, fix_time


def code_fixing_ablation(sys_prompt_file, query_file, mode_path, ablation_file):
    return_type = ""
    content = ""
    fix_time = 0
    optimized_code_path = mode_path + f"//{ablation_file}.py"
    for current_fixing_time in range(0, cfg.MAX_ABLATION_CODE_FIX_ATTEMPTS):
        return_type, content = gf.running_python_code(
            cfg.INTERPRETATION_POSITION, optimized_code_path
        )
        if return_type == "pass":
            logging.info(f"ablation code pass!")
            break
        else:
            if current_fixing_time == 0:
                gf.write_code_to_file(
                    gf.read_content(optimized_code_path),
                    mode_path + f"//ablation_fix//fix{current_fixing_time}_file{ablation_file}.py",
                )
            logging.info(f"fixing time {current_fixing_time+1}, error: {return_type}")
            optimized_code = gf.read_content(optimized_code_path)
            fix_time = fix_time + 1
            sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
            user_prompt = user_prompt.replace("$error_code$", optimized_code)
            user_prompt = user_prompt.replace("$error_message$", content)
            llm_result = llm_interface.call_llm(sys_prompt, user_prompt)
            new_optimized_code = gf.extract_python_code_from_text(llm_result, "python")
            gf.write_code_to_file(
                new_optimized_code,
                mode_path + f"//ablation_fix//fix{current_fixing_time+1}_file{ablation_file}.py",
            )
            gf.write_code_to_file(
                new_optimized_code,
                optimized_code_path,
            )
            logging.info(f"fixing time {current_fixing_time+1} done")
    return return_type, fix_time