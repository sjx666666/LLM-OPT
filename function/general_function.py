import os
import sys
import threading 
subprocess_lock = threading.Lock()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
import subprocess
import variables.config as cfg
import re
import shutil
import time


def install_package(package_name, python_running_path):
    """
    install the package the code needed
    """
    subprocess.check_call([python_running_path, "-m", "pip", "install", package_name])


def uninstall_package(package_name, python_running_path):
    """
    uninstall the package the code needed
    """
    subprocess.check_call([python_running_path, "-m", "pip", "uninstall", package_name])


def original_result_and_set_timeout():
    time_all = []
    result_all = []
    for i in range(0, cfg.ORIGINAL_CODE_EXECUTION_TIME):
        start_time = time.perf_counter()
        result = subprocess.run(
            [cfg.INTERPRETATION_POSITION, cfg.ALG_FILE], capture_output=True, text=True
        )
        execution_time = time.perf_counter() - start_time
        logging.info(
            f"execution time {i+1} done! Execution time: {execution_time} seconds"
        )
        time_all.append(execution_time)
        result_all.append(result.stdout)
    cfg.MAX_EXECUTION_SECOND = (
        cfg.EXECUTION_TIME_TOLERATE_RATE * sum(time_all) / len(time_all)
    )
    return result_all


def running_python_code(python_running_path, python_file):
    with subprocess_lock:
        result = ""
        try:
            result = subprocess.run(
                [python_running_path, python_file],
                timeout=cfg.MAX_EXECUTION_SECOND,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.TimeoutExpired as e:
            logging.error(f"python file: {str(python_file)}, timeout")
            return "timeout", e.stdout
        except subprocess.CalledProcessError as e:
            logging.error(f"python file: {str(python_file)}, execution fail")
            return "error", e.stderr
        logging.info(f"python file: {str(python_file)}, execution success")
        return "pass", result.stdout


# extract '''[str_sign]->''' content
def extract_python_code_from_text(text, str_sign):
    """
    text: targeted content
    str_sign: '''[str_sign]->'''
    return the sub-text extract from the text
    """
    code_blocks = []
    in_code_block = False
    current_block = []

    text = text.rstrip() + "\n```"  # ensure the last code block is closed

    for line in text.split("\n"):
        if line.startswith("```" + str_sign):
            in_code_block = True
            current_block = []
        elif line.startswith("```") and in_code_block:
            in_code_block = False
            code_blocks.append("\n".join(current_block))
        elif in_code_block:
            current_block.append(
                line
            )  # extract from text '''[str_sign]->''', if not exist, use try catch.
    return code_blocks[0]


# extract prompt from specificed file
def pure_set_prompt(system_file, query_file):
    """
    return the string of two prompt files
    """
    sys_prompt, user_prompt = "", ""
    sys_prompt_file, user_prompt_file = system_file, query_file
    with open(cfg.PROMPT_POSITION + "//" + sys_prompt_file, "r", encoding="UTF-8") as f:
        for idx, line in enumerate(f):
            sys_prompt = sys_prompt + line
    with open(
        cfg.PROMPT_POSITION + "//" + user_prompt_file, "r", encoding="UTF-8"
    ) as f:
        for idx, line in enumerate(f):
            user_prompt = user_prompt + line
    return sys_prompt, user_prompt


def set_optimization_path(max_attempts, result_path):
    os.makedirs(result_path + f"//optimization_time_{cfg.MAX_ATTEMPTS-max_attempts+1}")
    return result_path + f"//optimization_time_{cfg.MAX_ATTEMPTS-max_attempts+1}"


def read_content_and_lines(path):
    content = ""
    with open(path, "r", encoding="UTF-8") as f:
        for idx, line in enumerate(f):
            content = content + line
    with open(path, "r", encoding="UTF-8") as f:
        optimized_points_number = len(f.readlines())
    return content, optimized_points_number


def read_content(path):
    content = ""
    try:
        with open(path, "r", encoding="UTF-8") as f:
            for idx, line in enumerate(f):
                content = content + line
        return content
    except:
        return None


def read_lines_to_array(file_path) -> list:
    lines = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            lines.append(line.rstrip("\n"))
    return lines


# write content to target file
def write_code_to_file(content, target_file):
    with open(target_file, "w", encoding="utf-8") as f:
        f.write(content)


def write_code_to_file_a(content, target_file):
    with open(target_file, "w", encoding="utf-8") as f:
        f.write(content)


def clear_file(target_file):
    open(target_file, "w").close()


def copy_the_running_file(file_names, original_path, target_path):
    for i in range(0, len(file_names)):
        shutil.copy(original_path + "//" + file_names[i], target_path)


def extract_ratio(text):
    match = re.search(r"\$ratio:([\d.]+)x?\$", text)  # 匹配浮点数
    if match:
        ratio = float(match.group(1))
        return ratio  # 输出 16.54
    else:
        return None


def extract_category(text):
    categories = re.findall(r"\$category:([^$]+)\$", text)
    return categories


def check_validation_result(text):
    if "$acceptable$" in text:
        return "accptable"
    elif "$not_acceptable$" in text:
        return "inacceptable"
    return None


def check_speedup_ratio(ratio):
    if ratio <= 0:
        return None
    else:
        if ratio <= cfg.BASE_SPEEDUP - cfg.UNCONSPICOUS_RATE:
            return "slower"
        elif ratio <= cfg.BASE_SPEEDUP + cfg.UNCONSPICOUS_RATE:
            return "unconspicous"
        else:
            return "quicker"


def show_all_result(result):
    best_index = -1
    ratio_all = []
    for i in range(0, len(result)):
        if result[i]["optimization success"] != False:
            logging.info(
                f"optimization {i+1}, status: successful, ratio: {str(result[i]['optimization success'])}"
            )
            ratio_all.append(result[i]["optimization success"])
            continue
        if result[i]["speed not quicker"] != False:
            logging.info(
                f"optimization {i+1}, status: not quicker, ratio: {str(result[i]['speed not quicker'])}"
            )
            ratio_all.append(result[i]["speed not quicker"])
            continue
        if result[i]["fail_feasibility"]:
            logging.error(
                f"optimization {i+1}, status: fail to pass feasibility check "
            )
            ratio_all.append(-1)
            continue
        if result[i]["fail_result"]:
            logging.error(f"optimization {i+1}, status: fail to optimize")
            ratio_all.append(-1)
            continue
    if max(ratio_all) != -1:
        best_index = ratio_all.index(max(ratio_all))
    return ratio_all, best_index + 1


def split_python_functions(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = r"(async\s+def\s+\w+\([^)]*\):.*?(?=\n\s*(?:async\s+def|def|$))|def\s+\w+\([^)]*\):.*?(?=\n\s*(?:async\s+def|def|$)))"

    main_pattern = (
        r'if\s+__name__\s*==\s*[\'"]__main__[\'"]\s*:.*?(?=\n\s*(?:async\s+def|def)|\Z)'
    )
    main_match = re.search(main_pattern, content, re.DOTALL)

    # 获取其他内容（从原内容中移除所有函数）
    other_content = content
    for func in functions:
        other_content = other_content.replace(func, "")

    if main_match:
        main_block = main_match.group(0)

        other_content = other_content.replace(main_block, "")
    functions = re.findall(pattern, content, re.DOTALL)
    return functions, other_content.strip()


def split_python_functions(file_path):

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    function_pattern = r"(async\s+def\s+\w+\([^)]*\):.*?(?=\n\s*(?:async\s+def|def|if\s+__name__|$))|def\s+\w+\([^)]*\):.*?(?=\n\s*(?:async\s+def|def|if\s+__name__|$)))"
    main_pattern = r'(if\s+__name__\s*==\s*[\'"]__main__[\'"]\s*:.*?(?=\n\s*$))'
    functions = re.findall(function_pattern, content, re.DOTALL)
    main_blocks = re.findall(main_pattern, content, re.DOTALL)
    other_content = content
    for func in functions:
        other_content = other_content.replace(func, "")

    return functions, main_blocks, other_content.strip()


if __name__ == "__main__":
    a = extract_category("$category:vectorization$")
    print(a)
