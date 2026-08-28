import sys
from pathlib import Path
root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))
import logging

import variables.config as cfg
import function.general_function as gf
import function.llm_interface as llm_interface
import modules.data_conclusion.into_category as into_category
            
def update_to_category(sys_prompt_file, query_file, path):
    optimized_points = gf.read_lines_to_array(path + "//optimized_points.txt")
    sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
    all_user_prompt = []
    for i in range(0, len(optimized_points)):
        sys_prompt, user_prompt = gf.pure_set_prompt(sys_prompt_file, query_file)
        user_prompt = user_prompt.replace("$optimized_point$", optimized_points[i])
        all_user_prompt.append(user_prompt)

    all_category = into_category.get_category_names()
    text_replace = ""
    for i in range(0, len(all_category)):
        text_replace = text_replace + all_category[i]
        if i != len(all_category) - 1:
            text_replace = text_replace + ",\n"
    sys_prompt = sys_prompt.replace("$category$", text_replace)

    category_response = llm_interface.multi_thread_request(
        sys_prompt, all_user_prompt, cfg.MAX_WORKERS
    )
    new_category=[]
    for i in range(0, len(category_response)):
        belong_category = gf.extract_category(category_response[i])
        new_category.append(belong_category[0])
    return new_category, optimized_points

def update_category_to_database(category_response):
    for i in range(0, len(category_response)):
        belong_category = gf.extract_category(category_response[i])
        into_category.upsert_categoryupsert_category(belong_category)
        logging.info(str(i) + f" done! category: {belong_category}")

# if __name__=="__main__":
    # all_category=get_category_names()
    # print(all_category)
    
    # upsert_category("Numerical Stability")
    # upsert_category("Convergence Control")
    # upsert_category("Linear Algebra Refactoring")
    # upsert_category("Caching")
    # upsert_category("Memory Reuse")
    # upsert_category("Precomputation")
    # upsert_category("Data Layout")
    # upsert_category("Vectorization")
