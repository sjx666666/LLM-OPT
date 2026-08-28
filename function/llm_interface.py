from pathlib import Path
import sys
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))
import concurrent.futures
import llm_api.proxy as prx
import llm_api.local_ollama as ola
import variables.config as cfg


def call_llm(sys_prompt, user_prompt, model_name=cfg.MODEL_NAME, api_key=cfg.API_KEY):
    """
    call llm and get result
    """
    gpt_interface = prx.Factory(model_name, api_key)  # initial the llm function
    # gpt_interface = Factory("qwen3-max", "sk-5f3d6ab5443d453c881e21057743a481")
    gpt_interface.set_sys_conv(sys_prompt)
    gpt_interface.add_user_conv(user_prompt)  # set the prompt
    result = gpt_interface.predict()  # get the result
    return result

def call_llm_general(sys_prompt, user_prompt, model_name=cfg.MODEL_NAME, api_key=cfg.API_KEY):
    """
    call llm and get result
    """
    gpt_interface = prx.Factory(model_name, api_key)  # initial the llm function
    # gpt_interface = Factory("qwen3-max", "sk-5f3d6ab5443d453c881e21057743a481")
    gpt_interface.set_sys_conv(sys_prompt)
    gpt_interface.add_user_conv(user_prompt)  # set the prompt
    result = gpt_interface.predict()  # get the result
    return result


def multi_thread_request(sys_prompt, user_prompt, max_workers):
    results = [None] * len(user_prompt)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(call_llm, sys_prompt, prompt): idx
            for idx, prompt in enumerate(user_prompt)
        }
        for future in concurrent.futures.as_completed(future_to_index):
            idx = future_to_index[future]
            try:
                result = future.result()
                results[idx] = result
            except Exception as e:
                results[idx] = {"error": str(e)}
    return results


if __name__=="__main__":
    sys_prompt = "You are a helpful assistant."
    user_prompts = [
        "What is the capital of France?",
        "What is the capital of China?",
        "What is the capital of USA?"
    ]

    responses = multi_thread_request(sys_prompt, user_prompts, max_workers=3)
    for i in range(0,len(responses)):
        print(responses[i])