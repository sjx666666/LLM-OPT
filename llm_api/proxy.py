import time
import openai
import time
from openai import OpenAI
from volcenginesdkarkruntime import Ark
from tenacity import retry, wait_random_exponential, stop_after_attempt
import os
import json

DEFAULT_SYS_PROMPT = "You are a helpful agent."

PROXY_MODEL = ["gpt-5.5", "gemini-3.1-pro-preview-vertex"]
DEEPSEEK_MODEL = ["deepseek-v4-pro"]
qwen_model = ["qwen-max", "qwen3-32b", "qwen3-coder-plus"]
doubao_model = ["doubao-seed-1-8-251228"]


@retry(wait=wait_random_exponential(min=1, max=40), stop=stop_after_attempt(3))
def chat_completion_request(
    key,
    messages,
    model="gpt-4o-mini",
    functions=None,
    function_call=None,
    stop=None,
    **args,
):
    if model in DEEPSEEK_MODEL:
        max_tokens=384000
    if model in PROXY_MODEL:
        max_tokens=128000
    json_data = {
        "model": model,
        "messages": messages,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "max_tokens":max_tokens,
        **args,
    }
    # print(json_data)
    if stop is not None:
        json_data.update({"stop": stop})
    if functions is not None:
        json_data.update({"functions": functions})
    if function_call is not None:
        json_data.update({"function_call": function_call})

    try:
        if model in PROXY_MODEL:
            client = OpenAI(
                api_key="", base_url=""
            )
            openai_response = client.chat.completions.create(
                **json_data,
                temperature=0.1,
                extra_body={"reasoning": {"effort": "low"}}
                # extra_body={"chat_template_kwargs": {"enable_thinking": False}}
            )
            response_dict = openai_response.model_dump()
            response_json = json.dumps(response_dict, ensure_ascii=False, indent=2)
            json_data = json.loads(str(response_json))
            # print(openai_response)
            return json_data

        if model in DEEPSEEK_MODEL:
            openai_client = openai.OpenAI(
                base_url="",
                api_key="",
            )
            # openai_client=openai.OpenAI(base_url="https://api.deepseek.com/v3.2_speciale_expires_on_20251215",api_key="sk-7c6c7865127347198ab3327cf03e83f2")
            openai_response = openai_client.chat.completions.create(
                **json_data,
                temperature=0.1,
                # extra_body={"chat_template_kwargs": {"enable_thinking": False}}
            )
            response_dict = openai_response.model_dump()
            response_json = json.dumps(response_dict, ensure_ascii=False, indent=2)
            json_data = json.loads(str(response_json))
            # print(openai_response)
            return json_data

        if model in doubao_model:
            client = Ark(
                base_url="",
                api_key="",
            )
            openai_response = client.chat.completions.create(
                **json_data,
                temperature=0.1,
                thinking={
                    "type": "enabled",  # 使用深度思考能力
                },
            )
            response_dict = openai_response.model_dump()
            response_json = json.dumps(response_dict, ensure_ascii=False, indent=2)
            json_data = json.loads(str(response_json))
            # print(openai_response)
            return json_data
    except Exception as e:
        print("Unable to generate ChatCompletion response")
        print(f"OpenAI calling Exception: {e}")
        return e


class Factory:
    def __init__(self, model="deepseek-chat", openai_key="", thinking=False):
        self.model = model
        self.conversation_history = [{"role": "system", "content": DEFAULT_SYS_PROMPT}]
        self.openai_key = openai_key
        self.thinking = thinking
        self.TRY_TIME = 6
        self.time = time.time()

    def add_conv(self, conv):
        self.conversation_history.append(conv)

    def set_key(self, openai_key):
        self.openai_key = openai_key

    def set_sys_conv(self, sys_prompt):
        self.conversation_history = [{"role": "system", "content": sys_prompt}]

    def add_user_conv(self, user_prompt):
        message = {"role": "user", "content": user_prompt}
        self.conversation_history.append(message)

    def set_default_conv(self):
        self.conversation_history = [{"role": "system", "content": ""}]

    def change_conv(self, conv):
        self.conversation_history = conv

    def clear_conv(self):
        # print(self.conversation_history)
        self.conversation_history = [{"role": "system", "content": DEFAULT_SYS_PROMPT}]

    def predict(self, **gpt_args):
        self.time = time.time()
        for _ in range(self.TRY_TIME):
            if _ != 0:
                time.sleep(30)
            json_data = chat_completion_request(
                self.openai_key,
                self.conversation_history,
                self.model,
                self.thinking,
                **gpt_args,
            )
            try:
                self.conversation_history.append(
                    {
                        "role": "assistant",
                        "content": json_data["choices"][0]["message"]["content"],
                    }
                )
                return json_data["choices"][0]["message"]["content"]
            except BaseException as e:
                print(f"Parsing Exception: {repr(e)}. Try again.")
                if json_data is not None:
                    print(f"OpenAI return: {json_data}")

    def predict_fun(self, **gpt_args):
        # print(gpt_args)
        self.time = time.time()
        for _ in range(self.TRY_TIME):
            if _ != 0:
                time.sleep(15)
            json_data = chat_completion_request(
                self.openai_key, self.conversation_history, **gpt_args
            )
            try:
                # self.conversation_history.append({"role": "assistant", "content": json_data["choices"][0]["message"]["content"]})
                return json_data["choices"][0]["message"]["function_call"]
            except BaseException as e:
                print(f"Parsing Exception: {repr(e)}. Try again.")
                if json_data is not None:
                    print(f"OpenAI return: {json_data}")

