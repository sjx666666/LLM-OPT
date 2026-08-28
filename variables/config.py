import os
from dotenv import load_dotenv

load_dotenv()

# api key and name
API_KEY = os.getenv("API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-v4-pro")
API_KEY_DEEP = os.getenv("API_KEY_DEEP", "")
MODEL_NAME_DEEP = os.getenv("MODEL_NAME_DEEP", "deepseek-v4-pro")
IF_USE_PROXY = False

# position
BASE_POSITION = ""
ALG_ALL_POSTION = BASE_POSITION + "//alg_all"
PROMPT_POSITION = BASE_POSITION + "//prompt_revised"
ALG_POSITION = ALG_ALL_POSTION + "//cd"
ALG_FILE = ALG_POSITION + "//original_code.py"
INTERPRETATION_POSITION = BASE_POSITION + "//.venv//Scripts//python.exe"

# variables
MAX_ATTEMPTS = 3
MAX_OPTIMIZE_ATTEMPTS = 3
MAX_CODE_FIX_ATTEMPTS = 5
MAX_ABLATION_EXPERIMENTS = 2
MAX_ABLATION_CODE_FIX_ATTEMPTS = 3
ABLATION_MODE = {"loo": True, "loi": True, "pair": True}
EXECUTION_TIME_TOLERATE_RATE = 5
MAX_EXECUTION_SECOND = 200
TOLERATE_RATE = 0.01
BASE_SPEEDUP = 1
UNCONSPICOUS_RATE = 0.02
ORIGINAL_CODE_EXECUTION_TIME = 3
OPTIMIZATION_VALIDATION_CHECK_TIME = ORIGINAL_CODE_EXECUTION_TIME
ABLATION_VALIDATION_CHECK_TIME = ORIGINAL_CODE_EXECUTION_TIME

# ablation experiments
ABLATION_EXPERIMENTS_TARGET = ""
ABLATION_EXPERIMENTS_PATH = ""
ABLATION_EXPERIMENTS_LOO = ""
ABLATION_EXPERIMENTS_LOI = ""
ABLATION_EXPERIMENTS_PAIR = ""

# function
IF_FEEDBACK = True
IF_FEASIBILITY = False
IF_ABLATION_EXPERIMENTS = True
IF_MUTIL_THREAD = True
MAX_WORKERS = 8

# dynamic
PATH_ROOT = ""
PATH_WRITE = ""

# record
MUTIPLE_INFORMATION = {
    "total_fix_times": 0,
    "not_acceptable_times": 0,
    "acceptable_but_not_quicker_times": 0,
    "successful_optimization_times": 0,
    "far_better": 0,
    "total_optimization_attempts": 0,
    "total_understanding_attempts": 0,
    "total_execution_time": 0,
}

# db config and db variables
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "1234",
    "database": "llmopt",
}

DB_ABLATION_PATH = "D://llm-opt-code-new//alg_all//fp_alg_result_2026_08_04_15_22_41gpt-5.5//optimization_time_3"

DB_IF_LOI = True
DB_IF_PAIR = True
