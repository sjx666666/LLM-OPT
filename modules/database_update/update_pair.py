import sys
from pathlib import Path

root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))

import logging
import function.general_function as gf
import function.database_function as df
import variables.config as cfg
import modules.data_conclusion.write_speedup as write_speedup


def update_database_pair(all_optimization_points, all_category, all_loi_ratio):
    pair_arr = df.record_speedup_ratio_pair(
        cfg.DB_ABLATION_PATH + "//ablation_experiments//pair", all_loi_ratio
    )
    write_speedup.write_speedup_pair(
        all_optimization_points, all_category, all_loi_ratio, pair_arr
    )
    return None

