import sys
from pathlib import Path

root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))

import function.general_function as gf
import function.database_function as df
import variables.config as cfg
import modules.data_conclusion.write_speedup as write_speedup


def into_database_loo(all_optmization_points, all_category):
    ratio_optimized_code = gf.extract_ratio(
        gf.read_content(cfg.DB_ABLATION_PATH + "//code_validation_llm_response.txt")
    )
    ratio_all_loo = df.record_speedup_ratio(
        cfg.DB_ABLATION_PATH + "//ablation_experiments//loo",
        len(all_optmization_points),
    )
    write_speedup.write_speedup_one_point_loo(
        all_optmization_points, all_category, ratio_all_loo, ratio_optimized_code
    )
    return None


def into_database_loi(all_optmization_points, all_category):
    ratio_all_loi = df.record_speedup_ratio(
        cfg.DB_ABLATION_PATH + "//ablation_experiments//loi",
        len(all_optmization_points),
    )
    write_speedup.write_speedup_one_point_loi(
        all_optmization_points, all_category, ratio_all_loi
    )
    return ratio_all_loi


if __name__ == "__main__":
    # resp = upc.update_to_category(
    #     "conclude_into_category_sys.txt",
    #     "conclude_into_category_query.txt",
    #     "D://llm-opt-code-new//alg_all//wmmse_result_2026_07_30_12_21_42deepseek-v4-pro//optimization_time_3//ablation_experiments",
    # )
    # print(resp)

    ratio_optimized_code = gf.extract_ratio(
        gf.read_content(cfg.DB_ABLATION_PATH + "//code_validation_llm_response.txt")
    )
    print(ratio_optimized_code)
