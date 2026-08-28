import logging
import datetime
import os

import variables.config as cfg
import modules.database_update.update_category as upc
import modules.database_update.update_single as ups
import modules.database_update.update_pair as upp
import modules.data_conclusion.into_category as into_category

if __name__ == "__main__":
    current_date = datetime.datetime.today()
    date_string = current_date.strftime("%Y_%m_%d_%H_%M_%S")
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(
                f"D://llm-opt-code-new//database_log//{date_string}.log"
            ),
            logging.StreamHandler(),
        ],
    )
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sub_dirs = [name for name in os.listdir(cfg.DB_ABLATION_PATH + "//ablation_experiments") 
            if os.path.isdir(os.path.join(cfg.DB_ABLATION_PATH + "//ablation_experiments", name))]
    # update the category
    all_category, all_optmization_points = upc.update_to_category(
        "conclude_into_category_sys.txt",
        "conclude_into_category_query.txt",
        cfg.DB_ABLATION_PATH + "//ablation_experiments",
    )
    for i in range(0, len(all_category)):
        into_category.upsert_category(all_category[i])

    # using loo experiments
    if cfg.DB_IF_LOO and 'loo' in sub_dirs:
        ups.into_database_loo(all_optmization_points, all_category)
    # using loo experiments
    if cfg.DB_IF_LOI and 'loi' in sub_dirs:
        ratio_all_loi = ups.into_database_loi(all_optmization_points, all_category)
        # pair base on the loi to see the combination effect
        if cfg.DB_IF_PAIR and 'pair' in sub_dirs:
            upp.update_database_pair(
                all_optmization_points, all_category, ratio_all_loi
            )
