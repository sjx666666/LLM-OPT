import sys
from pathlib import Path

root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))
import pymysql
import variables.config as cfg
import function.general_function as gf
import modules.database_update.update_category as upc
import modules.database_update.update_single as ups
import modules.data_conclusion.into_category as into_category
import logging


def write_speedup_one_point_loo(
    optimized_points, optimized_category, ratio, optimized_ratio
):
    conn = None
    for i in range(0, len(optimized_points)):
        try:
            if ratio[i] == -1:
                logging.error(f"loo time{i+1} fail")
                continue
            conn = pymysql.connect(**cfg.DB_CONFIG)
            with conn.cursor() as cursor:
                sql = f"""INSERT INTO `llmopt`.`ablation_loo` (`point`, `category`, `loo_speedup_ratio`,`optimization_speedup_ratio`) 
                            VALUES ('{optimized_points[i]}', '{optimized_category[i]}', {ratio[i]},{optimized_ratio})
                        """
                cursor.execute(sql)
                conn.commit()
                logging.info(f"loo time{i+1} done, category: {optimized_category[i]}")
        except pymysql.MySQLError as e:
            if conn:
                conn.rollback()
                logging.error(e)
        if conn:
            conn.close()
    return None


def write_speedup_one_point_loi(optimized_points, optimized_category, ratio):
    conn = None
    for i in range(0, len(optimized_points)):
        try:
            if ratio[i] == -1:
                logging.error(f"loo time{i+1} fail")
                continue
            conn = pymysql.connect(**cfg.DB_CONFIG)
            with conn.cursor() as cursor:
                sql = f"""INSERT INTO `llmopt`.`ablation_loi` (`point`, `category`, `loi_speedup_ratio`) 
                            VALUES ('{optimized_points[i]}', '{optimized_category[i]}', {ratio[i]})
                        """
                cursor.execute(sql)
                conn.commit()
            logging.info(f"loi time{i+1} done, category: {optimized_category[i]}")
        except pymysql.MySQLError as e:
            if conn:
                conn.rollback()
                logging.error(e)
        if conn:
            conn.close()
    return None


def write_speedup_pair(
    optimized_point_all, optimized_category_all, ratio_all, ratio_combination_all
):
    conn = None
    for point1 in range(0, len(optimized_category_all)):
        for point2 in range(point1 + 1, len(optimized_category_all)):
            if (
                ratio_all[point1] == -1
                or ratio_all[point2] == -1
                or ratio_combination_all[point1][point2] == -1
            ):
                logging.error(f"pair {point1+1}{point2+1} fail")
                continue
            try:
                conn = pymysql.connect(**cfg.DB_CONFIG)
                with conn.cursor() as cursor:
                    sql = f"""INSERT INTO llmopt.ablation_pair (point1, point2, category1, category2, speedup_point1, speedup_point2, speedup_point_combination)
                            VALUES('{optimized_point_all[point1]}','{optimized_point_all[point2]}','{optimized_category_all[point1]}','{optimized_category_all[point2]}',{ratio_all[point1]},{ratio_all[point2]},{ratio_combination_all[point1][point2]})
                           """
                    cursor.execute(sql)
                    conn.commit()
                logging.info(f"pair {point1+1}{point2+1} done, category: {optimized_category_all[point1]} and {optimized_category_all[point2]}")
            except pymysql.MySQLError as e:
                if conn:
                    conn.rollback()
                    logging.error("error:" + str(e))
            if conn:
                conn.close()
    return None


if __name__ == "__main__":
    all_category, all_optmization_points = upc.update_to_category(
        "conclude_into_category_sys.txt",
        "conclude_into_category_query.txt",
        cfg.DB_ABLATION_PATH + "//ablation_experiments",
    )
    ratio_all = ups.record_speedup_ratio(
        cfg.DB_ABLATION_PATH + "//ablation_experiments//loo",
        len(all_optmization_points),
    )
    ratio_optimized_code = gf.extract_ratio(
        gf.read_content(cfg.DB_ABLATION_PATH + "//code_validation_llm_response.txt")
    )
    print(all_category)
    
    print(all_optmization_points)
    print(ratio_all)
    for i in range(0, len(all_category)):
        into_category.upsert_category(all_category[i])
    write_speedup_one_point_loo(
        all_optmization_points, all_category, ratio_all, ratio_optimized_code
    )
