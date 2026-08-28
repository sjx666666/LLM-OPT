import sys
from pathlib import Path
root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))
import pymysql
import variables.config as cfg
import logging

def upsert_category(category_name):
    conn = None
    try:
        conn = pymysql.connect(**cfg.DB_CONFIG)
        with conn.cursor() as cursor:
            # 注意：这里将 time 初始值设为 0
            sql = """
                INSERT INTO `category` (`category`, `time`)
                VALUES (%s, %s)
                ON DUPLICATE KEY UPDATE `time` = `time` + 1
            """
            cursor.execute(sql, (category_name, 0))
            affected_rows = cursor.rowcount
            conn.commit()
            if affected_rows == 1:
                logging.info(f"new category: {category_name}")
            elif affected_rows == 2:
                logging.info(f"update category: {category_name}")
            elif affected_rows == 0:
                logging.error(f"category: {category_name}")
            else:
                logging.error(f"unknown: {affected_rows}")
    except pymysql.MySQLError as e:
        if conn:
            conn.rollback()
    finally:
        if conn:
            conn.close()
            
def get_category_names():
    conn = None
    try:
        conn = pymysql.connect(**cfg.DB_CONFIG)
        with conn.cursor() as cursor:
            cursor.execute("SELECT `category` FROM `category`")
            return [row[0] for row in cursor.fetchall()]
    except pymysql.MySQLError as e:
        return []
    finally:
        if conn:
            conn.close()
            