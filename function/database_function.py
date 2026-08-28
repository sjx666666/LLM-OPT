import function.general_function as gf


def record_speedup_ratio(path, points_number):
    all_ratio = []
    for i in range(0, points_number):
        llm_response = gf.read_content(
            path + f"//code_validation_llm_response{i+1}.txt"
        )
        if "$acceptable$" in llm_response:
            ratio = gf.extract_ratio(llm_response)
            all_ratio.append(ratio)
        else:
            all_ratio.append(-1)
    return all_ratio


def record_speedup_ratio_pair(path, loi_ratio):
    rows, cols = len(loi_ratio), len(loi_ratio)
    arr_pair = [[0 for _ in range(cols)] for _ in range(rows)]
    for i in range(0, len(loi_ratio)):
        arr_pair[i][i] = loi_ratio[i]
    for point1 in range(0, len(loi_ratio)):
        for point2 in range(point1 + 1, len(loi_ratio)):
            llm_response = gf.read_content(
                path + f"//code_validation_llm_response{point1+1}{point2+1}.txt"
            )
            if "$acceptable$" in llm_response:
                ratio = gf.extract_ratio(llm_response)
                arr_pair[point1][point2] = ratio
                arr_pair[point2][point1] = ratio
            else:
                arr_pair[point1][point2] = -1
                arr_pair[point2][point1] = -1
    return arr_pair

if __name__=="__main__":
    arr_pair=record_speedup_ratio_pair("D://llm-opt-code-new//alg_all//fp_alg_result_2026_07_30_13_42_07deepseek-v4-pro//optimization_time_3//ablation_experiments//pair",
                              [0,0,0,0,0,0])
    print(arr_pair)
    