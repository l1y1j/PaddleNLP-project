import os
import csv
import json

def convert_csv_to_jsonl(input_dir, output_file):
    with open(output_file, "w", encoding="utf-8") as out_f:
        # 遍历目录下的所有 csv 文件
        for filename in os.listdir(input_dir):
            if not filename.endswith(".csv"):
                continue
            file_path = os.path.join(input_dir, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader)  # 跳过表头
                for row in reader:
                    if len(row) < 6:
                        continue
                    question, A, B, C, D, answer = row[:6]
                    
                    # 构造 src
                    src = (
                        f"问题：{question}\n"
                        f"A. {A}\n"
                        f"B. {B}\n"
                        f"C. {C}\n"
                        f"D. {D}\n"
                        "答案："
                    )

                    # 构造 tgt
                    ans_map = {"A": A, "B": B, "C": C, "D": D}
                    tgt = f"{answer}. {ans_map.get(answer, '')}"

                    out_f.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    input_dir = "/home/linyujie/data_dir/mmlu/dev"
    output_file = "/home/linyujie/data_dir/mmlu/mmlu_dev.jsonl"
    convert_csv_to_jsonl(input_dir, output_file)
    print(f"转换完成！输出文件：{output_file}")
