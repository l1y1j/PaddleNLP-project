import gzip
import json

def convert_humaneval(input_file, output_file):
    with gzip.open(input_file, "rt", encoding="utf-8") as f_in, \
         open(output_file, "w", encoding="utf-8") as f_out:
        
        for line in f_in:
            data = json.loads(line)
            
            # src：题目（函数签名+注释）
            src = f"请完成如下函数实现：\n{data['prompt'].strip()}\n"

            # tgt：标准答案
            tgt = data.get("canonical_solution", "").strip()

            # 每一行写一个 json 对象
            f_out.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")

    print(f"转换完成！输出文件：{output_file}")

if __name__ == "__main__":
    input_file = "/home/linyujie/data_dir/human_eval/HumanEval.jsonl.gz"
    output_file = "/home/linyujie/data_dir/human_eval/HumanEval_lora.jsonl"
    convert_humaneval(input_file, output_file)
