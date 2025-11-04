import re

def extract_loss_from_log(log_path, output_path="loss_values.txt"):
    """
    从训练日志中提取每一步的平均损失（loss），并写入一个新文件（带标题）。

    参数:
        log_path (str): 日志文件路径
        output_path (str): 输出文件路径，默认写到当前目录下 loss_values.txt
    """
    pattern = re.compile(r"Step\s+(\d+)\s+完成，平均损失[:：]\s*([0-9.]+)")
    results = []

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                step, loss = match.groups()
                results.append((int(step), float(loss)))

    if not results:
        print("❌ 未在日志中找到任何 '平均损失' 信息，请检查日志格式。")
        return

    results.sort(key=lambda x: x[0])

    with open(output_path, "w", encoding="utf-8") as out:
        out.write("step\tloss\n")  # ✅ 添加标题行
        for step, loss in results:
            out.write(f"{step}\t{loss}\n")

    print(f"✅ 共提取 {len(results)} 条 loss 记录，已保存到：{output_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python extract_loss_from_log.py <log文件路径> [输出文件路径]")
        sys.exit(1)

    log_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "loss_values.txt"

    extract_loss_from_log(log_path, output_path)
