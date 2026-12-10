import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def main():
    source = Path("final_pretrained_equations.csv")
    output = Path("final_selected_equations_constopt.csv")

    selected = pd.read_csv(source)
    source_rows = selected["source_row"].astype(int)
    if source_rows.duplicated().any():
        raise ValueError("输入 CSV 的 source_row 有重复值")

    if output.exists() and output.stat().st_size > 0:
        previous = pd.read_csv(output)
        completed = set(previous["source_row"].astype(int))
        results = previous.to_dict("records")
    else:
        completed = set()
        results = []

    with TemporaryDirectory() as temp_dir:
        row_output = Path(temp_dir) / "optimized_row.csv"

        for source_row in source_rows:
            if source_row in completed:
                continue

            run_id = f"test_row_{source_row:05d}"
            observations = Path("data") / f"test_data_on_{run_id}.pickle"
            if not observations.is_file():
                raise FileNotFoundError(f"缺少原实验的观测轨迹：{observations}")

            subprocess.run(
                [
                    sys.executable, "screen_pretrain_knowledge_eq.py",
                    "--case_name", run_id,
                    "--dim", "1",
                    "--selected_csv", str(source),
                    "--source_row", str(source_row),
                    "--selected_output", str(row_output),
                ],
                check=True,
            )

            results.extend(pd.read_csv(row_output).to_dict("records"))
            pd.DataFrame(results).to_csv(output, index=False, encoding="utf-8-sig")
            print(f"已完成 source_row={source_row}", flush=True)


if __name__ == "__main__":
    main()