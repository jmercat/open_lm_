import argparse
import glob
import multiprocessing
import os
import pandas as pd
from functools import partial


def process_to_json(input_file, output_base_dir):
    print("Processing", input_file)
    df = pd.read_parquet(input_file)
    ext_folder = input_file.split("/")[-2]
    filename = input_file.split("/")[-1].split(".")[0] + ".jsonl"
    output_dir = os.path.join(output_base_dir, ext_folder)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    df.to_json(output_path, orient="records", lines=True)
    print("Saved to", output_path)
    return output_path


def main(input_files, output_dir, num_workers):
    process_to_json_partial = partial(process_to_json, output_base_dir=output_dir)

    input_files = [glob.glob(input_file) for input_file in input_files]
    input_files = [x for y in input_files for x in y]

    with multiprocessing.Pool(num_workers) as pool:
        pool.map(process_to_json_partial, input_files)
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-files", type=str, nargs="+")
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Where to store the wikipedia .jsonl file",
    )
    parser.add_argument("--num-workers", type=int, default=32)

    args = parser.parse_args()
    main(args.input_files, args.output_dir, args.num_workers)
