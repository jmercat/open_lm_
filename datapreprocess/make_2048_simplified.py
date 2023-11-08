from multiprocessing import Pool
import jsonlines
import glob
import tiktoken
import os
import threading
from webdataset import ShardWriter
import random
import time
import boto3
import io
import zstandard as zstd
from contextlib import contextmanager
import argparse
from pathlib import Path
from transformers import GPTNeoXTokenizerFast
from datetime import timedelta

from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)

from queue import Queue
from functools import partial

# ========================================
# =           Global variables           =
# ========================================

QUEUE_MAX = 10_000
BUFFER_MIN = 100_000
BUFFER_MAX = 200_000
CHUNK_SIZE = 2048 + 1
SHARD_SIZE = 8192
SLEEP_TIME = 1

S3_BASE = os.environ.get("S3_BASE")

EOT_TOKEN = "<|endoftext|>"


# ================================================
# =           Utility functions                  =
# ================================================
def write_to_shard(chunks, shard_writer):
    for idx, chunk in enumerate(chunks):
        shard_writer.write({"__key__": f"{idx:012d}", "txt": str(chunk)})


def upload_to_s3_and_remove(fname):
    """Uploads file to s3 and removes it from local file system"""
    fname_split = fname.split("/")
    s3_path = S3_BASE + fname_split[-2] + "/" + fname_split[-1]
    cmd = f"aws s3 cp {fname} {s3_path} && rm {fname}"
    print("COMMAND:", cmd)
    os.system(cmd)


@contextmanager
def get_item_reader(file_name):
    """Creates iterator for reading .jsonl files, .parquet files, or Zstd compressed .jsonl files"""

    if file_name.endswith(".jsonl"):
        with jsonlines.open(file_name) as reader:
            yield reader
    elif file_name.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("Please install pyarrow to read parquet files")
        pf = pq.read_table(file_name)
        yield pf.to_pylist()
    else:
        dctx = zstd.ZstdDecompressor()
        with open(file_name, "rb") as compressed_file:
            with dctx.stream_reader(compressed_file) as reader:
                with io.TextIOWrapper(reader, encoding="utf-8") as text_reader:
                    with jsonlines.Reader(text_reader) as jsonl_reader:
                        yield jsonl_reader


def get_num_tokens(file_name, data_field):
    """Returns number of tokens in file"""
    num_tokens = 0
    with get_item_reader(file_name) as item_reader:
        for item in item_reader:
            num_tokens += len(item[data_field].split())
        print(f"Num Tokens: {file_name:>80} -> {num_tokens:>10}.", end="\r", flush=True)
    return num_tokens


def process_files(
    file_list,
    enc,
    my_id,
    output_dir,
    data_field,
    num_workers,
    total_num_tokens,
    upload_to_s3=False,
):
    shard_writer = get_shard_writer(my_id, output_dir)
    remaining_tokens = []
    chunks = []
    text_tokens_in_shard = 0
    text_tokens_processed = 0
    shard_start_time = time.time()
    for file_name in file_list:
        print("Processing", file_name)
        with get_item_reader(file_name) as item_reader:
            for item in item_reader:
                string = item[data_field]
                num_tokens = len(string.split())
                text_tokens_in_shard += num_tokens
                text_tokens_processed += num_tokens
                try:
                    tokens = remaining_tokens + enc(string + EOT_TOKEN)
                    remaining_tokens = []
                except:
                    print("Failed to encode string.")
                    continue

                for i in range(0, len(tokens), CHUNK_SIZE):
                    chunk = tokens[i : i + CHUNK_SIZE]
                    if len(chunk) < CHUNK_SIZE:
                        remaining_tokens = chunk
                    else:
                        chunks.append(chunk)

                        if len(chunks) == SHARD_SIZE:
                            write_to_shard(chunks, shard_writer)
                            if upload_to_s3:
                                upload_to_s3_and_remove(shard_writer.fname)

                            chunks = []
                            time_for_shard = time.time() - shard_start_time

                            if my_id == 0:
                                print("shards / s", num_workers / time_for_shard)
                                print(
                                    "tokens / s",
                                    num_workers
                                    * SHARD_SIZE
                                    * CHUNK_SIZE
                                    / time_for_shard,
                                )
                                print(
                                    "hours req for 1.2T tokens",
                                    timedelta(
                                        seconds=1_200_000_000_000
                                        / (
                                            num_workers
                                            * SHARD_SIZE
                                            * CHUNK_SIZE
                                            / time_for_shard
                                        )
                                    ),
                                )
                                print(
                                    f"hours to completion ({total_num_tokens} tokens): {timedelta(seconds=(total_num_tokens - text_tokens_processed) / (num_workers * text_tokens_in_shard / time_for_shard))}"
                                )
                                text_tokens_in_shard = 0
                            shard_start_time = time.time()
    return my_id, file_list


def get_shard_writer(my_id, output_dir):
    output_directory = f"{output_dir}/{CHUNK_SIZE - 1}-v1/{my_id}"
    os.makedirs(output_directory, exist_ok=True)
    return ShardWriter(
        os.path.join(output_directory, "shard-%07d.tar"), maxcount=SHARD_SIZE
    )


def tokenize_eleutherai(string, tokenizer):
    return tokenizer(string).input_ids


def maybe_shard_input_files(input_files, num_workers, output_dir, data_field="text"):
    print(
        "All the data is in a single file. Might split it into multiple files for faster tokenization."
    )
    num_tokens = 0
    num_items = 0
    with get_item_reader(input_files[0]) as item_reader:
        for item in item_reader:
            string = item[data_field]
            num_tokens += len(string.split())
            num_items += 1
            print(
                f"Counting:: Num items: {num_items} | Num tokens: {num_tokens}",
                end="\r",
                flush=True,
            )
        print()

    if num_items < 100_000:
        print(f"The file is too small. Num Items: {num_items}. Not splitting it.")
        num_workers = 1
        return input_files, num_workers

    num_shards = 2 * num_workers
    print(f"Splitting the file into {num_shards} shards.")
    new_input_files = []
    tokens_per_shard = num_tokens // num_shards
    sharded_input_directory = f"{output_dir}/sharded"
    os.makedirs(sharded_input_directory, exist_ok=True)

    with get_item_reader(input_files[0]) as item_reader:
        tokens_this_file = 0
        worker_idx = 0

        sharding_file = f"{sharded_input_directory}/{worker_idx}.jsonl"
        writer = jsonlines.open(sharding_file, mode="w")
        new_input_files.append(sharding_file)
        for idx, item in enumerate(item_reader):
            print(
                f"Writing to item # {idx}/{num_items} ({idx*100//num_items}%) to {sharding_file}",
                end="\r",
                flush=True,
            )
            tokens_this_file += len(item[data_field].split())
            writer.write(item)
            if tokens_this_file > tokens_per_shard:
                worker_idx += 1
                tokens_this_file = 0
                writer.close()

                sharding_file = f"{sharded_input_directory}/{worker_idx}.jsonl"
                writer = jsonlines.open(sharding_file, mode="w")
                new_input_files.append(sharding_file)
        print()
        writer.close()
    input_files = new_input_files
    return input_files, num_workers


# =========================================================
# =           Main function + Argument parsing            =
# =========================================================


def main(
    input_files,
    output_dir,
    tokenizer="EleutherAI/gpt-neox-20b",
    num_workers=32,
    upload_to_s3=False,
    data_field="text",
):
    os.makedirs(f"{output_dir}/tars-{CHUNK_SIZE - 1}-v1", exist_ok=True)

    input_files = [glob.glob(input_file) for input_file in input_files]
    input_files = [x for y in input_files for x in y]

    if len(input_files) == 1:
        input_files, num_workers = maybe_shard_input_files(
            input_files, num_workers, output_dir
        )

    # Shuffle the input files
    random.shuffle(input_files)

    print("Input files", input_files)

    if len(input_files) < num_workers:
        num_workers = len(input_files)
        print(f"Number of workers reduced to {num_workers}.")

    enc = GPTNeoXTokenizerFast.from_pretrained("EleutherAI/gpt-neox-20b")

    tokenize = partial(tokenize_eleutherai, tokenizer=enc)

    jobs = []
    get_num_tokens_partial = partial(get_num_tokens, data_field=data_field)
    with Pool(num_workers) as pool:
        num_tokens_per_file = pool.map(get_num_tokens_partial, input_files)
        pool.terminate()
    total_num_tokens = sum(num_tokens_per_file)
    print()
    print(f"Total number of text tokens: {total_num_tokens}", flush=True)

    per_worker_num_tokens = total_num_tokens // num_workers
    print(f"Approx. number of tokens per worker: {per_worker_num_tokens}")

    file_splits = []
    tokens_per_workers = []
    current_split = []
    worker_idx = 0
    cumulative_num_tokens_for_worker = 0
    for file_idx, num_tokens in enumerate(num_tokens_per_file):
        current_split.append(input_files[file_idx])
        cumulative_num_tokens_for_worker += num_tokens
        if cumulative_num_tokens_for_worker > per_worker_num_tokens:
            worker_idx += 1
            file_splits.append(current_split)
            tokens_per_workers.append(cumulative_num_tokens_for_worker)
            current_split = []
            cumulative_num_tokens_for_worker = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for i, worker_items in enumerate(file_splits):
            # process_files(worker_items, tokenize, i, output_dir, data_field, num_workers, upload_to_s3)
            jobs.append(
                executor.submit(
                    process_files,
                    worker_items,
                    tokenize,
                    i,
                    output_dir,
                    data_field,
                    num_workers,
                    total_num_tokens,
                    upload_to_s3,
                )
            )

        for job in as_completed(jobs):
            my_id, file_list = job.result()
            print(
                f"Worker {my_id} finished processing {len(file_list)} with {tokens_per_workers[my_id]}."
            )
        print("All workers finished processing files.")
        executor.shutdown(wait=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-files", type=str, nargs="+")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tokenizer", type=str, default="EleutherAI/gpt-neox-20b")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--upload-to-s3", action="store_true")
    parser.add_argument("--data-field", type=str, default="text")

    args = parser.parse_args()

    main(
        args.input_files,
        args.output_dir,
        args.tokenizer,
        args.num_workers,
        args.upload_to_s3,
        args.data_field,
    )
