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

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait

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

S3_BASE = os.environ.get('S3_BASE')

EOT_TOKEN = "<|endoftext|>"



# ================================================
# =           Utility functions                  =
# ================================================

def write_to_shard(chunks, shard_writer):
    for idx, chunk in enumerate(chunks):
        shard_writer.write({"__key__": f"{idx:012d}", "txt": str(chunk)})

def upload_to_s3_and_remove(fname):
    """ Uploads file to s3 and removes it from local file system """
    fname_split = fname.split('/')
    s3_path = S3_BASE + fname_split[-2] + '/' + fname_split[-1]
    cmd = f'aws s3 cp {fname} {s3_path} && rm {fname}'
    print('COMMAND:', cmd)
    os.system(cmd)


@contextmanager
def get_item_reader(file_name):
    """ Creates iterator for reading .jsonl files, .parquet files, or Zstd compressed .jsonl files """
    
    if file_name.endswith('.jsonl'):
        with jsonlines.open(file_name) as reader:
            yield reader
    elif file_name.endswith('.parquet'):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError('Please install pyarrow to read parquet files')
        pf = pq.read_table(file_name)
        yield pf.to_pylist()
    else:
        dctx = zstd.ZstdDecompressor()
        with open(file_name, 'rb') as compressed_file:
            with dctx.stream_reader(compressed_file) as reader:
                with io.TextIOWrapper(reader, encoding='utf-8') as text_reader:
                    with jsonlines.Reader(text_reader) as jsonl_reader:
                        yield jsonl_reader

def pop_random(els):
    """ O(1) way to pop an element randomly from a list
        NOT THREAD SAFE!!! (so make sure we have a lock enabled)
        (also mutates the order of the list, but that's okay)
    """
    random_idx = random.randint(0, len(els) - 1)
    els[-1], els[random_idx] = els[random_idx], els[-1]
    return els.pop()



# ======================================================
# =           Processor/Consumer Subprocess            =
# ======================================================
# These get called in a threaded way


def process_file(file_name, enc, data_field):
    print('Processing', file_name)
    with get_item_reader(file_name) as item_reader:
        for item in item_reader:
            string = item[data_field]
            try:
                tokens = remaining_tokens + enc(string) + [EOT_TOKEN]
                remaining_tokens = []
            except:
                print('Failed to encode string.')
                continue

            for i in range(0, len(tokens), CHUNK_SIZE):
                chunk = tokens[i:i + CHUNK_SIZE]
                if len(chunk) < CHUNK_SIZE:
                    remaining_tokens = chunk
                else:
                    if len(buffer) > BUFFER_MAX:
                        time.sleep(1)
                        continue

                    if buffer_lock.locked():
                        if len(queue) < QUEUE_MAX:
                            queue.append(chunk)
                        else:
                            time.sleep(1)
                    else:
                        if queue:
                            dump_queue_to_buffer()
                        with buffer_lock:
                            buffer.append(chunk)

def process_files(file_list, enc, my_id, output_dir, data_field, num_workers, upload_to_s3=False):
    shard_writer = get_shard_writer(my_id, output_dir)
    remaining_tokens = []
    chunks = []
    shard_start_time = time.time()
    for file_name in file_list:
        print('Processing', file_name)
        with get_item_reader(file_name) as item_reader:
            for item in item_reader:
                string = item[data_field]
                try:
                    tokens = remaining_tokens + enc(string) + [EOT_TOKEN]
                    remaining_tokens = []
                except:
                    print('Failed to encode string.')
                    continue

                for i in range(0, len(tokens), CHUNK_SIZE):
                    chunk = tokens[i:i + CHUNK_SIZE]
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
                                print('shards / s', num_workers / time_for_shard)
                                print('tokens / s', num_workers * SHARD_SIZE * CHUNK_SIZE / time_for_shard)
                                print('hours req for 1.2T tokens', 1_200_000_000_000 / (num_workers * SHARD_SIZE * CHUNK_SIZE / time_for_shard) / 3600)
                            shard_start_time = time.time()
    return my_id, file_list

def get_shard_writer(my_id, output_dir):
    output_directory = f"{output_dir}/{CHUNK_SIZE - 1}-v1/{my_id}"
    os.makedirs(output_directory, exist_ok=True)
    return ShardWriter(os.path.join(output_directory, "shard-%07d.tar"), maxcount=SHARD_SIZE)

def tokenize_eleutherai(string, tokenizer):
    return tokenizer(string).input_ids

# =========================================================
# =           Main function + Argument parsing            =
# =========================================================

def main(input_files, output_dir, tokenizer="EleutherAI/gpt-neox-20b", num_workers=32, upload_to_s3=False, data_field="text"):

    process_fct = process_files

    os.makedirs(f"{output_dir}/tars-{CHUNK_SIZE - 1}-v1", exist_ok=True)
    
    input_files = [glob.glob(input_file) for input_file in input_files]
    input_files = [x for y in input_files for x in y]

    # Shuffle the input files
    random.shuffle(input_files)

    print('Input files', input_files)

    enc = GPTNeoXTokenizerFast.from_pretrained("EleutherAI/gpt-neox-20b")
    
    tokenize = partial(tokenize_eleutherai, tokenizer=enc)

    if len(input_files)/2 < num_workers:
        num_workers = len(input_files)//2

    files_per_worker = len(input_files) // num_workers
    jobs = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for i in range(num_workers):
            start = i * files_per_worker
            end = (i + 1) * files_per_worker if i < num_workers - 1 else len(input_files)

            jobs.append(executor.submit(process_fct, input_files[start:end], tokenize, i, output_dir, data_field, num_workers, upload_to_s3))

        for job in as_completed(jobs):
            my_id, file_list = job.result()
            print(f'Worker {my_id} finished processing {len(file_list)} files.')
        wait(jobs)
        print('All workers finished processing files.')
        executor.shutdown(wait=True)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-files", type=str, nargs="+")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tokenizer", type=str, default="EleutherAI/gpt-neox-20b")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--upload-to-s3", action='store_true')
    parser.add_argument("--data-field", type=str, default="text")

    args = parser.parse_args()    

    main(args.input_files, args.output_dir, args.tokenizer, args.num_workers, args.upload_to_s3, args.data_field)