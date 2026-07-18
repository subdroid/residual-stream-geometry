import glob
import os
import re
import json

data_fol = os.path.join(os.path.dirname(os.getcwd()), "data")

pairs = {}

for file in glob.glob(os.path.join(data_fol, "europarl*")):
    file_name_split = file.split("/")[-1].split(".")
    if file_name_split[1] not in pairs:
        pairs[file_name_split[1]] = {}
    file_content = open(file, "r").readlines()
    pairs[file_name_split[1]][file_name_split[-1]] = file_content

processed_dict = {}

for language_pair in pairs.keys():
    processed_dict[language_pair] = {}
    lang_pair = pairs[language_pair]
    langs = list(lang_pair.keys())
    l1, l2 = lang_pair[langs[0]], lang_pair[langs[1]]
    lang1, lang2 = langs[0], langs[1]
    processed_dict[language_pair][lang1] = []
    processed_dict[language_pair][lang2] = []
    if len(l1) == len(l2):
        for i in range(len(l1)):
            lang1_data = l1[i]
            lang2_data = l2[i]
            lang1_remove_punc = re.sub(r'[^\w\s]', '', lang1_data)[:-1]
            lang2_remove_punc = re.sub(r'[^\w\s]', '', lang2_data)[:-1]
            if len(lang1_remove_punc.split()) < 10 or len(lang2_remove_punc.split()) < 10:
                continue
            else:
                processed_dict[language_pair][lang1].append(lang1_remove_punc)
                processed_dict[language_pair][lang2].append(lang2_remove_punc)

processed_data_file = os.path.join(data_fol, "processed_data_europarl.json")
with open(processed_data_file, "w") as f:
    json.dump(processed_dict, f, indent=4, ensure_ascii=False)


import random
from datasets import load_dataset

SAMPLES_PER_DIFFICULTY = 50
SEED = 42

lcb = load_dataset("bzantium/livecodebench", "release_v6", split="test")

by_difficulty = {}
for item in lcb:
    diff = item["difficulty"]
    by_difficulty.setdefault(diff, []).append(item)

rng = random.Random(SEED)
coding_data = []
for diff in sorted(by_difficulty):
    pool = by_difficulty[diff]
    rng.shuffle(pool)
    for item in pool[:SAMPLES_PER_DIFFICULTY]:
        coding_data.append({
            "question_id": item["question_id"],
            "question_title": item["question_title"],
            "question_content": item["question_content"],
            "difficulty": item["difficulty"],
            "platform": item["platform"],
            "starter_code": item["starter_code"],
            "public_test_cases": item["public_test_cases"],
            "metadata": item["metadata"],
        })

processed_coding_data_file = os.path.join(data_fol, "processed_coding_data.json")
with open(processed_coding_data_file, "w") as f:
    json.dump(coding_data, f, indent=4, ensure_ascii=False)
print(f"Wrote {len(coding_data)} LiveCodeBench problems to {processed_coding_data_file}")