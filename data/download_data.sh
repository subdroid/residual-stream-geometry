#!/bin/bash

PWD=$(pwd)
src_folder="$PWD/src"
de_en_file="$src_folder/de-en.tgz"
cs_en_file="$src_folder/cs-en.tgz"
fr_en_file="$src_folder/fr-en.tgz"
sv_en_file="$src_folder/sv-en.tgz"
mkdir -p "$src_folder"

# Download Europarl datasets
if [ ! -f "$de_en_file" ]; then
    echo "Downloading German-English Europarl dataset"
    curl -o "$src_folder/de-en.tgz" https://www.statmt.org/europarl/v7/de-en.tgz
    tar -zxvf "$src_folder/de-en.tgz" -C "$PWD"
    echo "German-English Europarl dataset downloaded"
fi

if [ ! -f "$cs_en_file" ]; then
    echo "Downloading Czech-English Europarl dataset"
    curl -o "$src_folder/cs-en.tgz" https://www.statmt.org/europarl/v7/cs-en.tgz
    tar -zxvf "$src_folder/cs-en.tgz" -C "$PWD"
    echo "Czech-English Europarl dataset downloaded"
fi

if [ ! -f "$fr_en_file" ]; then
    echo "Downloading French-English Europarl dataset"
    curl -o "$src_folder/fr-en.tgz" https://www.statmt.org/europarl/v7/fr-en.tgz
    tar -zxvf "$src_folder/fr-en.tgz" -C "$PWD"
    echo "French-English Europarl dataset downloaded"
fi

if [ ! -f "$sv_en_file" ]; then
    echo "Downloading Swedish-English Europarl dataset"
    curl -o "$src_folder/sv-en.tgz" https://www.statmt.org/europarl/v7/sv-en.tgz
    tar -zxvf "$src_folder/sv-en.tgz" -C "$PWD"
    echo "Swedish-English Europarl dataset downloaded"
fi

echo "LiveCodeBench data is fetched via HuggingFace datasets during preprocessing."
echo "Run: python scripts/preprocess.py"
