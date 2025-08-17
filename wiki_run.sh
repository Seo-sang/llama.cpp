#!/bin/bash

for i in {0..617}; do
    filename="./wikitext-103/tests/output_$i.txt"

    if [ -f "$filename" ]; then
        ./my-tokenize-sim -m Llama-2-7B-Chat-GGUF/llama-2-7b-chat.Q4_0.gguf -f $filename
    else
        echo "$filename doesn't exist."
    fi
done