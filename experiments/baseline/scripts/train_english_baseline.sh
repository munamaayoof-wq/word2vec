#!/bin/bash

set -e

# Compile the original Word2Vec implementation
make

# Download and extract the English corpus
if [ ! -f text8 ]; then
    wget https://mattmahoney.net/dc/text8.zip -O text8.zip
    unzip -o text8.zip
fi

# Train the English baseline model
time ./word2vec \
    -train text8 \
    -output vectors.bin \
    -cbow 1 \
    -size 200 \
    -window 8 \
    -negative 25 \
    -hs 0 \
    -sample 1e-4 \
    -threads 2 \
    -binary 1 \
    -iter 15
