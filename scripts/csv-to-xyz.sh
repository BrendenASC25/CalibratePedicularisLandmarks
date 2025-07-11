#!/bin/bash

# Usage: ./csv2xyz.sh input.csv output.xyz

INPUT="$1"
OUTPUT="$2"

if [[ -z "$INPUT" || -z "$OUTPUT" ]]; then
    echo "Usage: $0 input.csv output.xyz"
    exit 1
fi

# Detect delimiter: comma or tab
HEADER_LINE=$(head -n 1 "$INPUT")
if [[ "$HEADER_LINE" == *$'\t'* ]]; then
    DELIM=$'\t'
else
    DELIM=','
fi

# Get the first non-header line to detect numeric columns
DATA_LINE=$(tail -n +2 "$INPUT" | head -n 1)

# Detect numeric columns
NUMERIC_COLS=()
IFS="$DELIM" read -ra FIELDS <<< "$DATA_LINE"
for i in "${!FIELDS[@]}"; do
    val="${FIELDS[i]}"
    if [[ "$val" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
        NUMERIC_COLS+=("$i")
    fi
done

# Require exactly 3 numeric columns
if (( ${#NUMERIC_COLS[@]} < 3 )); then
    echo "Error: fewer than 3 numeric columns found."
    exit 1
fi

# Take the *last* three numeric columns, in case index is first
NUMERIC_COLS=("${NUMERIC_COLS[@]: -3}")

# Process the CSV and write XYZ
{
    tail -n +2 "$INPUT" | while IFS="$DELIM" read -ra LINE; do
        OUT=()
        for idx in "${NUMERIC_COLS[@]}"; do
            OUT+=("${LINE[idx]}")
        done
        echo "${OUT[*]}"
    done
} > "$OUTPUT"

echo "Wrote XYZ file with columns: ${NUMERIC_COLS[*]} → $OUTPUT"
