#!/bin/bash

# === CONFIG ===
SOURCE_DIR="/home/barakat/Desktop/trading/test-claude/latest"
DEST_DIR="gdrive:Colab Notebooks/projects/algo-trading"
FILTER_FILE="$SOURCE_DIR/.rclonefilter"

# === PREPARE FILTER FILE ===
# Convert .gitignore into rclone filter rules
# Each entry in .gitignore is turned into an exclude (- ...)
# You can add extra excludes if needed.
rm -f "$FILTER_FILE"
if [[ -f "$SOURCE_DIR/.gitignore" ]]; then
    while IFS= read -r line || [ -n "$line" ]; do
        # Skip comments and empty lines
        [[ -z "$line" || "$line" =~ ^# ]] && continue
        
        # Add trailing slash for directories if not present and it's a directory pattern
        if [[ "$line" =~ /$ || "$line" =~ /\*\*?$ || "$line" =~ /$ ]]; then
            # It's already a directory pattern with trailing slash or glob
            echo "- $line" | sed 's|/\(\*\*\?\|\*\?$\)|/|' >> "$FILTER_FILE"
        else
            # Check if it's a directory that exists
            if [ -d "$SOURCE_DIR/$line" ]; then
                echo "- $line/" >> "$FILTER_FILE"
            else
                echo "- $line" >> "$FILTER_FILE"
            fi
        fi
    done < "$SOURCE_DIR/.gitignore"
fi

# Always ignore the .git folder and .gitignore
echo "- .git/**" >> "$FILTER_FILE"
echo "- .gitignore" >> "$FILTER_FILE"

# === INITIAL SYNC ===
echo "Starting initial sync..."
rclone sync "$SOURCE_DIR" "$DEST_DIR" \
    --delete-during --verbose \
    --filter-from "$FILTER_FILE"

# === WATCH FOR CHANGES ===
echo "Watching for changes in $SOURCE_DIR..."
inotifywait -m -r -e modify,create,delete,move "$SOURCE_DIR" | while read -r; do
    echo "Change detected, syncing..."
    rclone sync "$SOURCE_DIR" "$DEST_DIR" \
        --delete-during --verbose \
        --filter-from "$FILTER_FILE"
    echo "Synchronization complete at $(date)"
done
