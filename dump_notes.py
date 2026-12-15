#!/usr/bin/env python3
import json

# Configuration Constants
JSON_FILE = 'notes_output.json'  # Path to your notes JSON
THRESHOLD = 0.6                  # Importance threshold (0.0–1.0)
TOP_X = 100                      # Maximum number of top notes per category to output

# Helper to format a single note in human-like style
# Returns a human-friendly formatted string for a single note
# without indentation or importance, just quote, context, usefulness
def format_note_human(note):
    quote = note.get('quote', '').strip()
    context = note.get('context', '').strip()
    usefulness = note.get('usefulness', '').strip()
    return (f"• “{quote}”\n"
            f"Context: {context}\n"
            f"Usefulness: {usefulness}")

# Main processing: filter by threshold, select top X by importance, group and format by category
def main():
    with open(JSON_FILE, encoding='utf-8') as f:
        data = json.load(f)

    # Iterate through each section (omit section header in output)
    for files in data.values():
        # Collect and group notes by category after filtering
        notes_by_category = {}
        for passages in files.values():
            for entry in passages:
                for note in entry.get('notes', []):
                    imp = note.get('importance', 0)
                    if imp > THRESHOLD:
                        cat = note.get('category', 'Uncategorized')
                        notes_by_category.setdefault(cat, []).append(note)

        # Print grouped notes with decorated category headers and limit to top X per category
        for category, notes in notes_by_category.items():
            print(f"===== Category: {category} =====")
            print()
            # Sort notes by descending importance and take top X
            top_notes = sorted(notes, key=lambda n: n.get('importance', 0), reverse=True)[:TOP_X]
            for note in top_notes:
                print(format_note_human(note))
                print()  # blank line between notes

        # Print summary counts per category of notes actually outputted
        if notes_by_category:
            print("Note counts by category:")
            for category, notes in notes_by_category.items():
                count = min(len(notes), TOP_X)
                plural = 's' if count != 1 else ''
                print(f"{category}: {count} note{plural}")

if __name__ == "__main__":
    main()
