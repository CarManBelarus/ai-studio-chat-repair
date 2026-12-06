# Google AI Studio Chat Optimizer & Repair Tool

`optimize_aistudio_chat.py` is a Python CLI utility for diagnosing, cleaning, and repairing oversized or broken Google AI Studio conversation export files (`chunkedPrompt` JSON).

## Features

- **Token & Size Diagnostics:** Reports total file size, chunk count, summed `tokenCount`, top-7 heaviest chunks by byte size, top-5 chunks by reported `tokenCount`, oversized text warnings (`> 100,000` characters), and attached Google Drive file references.
- **Metadata & Bloat Removal:**
  - Strips internal reasoning chunks (`isThought`) and thought parts (`thought` / `isThought` inside `parts`).
  - Removes `thoughtSignature` fields at both chunk and `parts` levels.
  - Removes search and grounding metadata (`grounding`, `groundingMetadata`, `urlContextMetadata`, `citationMetadata`, `citations`, `searchEntryPoint`).
  - Removes inline base64 media payloads (`inlineImage`, `inlineAudio`, `inlineVideo`, `inlineFile`, `inlineData`) at top-level and inside `parts`.
  - Deduplicates `text` vs `parts` content (preserving `executableCode` and `codeExecutionResult` blocks) and clears `chunkedPrompt.pendingInputs`.
  - Merges consecutive chunks of the same role and deduplicates identical consecutive turns.
- **Recovery & Size Reduction Options:** Supports dropping broken trailing turns (`--drop-last`), truncating oversized individual messages (`--max-msg-chars`), trimming middle turns to fit a token budget (`--max-tokens`), stripping Google Drive references (`--drop-drive-refs`), and overriding the target model in `runSettings` (`--model`).

## Requirements

- Python 3 (uses Python standard library only: `argparse`, `copy`, `json`, `sys`, `pathlib`, `typing`).

## Usage

```bash
python optimize_aistudio_chat.py <input_file> [options]
```

### Arguments & Options

| Option | Description |
| --- | --- |
| `input_file` | Path to the Google AI Studio conversation file (`.json` or extensionless file exported via Google Drive). |
| `-o`, `--out-dir` | Output directory for generated files (defaults to the directory of `input_file`). |
| `--max-tokens` | Approximate token budget. Keeps the initial exchange (if `<= 40%` of the budget) and the latest turns, omitting middle messages. |
| `--max-msg-chars` | Truncates individual messages exceeding `N` characters (retains 60% head and 40% tail). |
| `--drop-last` | Removes the last `N` turns (default: `0`). Useful when a conversation fails on the final response. |
| `--drop-drive-refs` | Removes Google Drive file references (`driveDocument`, `driveImage`, `driveAudio`, `driveVideo`, `driveFile`) from the repaired JSON. |
| `--model` | Overrides `runSettings.model` in the repaired JSON (for example, `models/gemini-2.5-flash`). |

### Examples

Basic repair and diagnostics:

```bash
python optimize_aistudio_chat.py chat_export.json
```

Drop the last broken turn, limit individual messages to 30,000 characters, and fit within ~120,000 estimated tokens:

```bash
python optimize_aistudio_chat.py chat_export.json --drop-last 1 --max-msg-chars 30000 --max-tokens 120000
```

Save outputs to a separate folder and switch the model in `runSettings`:

```bash
python optimize_aistudio_chat.py chat_export -o ./repaired --model models/gemini-2.5-flash
```

## Output Files

For an input file named `<base_name>` (without `.json` extension if present), the script writes up to three UTF-8 files:

1. `<base_name>_for_new_chat.md` — Clean Markdown conversation history ready to paste or import into a new chat.
2. `<base_name>_system_instruction.txt` — Extracted `systemInstruction` text (created only if a system instruction is present).
3. `<base_name>_repaired.json` — Cleaned native Google AI Studio JSON containing `runSettings`, `systemInstruction`, and `chunkedPrompt`.

> Note: Console diagnostic messages and generated Markdown section headers are currently localized in Russian.