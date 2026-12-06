#!/usr/bin/env python3
"""
Оптимизатор и ремонтник файлов диалога Google AI Studio (JSON).
- Показывает точную диагностику: куда ушли миллионы токенов.
- Удаляет мысли (isThought / thought), thoughtSignature, HTML-мусор поиска (grounding),
  дублирование text/parts, битые/пустые чанки и base64-блобы.
- Сохраняет:
    1) *_for_new_chat.md         — чистый диалог для импорта в новый чат
    2) *_system_instruction.txt  — системный промпт
    3) *_repaired.json           — починенный нативный JSON AI Studio
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DRIVE_KEYS = ("driveDocument", "driveImage", "driveAudio", "driveVideo", "driveFile")
INLINE_KEYS = ("inlineImage", "inlineAudio", "inlineVideo", "inlineFile", "inlineData")
GROUNDING_KEYS = (
    "grounding",
    "groundingMetadata",
    "urlContextMetadata",
    "citationMetadata",
    "citations",
    "searchEntryPoint",
)
KNOWN_CHUNK_KEYS = {
    "text",
    "role",
    "parts",
    "tokenCount",
    "createTime",
    "finishReason",
    "isThought",
    "thinkingBudget",
    "thoughtSignature",
    "branchParent",
    "branchChildren",
    *DRIVE_KEYS,
    *INLINE_KEYS,
    *GROUNDING_KEYS,
}


def json_byte_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} МБ"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} КБ"
    return f"{num_bytes} Б"


def estimate_tokens(text: str) -> int:
    """Грубая оценка токенов для смешанного русско-английского текста."""
    if not text:
        return 0
    non_ascii = sum(1 for c in text if ord(c) > 127)
    ascii_chars = len(text) - non_ascii
    return max(1, int(non_ascii / 2.3 + ascii_chars / 3.8))


def extract_system_instruction(data: Dict[str, Any]) -> str:
    si = data.get("systemInstruction")
    if isinstance(si, str):
        return si.strip()
    if isinstance(si, dict):
        if isinstance(si.get("text"), str):
            return si["text"].strip()
        if isinstance(si.get("parts"), list):
            parts_txt = [
                p["text"]
                for p in si["parts"]
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            ]
            return "".join(parts_txt).strip()
    return ""


def truncate_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.6)
    tail = max_chars - head
    omitted = len(text) - head - tail
    return (
        f"{text[:head]}\n\n"
        f"[... обрезано {omitted:,} символов для экономии токенов ...]\n\n"
        f"{text[-tail:]}"
    )


def analyze_and_clean_chunks(chunks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    stats: Dict[str, Any] = {
        "total_chunks": len(chunks),
        "thought_chunks_count": 0,
        "thought_chunks_bytes": 0,
        "thought_parts_bytes": 0,
        "thought_sig_bytes": 0,
        "inline_media_count": 0,
        "inline_media_bytes": 0,
        "grounding_bytes": 0,
        "dup_parts_bytes": 0,
        "unknown_heavy_bytes": 0,
        "unknown_heavy_keys": {},
        "reported_tokens_sum": 0,
        "drive_refs_all": [],
        "chunk_profiles": [],
        "long_text_warnings": [],
    }

    cleaned_items: List[Dict[str, Any]] = []

    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue

        role = chunk.get("role", "unknown")
        create_time = chunk.get("createTime", "")
        reported_tc = int(chunk.get("tokenCount") or 0)
        stats["reported_tokens_sum"] += reported_tc
        raw_bytes = json_byte_size(chunk)

        tags: List[str] = []
        is_thought_chunk = bool(chunk.get("isThought"))

        # 1. Grounding / Search HTML metadata
        for gk in GROUNDING_KEYS:
            if gk in chunk and chunk[gk]:
                gbytes = json_byte_size(chunk[gk])
                stats["grounding_bytes"] += gbytes
                tags.append(f"{gk}({fmt_size(gbytes)})")

        # 2. Top-level thoughtSignature
        if isinstance(chunk.get("thoughtSignature"), str):
            ts_bytes = len(chunk["thoughtSignature"].encode("utf-8"))
            stats["thought_sig_bytes"] += ts_bytes
            tags.append(f"thoughtSig({fmt_size(ts_bytes)})")

        # 3. Unknown heavy fields (future AI Studio features / agent blobs)
        for k, v in chunk.items():
            if k not in KNOWN_CHUNK_KEYS and v:
                ubytes = json_byte_size(v)
                if ubytes > 2048:
                    stats["unknown_heavy_bytes"] += ubytes
                    stats["unknown_heavy_keys"][k] = stats["unknown_heavy_keys"].get(k, 0) + ubytes
                    tags.append(f"unknown:{k}({fmt_size(ubytes)})")

        # 4. Google Drive references
        drive_refs: List[Dict[str, Any]] = []
        for dk in DRIVE_KEYS:
            val = chunk.get(dk)
            if isinstance(val, dict) and val.get("id"):
                ref = {
                    "type": dk,
                    "id": val["id"],
                    "tokenCount": reported_tc,
                    "chunk_idx": idx,
                    "url": f"https://drive.google.com/open?id={val['id']}",
                }
                drive_refs.append(ref)
                stats["drive_refs_all"].append(ref)
                tags.append(f"{dk}")

        # 5. Top-level inline base64 media
        inline_refs: List[Dict[str, Any]] = []
        for ik in INLINE_KEYS:
            val = chunk.get(ik)
            if isinstance(val, dict) and val:
                ibytes = json_byte_size(val)
                stats["inline_media_count"] += 1
                stats["inline_media_bytes"] += ibytes
                mime = val.get("mimeType", "binary")
                inline_refs.append({"type": ik, "mimeType": mime, "bytes": ibytes})
                tags.append(f"{ik}:{mime}({fmt_size(ibytes)})")

        # 6. Inspect parts & extract text
        parts = chunk.get("parts")
        text_from_parts: List[str] = []
        has_thought_parts = False

        if isinstance(parts, list) and parts:
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if isinstance(p.get("thoughtSignature"), str):
                    ts_bytes = len(p["thoughtSignature"].encode("utf-8"))
                    stats["thought_sig_bytes"] += ts_bytes
                    tags.append(f"part.thoughtSig({fmt_size(ts_bytes)})")
                if p.get("thought") or p.get("isThought"):
                    has_thought_parts = True
                    if not is_thought_chunk:
                        stats["thought_parts_bytes"] += json_byte_size(p)
                    continue

                for ik in INLINE_KEYS:
                    val = p.get(ik)
                    if isinstance(val, dict) and val:
                        ibytes = json_byte_size(val)
                        stats["inline_media_count"] += 1
                        stats["inline_media_bytes"] += ibytes
                        mime = val.get("mimeType", "binary")
                        inline_refs.append({"type": f"part.{ik}", "mimeType": mime, "bytes": ibytes})
                        tags.append(f"part.{ik}:{mime}({fmt_size(ibytes)})")

                if isinstance(p.get("text"), str) and p["text"]:
                    text_from_parts.append(p["text"])

                exec_code = p.get("executableCode")
                if isinstance(exec_code, dict) and exec_code.get("code"):
                    lang = str(exec_code.get("language", "")).lower()
                    text_from_parts.append(f"\n```{lang}\n{exec_code['code']}\n```\n")

                exec_res = p.get("codeExecutionResult")
                if isinstance(exec_res, dict) and exec_res.get("output"):
                    text_from_parts.append(
                        f"\n```text\n[Результат выполнения кода]\n{exec_res['output']}\n```\n"
                    )

        clean_text = ""
        if is_thought_chunk:
            stats["thought_chunks_count"] += 1
            stats["thought_chunks_bytes"] += raw_bytes
            tags.append("isThought")
        else:
            joined_parts = "".join(text_from_parts).strip()
            raw_text = chunk.get("text", "") if isinstance(chunk.get("text"), str) else ""
            if joined_parts:
                clean_text = joined_parts
                if raw_text:
                    stats["dup_parts_bytes"] += len(raw_text.encode("utf-8"))
            elif not has_thought_parts:
                clean_text = raw_text.strip()

        if len(clean_text) > 100_000:
            stats["long_text_warnings"].append((idx, role, len(clean_text), estimate_tokens(clean_text)))

        if not tags:
            tags.append("text" if clean_text else "empty")

        stats["chunk_profiles"].append(
            {
                "idx": idx,
                "role": role,
                "bytes": raw_bytes,
                "reported_tokens": reported_tc,
                "tags": ", ".join(dict.fromkeys(tags))[:80],
            }
        )

        if is_thought_chunk:
            continue

        if clean_text or drive_refs or inline_refs:
            cleaned_items.append(
                {
                    "role": role if role in ("user", "model") else "user",
                    "create_time": create_time,
                    "text": clean_text,
                    "drive_refs": drive_refs,
                    "inline_refs": inline_refs,
                }
            )

    return cleaned_items, stats


def group_into_turns(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Объединяет подряд идущие чанки одной роли в логические ходы и убирает дубли."""
    turns: List[Dict[str, Any]] = []
    for item in items:
        if turns and turns[-1]["role"] == item["role"]:
            cur = turns[-1]
            if item["text"]:
                cur["texts"].append(item["text"])
            cur["drive_refs"].extend(item["drive_refs"])
            cur["inline_refs"].extend(item["inline_refs"])
            if not cur["create_time"] and item["create_time"]:
                cur["create_time"] = item["create_time"]
        else:
            turns.append(
                {
                    "role": item["role"],
                    "create_time": item["create_time"],
                    "texts": [item["text"]] if item["text"] else [],
                    "drive_refs": list(item["drive_refs"]),
                    "inline_refs": list(item["inline_refs"]),
                }
            )

    # Сборка текста и дедупликация идентичных подряд идущих ходов
    deduped: List[Dict[str, Any]] = []
    for t in turns:
        t["text"] = "\n\n".join(t["texts"]).strip()
        del t["texts"]
        if deduped:
            prev = deduped[-1]
            prev_ids = [r["id"] for r in prev["drive_refs"]]
            cur_ids = [r["id"] for r in t["drive_refs"]]
            if prev["role"] == t["role"] and prev["text"] == t["text"] and prev_ids == cur_ids:
                continue
        deduped.append(t)

    return deduped


def apply_token_limit(turns: List[Dict[str, Any]], max_tokens: int) -> Tuple[List[Dict[str, Any]], int]:
    """
    Оставляет первый обмен (начальный контекст) + максимум последних ходов,
    чтобы уложиться в max_tokens.
    """
    turn_costs = [estimate_tokens(t["text"]) + 20 for t in turns]
    if sum(turn_costs) <= max_tokens or len(turns) <= 2:
        return turns, 0

    head_indices: List[int] = []
    used = 0

    # Пытаемся сохранить первую пару (user + model), если она занимает <= 40% бюджета
    initial_end = 2 if (len(turns) >= 2 and turns[0]["role"] == "user" and turns[1]["role"] == "model") else 1
    initial_cost = sum(turn_costs[:initial_end])
    if initial_cost <= max_tokens * 0.4:
        head_indices = list(range(initial_end))
        used += initial_cost

    # Набираем с конца самые свежие ходы
    tail_indices: List[int] = []
    min_idx = head_indices[-1] + 1 if head_indices else 0
    for i in range(len(turns) - 1, min_idx - 1, -1):
        cost = turn_costs[i]
        if used + cost <= max_tokens or not tail_indices:
            tail_indices.append(i)
            used += cost
        else:
            break
    tail_indices.reverse()

    kept_set = set(head_indices) | set(tail_indices)
    skipped = len(turns) - len(kept_set)

    result: List[Dict[str, Any]] = [turns[i] for i in head_indices]
    if skipped > 0:
        result.append(
            {
                "role": "user",
                "create_time": "",
                "text": f"[... Пропущено {skipped} промежуточных сообщений для укладывания в лимит ~{max_tokens:,} токенов ...]",
                "drive_refs": [],
                "inline_refs": [],
                "is_marker": True,
            }
        )
    result.extend(turns[i] for i in tail_indices)
    return result, skipped


def build_markdown(turns: List[Dict[str, Any]], has_sys_instruction: bool) -> str:
    lines: List[str] = [
        "# История предыдущего диалога (очищенный импорт из Google AI Studio)",
        "",
        "> Этот файл содержит очищенную историю предыдущего диалога. Внутренние рассуждения модели, "
        "метаданные поиска и бинарные вложения удалены. Используй этот контекст для продолжения работы.",
    ]
    if has_sys_instruction:
        lines.append(
            "> Примечание: системная инструкция сохранена отдельно и задана в System Instructions."
        )
    lines.extend(["", "---", ""])

    for i, t in enumerate(turns, start=1):
        if t.get("is_marker"):
            lines.extend([t["text"], "", "---", ""])
            continue

        role_ru = "Пользователь" if t["role"] == "user" else "Модель"
        ts = t["create_time"][:16].replace("T", " ") if t["create_time"] else ""
        header = f"## Ход {i} — {role_ru}" + (f" ({ts} UTC)" if ts else "")
        lines.append(header)
        lines.append("")

        for ref in t["drive_refs"]:
            tc_info = f" | ~{ref['tokenCount']:,} токенов" if ref["tokenCount"] else ""
            lines.append(f"> [Вложение Google Drive ({ref['type']}): {ref['url']}{tc_info}]")

        for iref in t["inline_refs"]:
            lines.append(
                f"> [Удалённое встроенное медиа ({iref['mimeType']}, {fmt_size(iref['bytes'])})]"
            )

        if t["drive_refs"] or t["inline_refs"]:
            lines.append("")

        if t["text"]:
            lines.append(t["text"])
            lines.append("")

        lines.extend(["---", ""])

    return "\n".join(lines).strip() + "\n"


def build_repaired_json(
    original_data: Dict[str, Any],
    sys_instruction: str,
    turns: List[Dict[str, Any]],
    drop_drive_refs: bool,
    override_model: Optional[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    if "runSettings" in original_data and isinstance(original_data["runSettings"], dict):
        rs = copy.deepcopy(original_data["runSettings"])
        if override_model:
            rs["model"] = override_model
        out["runSettings"] = rs

    if sys_instruction:
        out["systemInstruction"] = {"text": sys_instruction}

    out_chunks: List[Dict[str, Any]] = []
    for t in turns:
        role = t["role"]
        ct = t.get("create_time", "")

        emitted_drive = False
        if not drop_drive_refs and t["drive_refs"]:
            for ref in t["drive_refs"]:
                ch: Dict[str, Any] = {
                    ref["type"]: {"id": ref["id"]},
                    "role": role,
                    "tokenCount": ref["tokenCount"] or 1,
                }
                if ct:
                    ch["createTime"] = ct
                out_chunks.append(ch)
                emitted_drive = True

        text_val = t["text"]
        if not text_val and t["inline_refs"] and not emitted_drive:
            summary = ", ".join(
                f"{ir['mimeType']} ({fmt_size(ir['bytes'])})" for ir in t["inline_refs"]
            )
            text_val = f"[Встроенное медиа удалено при оптимизации: {summary}]"

        if text_val:
            ch = {
                "text": text_val,
                "role": role,
                "tokenCount": estimate_tokens(text_val),
            }
            if role == "model":
                ch["finishReason"] = "STOP"
            if ct:
                ch["createTime"] = ct
            out_chunks.append(ch)

    out["chunkedPrompt"] = {
        "chunks": out_chunks,
        "pendingInputs": [],
    }
    return out


def print_report(
    input_path: Path,
    raw_file_bytes: int,
    pending_bytes: int,
    stats: Dict[str, Any],
    turns: List[Dict[str, Any]],
    md_text: str,
    repaired_json_bytes: int,
    skipped_turns: int,
) -> None:
    print("=" * 72)
    print(f"ДИАГНОСТИКА ФАЙЛА: {input_path.name}")
    print("=" * 72)
    print(f"Исходный размер файла:        {fmt_size(raw_file_bytes)}")
    print(f"Всего чанков в оригинале:     {stats['total_chunks']}")
    print(f"Сумма tokenCount в JSON:      {stats['reported_tokens_sum']:,}")
    print()
    print("--- Куда уходил объём (мусор и тяжёлые поля) ---")
    print(f"  Встроенные медиа (base64):  {fmt_size(stats['inline_media_bytes'])} ({stats['inline_media_count']} шт.)")
    print(f"  Чанки мыслей (isThought):   {fmt_size(stats['thought_chunks_bytes'])} ({stats['thought_chunks_count']} шт.)")
    print(f"  Части мыслей внутри parts:  {fmt_size(stats['thought_parts_bytes'])}")
    print(f"  Подписи thoughtSignature:   {fmt_size(stats['thought_sig_bytes'])}")
    print(f"  Метаданные поиска/HTML:     {fmt_size(stats['grounding_bytes'])}")
    print(f"  Дублирование text + parts:  {fmt_size(stats['dup_parts_bytes'])}")
    print(f"  Черновики pendingInputs:    {fmt_size(pending_bytes)}")
    if stats["unknown_heavy_bytes"]:
        print(f"  Прочие тяжёлые поля:        {fmt_size(stats['unknown_heavy_bytes'])} {stats['unknown_heavy_keys']}")

    # ТОП самых тяжёлых чанков по размеру в байтах
    top_by_bytes = sorted(stats["chunk_profiles"], key=lambda x: x["bytes"], reverse=True)[:7]
    print("\n--- ТОП-7 самых тяжёлых чанков (по размеру в файле) ---")
    for c in top_by_bytes:
        print(
            f"  #{c['idx']:<4} role={c['role']:<5} | {fmt_size(c['bytes']):>10} "
            f"| tokenCount={c['reported_tokens']:>9,} | {c['tags']}"
        )

    # ТОП по заявленному tokenCount
    top_by_tc = sorted(stats["chunk_profiles"], key=lambda x: x["reported_tokens"], reverse=True)[:5]
    if top_by_tc and top_by_tc[0]["reported_tokens"] > 10_000:
        print("\n--- ТОП-5 чанков по заявленному tokenCount ---")
        for c in top_by_tc:
            if c["reported_tokens"] <= 0:
                continue
            print(
                f"  #{c['idx']:<4} role={c['role']:<5} | tokenCount={c['reported_tokens']:>11,} "
                f"| {fmt_size(c['bytes']):>10} | {c['tags']}"
            )

    if stats["long_text_warnings"]:
        print("\n[!] ВНИМАНИЕ: Обнаружены гигантские текстовые сообщения (>100 тыс. символов):")
        for idx, role, length, est_tc in stats["long_text_warnings"]:
            print(f"    Чанк #{idx} ({role}): {length:,} символов (~{est_tc:,} токенов).")
        print("    Совет: при необходимости перезапустите с флагом --max-msg-chars 30000")

    if stats["drive_refs_all"]:
        print(f"\n--- Прикреплённые файлы Google Drive ({len(stats['drive_refs_all'])} шт.) ---")
        for ref in stats["drive_refs_all"]:
            print(
                f"  Чанк #{ref['chunk_idx']:<3} ({ref['type']}): {ref['url']} "
                f"(~{ref['tokenCount']:,} токенов)"
            )

    md_bytes = len(md_text.encode("utf-8"))
    md_tokens = estimate_tokens(md_text)
    print("\n" + "=" * 72)
    print("РЕЗУЛЬТАТ ОПТИМИЗАЦИИ")
    print("=" * 72)
    print(f"Итоговых ходов (сообщений):   {len(turns)}" + (f" (пропущено в середине: {skipped_turns})" if skipped_turns else ""))
    print(f"Чистый Markdown (.md):        {fmt_size(md_bytes)} (~{md_tokens:,} токенов)")
    print(f"Починенный JSON:              {fmt_size(repaired_json_bytes)}")
    if raw_file_bytes > 0:
        ratio = raw_file_bytes / max(1, md_bytes)
        print(f"Сжатие относительно исходника: в {ratio:.1f} раз(а)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оптимизация и восстановление JSON-диалога Google AI Studio."
    )
    parser.add_argument("input_file", help="Путь к файлу диалога из Google AI Studio (JSON или без расширения)")
    parser.add_argument("-o", "--out-dir", default=None, help="Папка для сохранения результатов (по умолчанию рядом с исходником)")
    parser.add_argument("--max-tokens", type=int, default=None, help="Максимальный бюджет токенов (обрежет середину диалога)")
    parser.add_argument("--max-msg-chars", type=int, default=None, help="Обрезать одиночные сообщения длиннее N символов")
    parser.add_argument("--drop-last", type=int, default=0, help="Удалить N последних ходов (если чат сломался на последнем ответе)")
    parser.add_argument("--drop-drive-refs", action="store_true", help="Удалить ссылки на Google Drive из починенного JSON")
    parser.add_argument("--model", default=None, help="Заменить модель в runSettings починенного JSON (например: models/gemini-2.5-flash)")
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.is_file():
        print(f"Ошибка: файл не найден: {input_path}", file=sys.stderr)
        sys.exit(1)

    raw_file_bytes = input_path.stat().st_size

    try:
        with input_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Ошибка: JSON повреждён (строка {e.lineno}, столбец {e.colno}): {e.msg}", file=sys.stderr)
        sys.exit(1)

    chunked_prompt = data.get("chunkedPrompt")
    if not isinstance(chunked_prompt, dict) or not isinstance(chunked_prompt.get("chunks"), list):
        print("Ошибка: не найдена структура chunkedPrompt.chunks. Это точно файл Google AI Studio?", file=sys.stderr)
        sys.exit(1)

    pending_bytes = json_byte_size(chunked_prompt.get("pendingInputs", []))
    sys_instruction = extract_system_instruction(data)
    cleaned_items, stats = analyze_and_clean_chunks(chunked_prompt["chunks"])
    turns = group_into_turns(cleaned_items)

    if args.drop_last > 0:
        turns = turns[:-args.drop_last] if args.drop_last < len(turns) else []

    if args.max_msg_chars:
        for t in turns:
            if t["text"]:
                t["text"] = truncate_middle(t["text"], args.max_msg_chars)

    skipped_turns = 0
    if args.max_tokens:
        turns, skipped_turns = apply_token_limit(turns, args.max_tokens)

    # Имя базового файла (корректно работает и с файлами без расширения с Google Диска)
    base_name = input_path.stem if input_path.suffix.lower() == ".json" else input_path.name
    out_dir = Path(args.out_dir) if args.out_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = out_dir / f"{base_name}_for_new_chat.md"
    sys_path = out_dir / f"{base_name}_system_instruction.txt"
    json_path = out_dir / f"{base_name}_repaired.json"

    md_text = build_markdown(turns, has_sys_instruction=bool(sys_instruction))
    md_path.write_text(md_text, encoding="utf-8")

    if sys_instruction:
        sys_path.write_text(sys_instruction + "\n", encoding="utf-8")

    repaired_obj = build_repaired_json(
        original_data=data,
        sys_instruction=sys_instruction,
        turns=turns,
        drop_drive_refs=args.drop_drive_refs,
        override_model=args.model,
    )
    repaired_str = json.dumps(repaired_obj, ensure_ascii=False, indent=2)
    json_path.write_text(repaired_str, encoding="utf-8")

    print_report(
        input_path=input_path,
        raw_file_bytes=raw_file_bytes,
        pending_bytes=pending_bytes,
        stats=stats,
        turns=turns,
        md_text=md_text,
        repaired_json_bytes=len(repaired_str.encode("utf-8")),
        skipped_turns=skipped_turns,
    )

    print("\nСохранены файлы:")
    print(f"  1. Для импорта в новый чат:  {md_path}")
    if sys_instruction:
        print(f"  2. Системная инструкция:     {sys_path}")
    print(f"  3. Починенный нативный JSON: {json_path}")


if __name__ == "__main__":
    main()