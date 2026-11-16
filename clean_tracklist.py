"""Clean a dirty tracklist with the OpenAI Batch API (via kitai.batch).

Usage (from repo root):
    python clean_tracklist.py submit            # build tasks, submit, save job id
    python clean_tracklist.py fetch [JOB_ID]    # poll, download, parse, write outputs

Outputs (results/tracklist_clean.{json,csv}): one row per input line with
dirty, clean, artist, title, remixer, year, label (null where not present).
"""
import copy
import re
import unicodedata
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from kitai.batch import (
    check_batch_job, download_batch_results, poll_until_complete, submit_batch_job,
)

ROOT = Path(__file__).parent
TRACKLIST = ROOT / "tracklist.txt"
OUT_DIR = ROOT / "results"
JOB_FILE = OUT_DIR / "tracklist_clean_job.txt"
MODEL = "gpt-4.1-mini"
ENDPOINT = "/v1/chat/completions"

SYSTEM_PROMPT = """You clean messy DJ track names. Each input is one raw line (file name / playlist text) \
for an electronic music track. Extract:
- artist: main artist(s), joined with " & " (include featured artists as "feat. X" only inside the artist field). \
Fix casing/underscores/typos in obvious cases (e.g. "delete_-_dewdropper" -> Delete / Dewdropper).
- title: track title WITHOUT remix/version info in parentheses, and without catalogue codes, \
vinyl side/position prefixes (A1, B2, "04[1]"), track numbers, bitrates, "Original Mix", "HD", URLs, file extensions.
- remixer: the remixer if the line names one (e.g. "(Camea Remix)", "Villalobos remix", "X Rmx"), else null. \
If the version is just "Original Mix"/"Dub Mix"/"Extended", remixer is null.
- year: 4-digit year ONLY if it literally appears in the line, else null.
- label: label or catalogue code ONLY if it literally appears in the line (e.g. "[Desolat033]" -> "Desolat033", \
"[PLUS8122]", "(Trapez ltd)"), else null.
- clean: "<artist> - <title>" (remix info omitted unless needed; append " (<remixer> Remix)" when a remixer exists).
Rules: never invent information not supported by the line; duplicated artist text such as \
"Artist - Artist - Title" is a file-name artefact, collapse it. If the line has no artist at all, artist is null. \
Do not guess year or label from your own knowledge."""


class CleanTrack(BaseModel):
    clean: str = Field(description="'artist - title' (plus ' (remixer Remix)' if any)")
    artist: Optional[str]
    title: str
    remixer: Optional[str]
    year: Optional[int]
    label: Optional[str]


def _strict(node: dict) -> None:
    """In-place OpenAI strict-mode transform of a pydantic JSON schema."""
    if not isinstance(node, dict):
        return
    if "$ref" in node:
        for k in [k for k in node if k != "$ref"]:
            del node[k]
        return
    if node.get("type") == "object" or "properties" in node:
        node["additionalProperties"] = False
        if "properties" in node:
            node["required"] = list(node["properties"])
            for child in node["properties"].values():
                _strict(child)
    for sub in node.get("$defs", {}).values():
        _strict(sub)
    for key in ("anyOf", "allOf", "oneOf"):
        for sub in node.get(key, []):
            _strict(sub)
    if "items" in node:
        _strict(node["items"])


def response_format() -> dict:
    schema = copy.deepcopy(CleanTrack.model_json_schema())
    _strict(schema)
    return {"type": "json_schema",
            "json_schema": {"name": "CleanTrack", "schema": schema, "strict": True}}


def read_lines() -> list[str]:
    """Non-empty lines, order preserved. Index in this list == task id."""
    text = TRACKLIST.read_text(encoding="utf-8", errors="replace")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def build_tasks(lines: list[str]) -> list[dict]:
    fmt = response_format()
    return [{
        "custom_id": f"t{i:05d}",
        "method": "POST",
        "url": ENDPOINT,
        "body": {
            "model": MODEL,
            "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": line}],
            "response_format": fmt,
        },
    } for i, line in enumerate(lines)]


def submit() -> str:
    lines = read_lines()
    client = OpenAI()
    job_id = submit_batch_job(client, build_tasks(lines), endpoint=ENDPOINT,
                              metadata={"purpose": "djia tracklist cleaning"})
    OUT_DIR.mkdir(exist_ok=True)
    JOB_FILE.write_text(job_id)
    print(f"Submitted {len(lines)} tasks -> {job_id} (saved to {JOB_FILE})")
    return job_id


# Manual corrections keyed by the dirty line (applied after model output).
OVERRIDES: dict[str, dict] = {
    "sinnerman luciano edit": dict(artist="Nina Simone", title="Sinnerman", remixer="Luciano",
                                   clean="Nina Simone - Sinnerman (Luciano Remix)"),
    "delete_-_dewdropper": dict(artist="Delete", title="Dewdropper", clean="Delete - Dewdropper"),
    "Alex Under - Aditah, La Granjerita": dict(artist="Alex Under", title="Aditah, La Granjerita",
                                               clean="Alex Under - Aditah, La Granjerita"),
    "Plastikman - [PLUS8124] Alberto Pascual - Truchas Rancias": dict(
        artist="Alberto Pascual", clean="Alberto Pascual - Truchas Rancias"),
    "Plastikman - [PLUS8124] Alberto Pascual - Vertigo": dict(
        artist="Alberto Pascual", clean="Alberto Pascual - Vertigo"),
    "Ricardo Villalobos - Bounus Track - Senor Coconut - Electrolatino (R.Villalobos Lecktro Carino Mix)": dict(
        artist="Senor Coconut", title="Electrolatino", remixer="Ricardo Villalobos",
        clean="Senor Coconut - Electrolatino (Ricardo Villalobos Remix)"),
    "Delete Aka Sergio Munoz - Where is My Moustache": dict(
        artist="Delete Aka Sergio Munoz", clean="Delete Aka Sergio Munoz - Where Is My Moustache"),
    "Innersphere Aka Shinedoe - Phunk (Ricardo Villalobos Remix)": dict(
        artist="Innersphere Aka Shinedoe", clean="Innersphere Aka Shinedoe - Phunk (Ricardo Villalobos Remix)"),
    # --- user-supplied corrections (round 2) ---
    "Dexter - Ricardo Villalobos": dict(artist="Ricardo Villalobos", title="Dexter", clean="Ricardo Villalobos - Dexter"),
    "Squirrel Bait - Daniel Bell": dict(artist="Daniel Bell", title="Squirrel Bait", clean="Daniel Bell - Squirrel Bait"),
    "Lyrio (Original Mix) - Ukka [Luna Loka EP]": dict(artist="Ukka", title="Lyrio", clean="Ukka - Lyrio"),
    "Typerope - Mathew Jonson": dict(artist="Mathew Jonson", title="Typerope", clean="Mathew Jonson - Typerope"),
    "Vertigo - Sam Paganini": dict(artist="Sam Paganini", title="Vertigo", clean="Sam Paganini - Vertigo"),
    "Crazyrouter - Lino Pugliese": dict(artist="Lino Pugliese", title="Crazyrouter", clean="Lino Pugliese - Crazyrouter"),
    "Anja Schneider and Sebo K - b1-rancho relaxo (jennifer car": dict(
        remixer="Jennifer Cardini", clean="Anja Schneider & Sebo K - Rancho Relaxo (Jennifer Cardini Remix)"),
    "Will Saul & Tam Cooper - sequential circus (konrad blac": dict(
        remixer="Konrad Black", clean="Will Saul & Tam Cooper - Sequential Circus (Konrad Black Remix)"),
    "Perc - Ice Cream For Kenton (Lee Penn": dict(
        remixer="Lee Pennington", clean="Perc - Ice Cream For Kenton (Lee Pennington Remix)"),
    "DJ Minx - A Walk In The Park (Magda's Wo": dict(
        remixer="Magda", clean="DJ Minx - A Walk In The Park (Magda Remix)"),
    "Adultnapper - Juror No. 9 (Gaiser's Found Gu": dict(
        remixer="Gaiser", clean="Adultnapper - Juror No. 9 (Gaiser Remix)"),
    "A1 Ricardo Villalobos - 808 The Bassqueen (Queen Of Ba": dict(
        artist="Ricardo Villalobos", title="The Bassqueen", clean="Ricardo Villalobos - The Bassqueen"),
    "Seph - a2-Dash (Heartthrob's Acid For": dict(
        artist="Seph", title="Dash", remixer="Heartthrob", clean="Seph - Dash (Heartthrob Remix)"),
    "Slam - This World (Wighnomy Bros and": dict(
        artist="Slam", title="This World", remixer="Wighnomy Bros", clean="Slam - This World (Wighnomy Bros Remix)"),
    "Tom Budden - Tom Budden - The Tree Dance (O": dict(
        artist="Tom Budden", title="The Tree Dance", remixer=None, clean="Tom Budden - The Tree Dance"),
    "Michel Cleis - La Mezcla (Riva Starr Mojito Remix) (con Totó La Momposina)": dict(
        remixer="Riva Starr", clean="Michel Cleis feat. Totó La Momposina - La Mezcla (Riva Starr Remix)"),
    "Pig&Dan e Betoko - Move Your Body (con Tato)": dict(
        artist="Pig & Dan & Betoko feat. Tato", clean="Pig & Dan & Betoko feat. Tato - Move Your Body"),
    # model artefacts: remixer echoed as feat. / version name taken as remixer
    "D. Ramirez featuring TC - With Me Or Against Me (Tocadisco's Carnaval In Rio Mix)": {'artist': 'D. Ramirez feat. TC', 'clean': 'D. Ramirez feat. TC - With Me Or Against Me (Tocadisco Remix)'},
    "Ellen Allien, Apparat - Turbo Dreams - Marc Houle Jackit Mix": dict(artist='Ellen Allien & Apparat', remixer='Marc Houle', clean='Ellen Allien & Apparat - Turbo Dreams (Marc Houle Remix)'),
    "Guido Schneider - Guido Schneider - poker flat 47 - B1 - Moved (Refreshed)": {'remixer': None, 'clean': 'Guido Schneider - Moved'},
    "Junior Garcia - Hot (Remix By Andres Gil)": {'artist': 'Junior Garcia'},
    "Ramirez - La Musika Tremenda (La Tormenta Mix) (1992)": {'remixer': None, 'clean': 'Ramirez - La Musika Tremenda'},
    "Troy Pierce - Even If It's Alone (Black Acid)": {'remixer': None, 'clean': "Troy Pierce - Even If It's Alone"},
    "Paco Maroto @ PACHA La Pineda": dict(title=None, clean=None),  # DJ set, not a track
}


_FEAT_RE = re.compile(r"\b(?:feat|ft|featuring|con)\b\.?\s+([^\-()\[\]]+)", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", text.lower()))


def normalize_feat(row: dict) -> None:
    """Write featured artists as 'Main feat. Guest' (never '&'), rebuilding `clean`."""
    artist = row.get("artist")
    if not artist or not row.get("title"):
        return
    m = _FEAT_RE.search(row["dirty"])
    new = artist
    if re.search(r"\b(?:feat|ft|featuring)\b\.?", artist, re.I):
        new = re.sub(r"\s+(?:feat|ft|featuring)\b\.?\s+", " feat. ", artist, flags=re.I)
    elif m:
        guest = m.group(1).strip()
        main, sep, tail = artist.rpartition(" & ")
        if sep and _norm(tail) == _norm(guest):
            new = f"{main} feat. {tail}"
    if new != artist:
        row["artist"] = new
        row["clean"] = f"{new} - {row['title']}" + (f" ({row['remixer']} Remix)" if row["remixer"] else "")


def apply_overrides(rows: list[dict]) -> list[dict]:
    for row in rows:
        normalize_feat(row)
        row.update(OVERRIDES.get(row["dirty"], {}))
    return rows


def parse(results: list[dict], lines: list[str]) -> list[dict]:
    """Merge model output with the original dirty line (dirty always from source)."""
    by_id = {r["custom_id"]: r for r in results}
    rows = []
    for i, dirty in enumerate(lines):
        row = {"dirty": dirty, "clean": None, "artist": None, "title": None,
               "remixer": None, "year": None, "label": None, "error": None}
        item = by_id.get(f"t{i:05d}")
        try:
            if item is None:
                raise ValueError("missing from batch output")
            if item.get("error"):
                raise ValueError(f"batch error: {item['error']}")
            content = item["response"]["body"]["choices"][0]["message"]["content"]
            row.update(CleanTrack.model_validate_json(content).model_dump())
            if row["artist"] and row["artist"].casefold() == row["title"].casefold():
                # model echoed the title as artist when the line has no artist
                row["artist"], row["clean"] = None, row["title"]
        except Exception as exc:  # per-item failure must not sink the run
            row["error"] = str(exc)
        rows.append(row)
    return apply_overrides(rows)


def fetch(job_id: Optional[str] = None) -> None:
    job_id = job_id or JOB_FILE.read_text().strip()
    client = OpenAI()
    if job_id not in poll_until_complete(client, [job_id], poll_interval=30.0):
        job = check_batch_job(client, job_id)
        raise RuntimeError(f"Batch {job_id} did not complete: {job.get('status')}")
    rows = parse(download_batch_results(client, job_id), read_lines())
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "tracklist_clean.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_DIR / "tracklist_clean.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = sum(1 for r in rows if r["error"])
    print(f"Wrote {len(rows)} rows to {OUT_DIR} ({bad} failed)")


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "submit":
        submit()
    elif cmd == "fetch":
        fetch(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        sys.exit(__doc__)
