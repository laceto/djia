"""Excel export of the recommendations and set phase of every track in the library."""

import re
import sqlite3
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from ..ai.phase_classifier import CLEAR_MARGIN, PHASES, classify_phases
from ..ai.phase_learner import TAG_PHASE, learn_phases
from .anchored_playlist import _table_exists
from .recommend import NEEDS, TrackRecommender
from .tool_score import ELEMENTS, score_tools

FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="1F2937")
PHASE_FILL = {name: PatternFill("solid", fgColor=color) for name, color in
              zip(PHASES.values(), ("FDE9C9", "D6E8FA", "F8CFCF"), strict=True)}

NOTES = [
    "Tracce consigliate e fase del set",
    "{n} tracce. Rigenera con: python -m src.cli recommend --all",
    "",
    "Sintesi: una riga per traccia, con fase e quattro tracce consigliate.",
    "Dettaglio: una riga per consiglio, con BPM, key, fase e punteggi.",
    "Fasi: quanto ogni traccia è adatta a ciascuna fase.",
    "Tool (foglio e colonna): 90% = più adatta da sovrapporre del 90% della libreria. Solo dati, senza tag.",
    "Ritmo in primo piano, melodia minima o ripetuta, poca voce, basso leggero o secco, neutra, costante, spazio.",
    "Usa le misure del progetto ed Essentia. Un solo difetto evidente abbassa tutto il punteggio.",
    "Punto debole: l'elemento che più la allontana da una tool.",
    "",
    "Confronto tag: fase calcolata contro il tuo tag di energia (E1-E2 = Warm up, E3 = Build, E4 = Peak).",
    "",
    "Fase: calcolata solo dai dati misurati (mood, volume, brillantezza, BPM), senza tag o etichette manuali.",
    "Punteggi di fase: 90% = più adatta a quella fase del 90% della libreria. Vince il più alto.",
    "Fase dai tag: imparata dai tuoi tag di energia (Essentia + BPM). {learned}",
    "Per le tracce che hai taggato è prevista senza guardare quel tag, quindi può essere diversa dal tag.",
    "Probabilità: quanto il modello è convinto della fase dai tag.",
    f"Incerta: la seconda fase è a meno di {CLEAR_MARGIN:.0%} dalla prima; valgono entrambe.",
    "",
    "Stessa bassline: conta solo basso e sub. Key e BPM non pesano.",
    "Stessa bassline e stesso clima: basso ed Essentia (mood, voce, densità), 50/50. Key e BPM non pesano.",
    "Simile nel complesso: tutti i dati, per key e BPM. Il punteggio più alto tra le tracce stabili (90% o più).",
    "Compromesso: la traccia migliore su bassline e complesso insieme.",
    "",
    "Bassline: somiglianza del basso, da -1 (opposto) a 1 (uguale).",
    "Complesso: somiglianza generale da 0 a 1, già corretta per key e BPM.",
    "Stabilità: quanto spesso la traccia resta tra le prime 10 variando i pesi del ±50% (500 prove).",
]


def _clean(text: str) -> str:
    """Drop control characters Excel rejects; restore cp1252 punctuation from badly decoded file tags."""
    text = re.sub(r"[\x80-\x9f]", lambda m: m.group().encode("latin1").decode("cp1252", "ignore"), text or "")
    return re.sub(r"[\x00-\x1f]", "", text).strip()


def _energy_tags(db_path: str) -> dict[int, str]:
    conn = sqlite3.connect(db_path)
    try:
        if not _table_exists(conn, "track_tags"):
            return {}
        return {i: tag for i, tag in conn.execute("SELECT track_id, energy FROM track_tags") if tag in TAG_PHASE}
    finally:
        conn.close()


def _style(ws, widths: list[int], formats: dict[str, str]) -> None:
    headers = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        for header, cell in zip(headers, row, strict=True):
            cell.font = Font(name=FONT, size=10)
            if isinstance(cell.value, str):
                cell.data_type = "s"  # a title starting with "=" is not a formula
            if header in formats:
                cell.number_format = formats[header]
            if cell.value in PHASE_FILL and header.startswith("Fase"):
                cell.fill = PHASE_FILL[cell.value]
    for cell, width in zip(ws[1], widths, strict=True):
        cell.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.column_dimensions[cell.column_letter].width = width
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions


def export_recommendations_xlsx(db_path: str, output: str) -> int:
    """Write the workbook and return the number of tracks in it."""
    recommender = TrackRecommender(db_path)
    phases = classify_phases(db_path)
    tools = score_tools(db_path)
    learned = learn_phases(db_path)
    learned_tracks = learned["tracks"] if learned else {}

    def phase(track_id: int) -> str:
        return PHASES[phases[track_id]["phase"]] if track_id in phases else ""

    def learned_phase(track_id: int) -> str:
        return PHASES[learned_tracks[track_id]["phase"]] if track_id in learned_tracks else ""

    def bpm(value: float | None) -> float | None:
        return None if value is None else round(value, 1)

    book = Workbook()
    summary = book.active
    summary.title = "Sintesi"
    detail, phase_sheet, tool_sheet, compare, notes = (
        book.create_sheet(t) for t in ("Dettaglio", "Fasi", "Tool", "Confronto tag", "Leggimi"))
    base = ["ID", "Traccia", "BPM", "Key", "Fase", "Fase dai tag"]
    summary.append([*base, "Tool"] + [h for name in NEEDS.values() for h in (name, "ID")])
    detail.append([*base, "Cosa cerchi", "Traccia consigliata", "ID consigliata", "BPM consigliata",
                   "Key consigliata", "Fase consigliata", "Fase dai tag consigliata", "Bassline", "Complesso", "Stabilità"])
    phase_sheet.append([*base, "Seconda fase", "Esito", *PHASES.values(), "Probabilità"])
    compare.append([*base, "Seconda fase", "Tag energia", "Il tuo tag", "Confronto fase", "Confronto fase dai tag"])
    tags = _energy_tags(db_path)

    for track_id in sorted(recommender.ids, key=lambda i: _clean(recommender.labels[i]).lower()):
        track = recommender.info(track_id)
        row = [track_id, _clean(track["label"]), bpm(track["bpm"]), track["key"], phase(track_id),
               learned_phase(track_id)]
        picks = {p["need"]: p for p in recommender.recommend(track_id)}
        summary.append([*row, round(tools[track_id]["score"], 3)] + [v for need in NEEDS for v in (
            (_clean(picks[need]["label"]), picks[need]["id"]) if need in picks else (None, None))])
        for need, p in picks.items():
            detail.append([*row, NEEDS[need], _clean(p["label"]), p["id"], bpm(p["bpm"]), p["key"], phase(p["id"]),
                           learned_phase(p["id"]), round(p["bassline"], 3), round(p["overall"], 3), p["stability"]])
        if track_id in phases:
            result = phases[track_id]
            phase_sheet.append([*row, PHASES[result["second"]], "Netta" if result["clear"] else "Incerta",
                                *(round(result["scores"][p], 3) for p in PHASES),
                                learned_tracks.get(track_id, {}).get("probability")])
            if track_id in tags:
                expected = TAG_PHASE[tags[track_id]]
                verdict = ("Uguale" if expected == result["phase"]
                           else "Uguale alla seconda fase" if expected == result["second"] else "Diversa")
                compare.append([*row, PHASES[result["second"]], tags[track_id], PHASES[expected], verdict,
                                "Uguale" if learned_phase(track_id) == PHASES[expected] else "Diversa"])

    tool_sheet.append([*base, "Tool", "Punto debole", *ELEMENTS.values()])
    for track_id in sorted(tools, key=lambda i: -tools[i]["score"]):
        track, tool = recommender.info(track_id), tools[track_id]
        tool_sheet.append([track_id, _clean(track["label"]), bpm(track["bpm"]), track["key"], phase(track_id),
                           learned_phase(track_id), round(tool["score"], 3), ELEMENTS[tool["weakest"]],
                           *(round(v, 3) for v in tool["elements"].values())])

    numbers = {"Tool": "0%", **dict.fromkeys(ELEMENTS.values(), "0%"),
               "BPM": "0.0", "BPM consigliata": "0.0", "Bassline": "0.00", "Complesso": "0.00", "Stabilità": "0%", "Probabilità": "0%",
               **dict.fromkeys(PHASES.values(), "0%")}
    _style(summary, [7, 48, 8, 7, 12, 12, 8] + [48, 7] * len(NEEDS), numbers)
    _style(detail, [7, 48, 8, 7, 12, 12, 32, 48, 14, 16, 16, 14, 14, 11, 12, 11], numbers)
    _style(phase_sheet, [7, 48, 8, 7, 12, 12, 14, 11, 11, 11, 11, 13], numbers)
    _style(tool_sheet, [7, 48, 8, 7, 12, 12, 8, 26, 9, 13, 9, 13, 11, 11, 9], numbers)
    _style(compare, [7, 48, 8, 7, 12, 12, 14, 22, 14, 26, 24], numbers)
    note = "Servono almeno 10 tag di energia per fase." if learned is None else (
        f"{learned['n_tags']} tag; indovina il {learned['accuracy']:.0%} delle tracce non viste "
        f"(rispondere sempre la fase più comune: {learned['baseline']:.0%}).")
    for i, text in enumerate(NOTES, 1):
        cell = notes.cell(i, 1, text.format(n=len(recommender.ids), learned=note))
        cell.font = Font(name=FONT, size=10, bold=i == 1)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    notes.column_dimensions["A"].width = 110

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    book.save(output)
    return len(recommender.ids)
