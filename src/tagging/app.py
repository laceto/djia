"""
Streamlit tagging app.

Run from the repo root:  python -m streamlit run src/tagging/app.py
Paths can be overridden with the DJIA_DB and DJIA_BEATPORT_XLSX environment variables.
"""

import os

import pandas as pd
import streamlit as st

from src.database.schema import init_db
from src.tagging import data
from src.tagging.vocab import FIELDS

DB_PATH = os.getenv("DJIA_DB", str(data.ROOT / "db" / "djia.db"))
BEATPORT_PATH = os.getenv(
    "DJIA_BEATPORT_XLSX",
    str(data.ROOT.parent / "youtube" / "data" / "beatport" / "beatport_combined.xlsx"),
)


@st.cache_data(show_spinner="Loading library…")
def load_library(db_path: str, xlsx_path: str, xlsx_mtime: float):
    """Cached until the Beatport file changes or the app is restarted."""
    init_db(db_path).close()  # creates track_tags on first run
    beatport = data.load_beatport(xlsx_path) if xlsx_mtime else {}
    return data.load_library(db_path, beatport)


def autosave(track_id: int) -> None:
    """Widget callback: write the current selection of every field."""
    tags = {}
    for field in FIELDS:
        if field.multi:
            tags[field.name] = [
                o for o in field.options if st.session_state[f"{track_id}:{field.name}:{o}"]
            ]
        else:
            tags[field.name] = st.session_state[f"{track_id}:{field.name}"]
    data.save_tags(DB_PATH, track_id, tags)


def save_clicked(track_id: int) -> None:
    """Save button callback: save, then confirm from what the database now holds."""
    autosave(track_id)
    saved = data.load_tags(DB_PATH).get(track_id, {})
    missing = [f.name for f in FIELDS if not saved.get(f.name)]
    if not saved:
        message = ("warning", "No tags selected, so nothing is saved for this track.")
    elif missing:
        message = ("success", f"Tags saved. Still to fill: {', '.join(missing)}.")
    else:
        message = ("success", "Tags saved.")
    st.session_state.save_message = message


def go_to(track_id: int) -> None:
    st.session_state.track_id = track_id


def show_essentia(track: dict) -> None:
    st.subheader("Essentia")
    moods = ("danceability", "happy", "sad", "relaxed", "aggressive",
             "engagement", "approachability")
    for name in moods:
        value = track[name]
        if value is None:
            st.caption(f"{name}: not scored")
        else:
            # The two regression heads can fall slightly outside 0..1.
            st.progress(min(max(value, 0.0), 1.0), text=f"{name}  {value:.2f}")

    cols = st.columns(3)
    bpm, confidence, onsets = (track[k] for k in ("essentia_bpm", "beat_confidence", "onset_rate"))
    cols[0].metric("BPM", "—" if bpm is None else f"{bpm:.1f}")
    cols[1].metric("Beat confidence", "—" if confidence is None else f"{confidence:.2f}",
                   help="Above about 1.5 is a reliable beat track")
    cols[2].metric("Onsets / s", "—" if onsets is None else f"{onsets:.1f}")
    voice, female = track["voice_prob"], track["female_prob"]
    cols = st.columns(3)
    cols[0].metric("Voice", "—" if voice is None else f"{voice:.0%}")
    # Gender is only meaningful when there is a voice.
    if voice is not None and female is not None and voice >= 0.5:
        cols[1].metric("Female voice", f"{female:.0%}")


def show_beatport(track: dict) -> None:
    st.subheader("Beatport")
    bp = track["beatport"]
    if bp is None:
        st.info("No Beatport match for this file.")
        return
    if not track["beatport_verified"]:
        st.warning("Unconfirmed match (from `local_path_review`). Check artist and title.")

    released = bp.get("published_date")
    values = {
        "Artists": bp.get("artists"),
        "Title": bp.get("title"),
        "Mix": bp.get("mix_type"),
        "Remixer": bp.get("remixer"),
        "Genre": bp.get("genre"),
        "Subgenre": bp.get("subgenre"),
        "BPM": bp.get("bpm"),
        "Key": bp.get("key"),
        "Length": bp.get("length"),
        "Label": bp.get("label"),
        "Release": bp.get("release"),
        "Released": released.date() if pd.notna(released) else None,
    }
    st.table(pd.DataFrame(
        {"Value": {k: str(v) for k, v in values.items() if pd.notna(v)}}
    ))


def show_tags(track_id: int, current: dict) -> None:
    for field in FIELDS:
        st.markdown(f"**{field.label}** ({'one or more' if field.multi else 'pick one'})")
        if field.multi:
            for option, meaning in field.options.items():
                st.checkbox(
                    option, value=option in current.get(field.name, []),
                    key=f"{track_id}:{field.name}:{option}", help=meaning,
                    on_change=autosave, args=(track_id,),
                )
        else:
            options = list(field.options)
            value = current.get(field.name)
            st.radio(
                field.label, options,
                index=options.index(value) if value in options else None,
                captions=list(field.options.values()), key=f"{track_id}:{field.name}",
                on_change=autosave, args=(track_id,), label_visibility="collapsed",
            )


def main() -> None:
    st.set_page_config(page_title="DJIA tagger", layout="wide")
    has_beatport = os.path.exists(BEATPORT_PATH)
    tracks = load_library(
        DB_PATH, BEATPORT_PATH, os.path.getmtime(BEATPORT_PATH) if has_beatport else 0.0
    )
    if not has_beatport:
        st.error(f"Beatport file not found: {BEATPORT_PATH}")
    by_id = {t["id"]: t for t in tracks}
    tags = data.load_tags(DB_PATH)
    done = {tid for tid, t in tags.items() if data.is_complete(t)}

    with st.sidebar:
        st.progress(len(done) / max(len(tracks), 1), text=f"{len(done)} / {len(tracks)} tagged")
        query = st.text_input("Search artist, title or file").strip().lower()
        untagged_only = st.checkbox("Only tracks still to tag", value=True)

    matches = [
        t["id"] for t in tracks
        if query in f"{t['artist']} {t['title']} {t['file_name']}".lower()
    ]
    current = st.session_state.get("track_id")
    # The open track stays listed after its last tag is set, so it doesn't vanish mid-edit.
    queue = [i for i in matches if not untagged_only or i not in done or i == current]
    if not queue:
        st.info("No tracks match. Clear the search or untick 'Only tracks still to tag'.")
        return
    if current not in queue:
        current = queue[0]
    st.session_state.track_id = current
    position = queue.index(current)

    with st.sidebar:
        st.selectbox(
            "Track", queue, key="track_id",
            format_func=lambda i: f"{'✓ ' if i in done else ''}"
                                  f"{by_id[i]['artist']} – {by_id[i]['title']}",
        )
        st.download_button(
            "Export tags (CSV)",
            data.export_frame(tracks, tags).to_csv(index=False).encode("utf-8-sig"),
            file_name="track_tags.csv", mime="text/csv", disabled=not tags,
        )

    track = by_id[current]
    st.title(track["title"])
    st.header(track["artist"] or "Unknown artist")
    if os.path.exists(track["path"]):
        st.audio(track["path"])
    else:
        st.error(f"Audio file not found: {track['path']}")

    previous, following, _ = st.columns([1, 1, 6])
    previous.button("◀ Previous", disabled=position == 0,
                    on_click=go_to, args=(queue[max(position - 1, 0)],))
    following.button("Next ▶", disabled=position == len(queue) - 1,
                     on_click=go_to, args=(queue[min(position + 1, len(queue) - 1)],))

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Tags")
        st.caption("Each selection is saved as you click. Save confirms what is stored.")
        show_tags(current, tags.get(current, {}))
        st.button("Save tags", type="primary", on_click=save_clicked, args=(current,))
        # Popped so the message goes away on the next interaction.
        message = st.session_state.pop("save_message", None)
        if message:
            kind, text = message
            getattr(st, kind)(text)
    with right:
        show_essentia(track)
        show_beatport(track)


main()
