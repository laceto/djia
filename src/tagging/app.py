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
from src.tagging.vocab import ADJUSTABLE, FIELDS, MOODS, NAME_FIELDS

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


def save_comment(track_id: int) -> None:
    data.save_comment(DB_PATH, track_id, st.session_state[f"{track_id}:comment"])


def rename(track: dict, field: str) -> None:
    """Widget callback. A blank box or the original name removes the correction."""
    key = f"{track['id']}:name:{field}"
    text = st.session_state[key].strip()
    original = track[f"original_{field}"]
    data.save_name(DB_PATH, track["id"], field, None if text == original else text)
    st.session_state[key] = text or original


def reset_names(track: dict) -> None:
    for field in NAME_FIELDS:
        data.save_name(DB_PATH, track["id"], field, None)
        st.session_state[f"{track['id']}:name:{field}"] = track[f"original_{field}"]


def show_rename(track: dict, mine: dict) -> None:
    with st.expander("Fix artist or title"):
        for field in NAME_FIELDS:
            key = f"{track['id']}:name:{field}"
            if key not in st.session_state:
                st.session_state[key] = track[field]
            label = field.title()
            if field in mine:
                label += f" ✎ (original: {track[f'original_{field}'] or 'empty'})"
            st.text_input(label, key=key, on_change=rename, args=(track, field))
        st.caption("Saved when you press Enter or click outside the box.")
        st.button("Restore original names", disabled=not mine, on_click=reset_names,
                  args=(track,))


def save_clicked(track_id: int) -> None:
    """Save button callback: save, then confirm from what the database now holds."""
    autosave(track_id)
    save_comment(track_id)
    saved = data.load_tags(DB_PATH).get(track_id, {})
    missing = [f.name for f in FIELDS if not saved.get(f.name)]
    commented = track_id in data.load_comments(DB_PATH)
    if not saved and commented:
        message = ("success", "Comment saved. No tags selected yet.")
    elif not saved:
        message = ("warning", "No tags or comment, so nothing is saved for this track.")
    elif missing:
        message = ("success", f"Tags saved. Still to fill: {', '.join(missing)}.")
    else:
        message = ("success", "Tags saved.")
    st.session_state.save_message = message


def go_to(track_id: int) -> None:
    st.session_state.track_id = track_id


def widget_value(name: str, value: float) -> float:
    """A stored or model value as the widget holds it: inside its range, rounded."""
    low, high = ADJUSTABLE[name]
    return round(float(min(max(value, low), high)), 2)


def adjusted(track_id: int, name: str, model: float) -> None:
    """Widget callback. Setting a value back to the model's removes the correction."""
    value = st.session_state[f"{track_id}:essentia:{name}"]
    if value is None:
        value = model
    back = round(float(value), 2) == widget_value(name, model)
    data.save_override(DB_PATH, track_id, name, None if back else round(float(value), 2))


def reset_essentia(track: dict) -> None:
    for name in ADJUSTABLE:
        if track[name] is not None:
            data.save_override(DB_PATH, track["id"], name, None)
            st.session_state[f"{track['id']}:essentia:{name}"] = widget_value(name, track[name])


def essentia_input(container, track: dict, mine: dict, name: str, label: str) -> None:
    """Slider (0..1 values) or number field for one Essentia value."""
    model = track[name]
    if model is None:
        container.caption(f"{label}: not scored")
        return
    key = f"{track['id']}:essentia:{name}"
    if key not in st.session_state:
        st.session_state[key] = widget_value(name, mine.get(name, model))
    if name in mine:
        label = f"{label} ✎ (model {model:.2f})"
    low, high = ADJUSTABLE[name]
    widget = container.slider if high == 1.0 else container.number_input
    widget(label, low, high, step=0.01 if high == 1.0 else 0.1, key=key,
           on_change=adjusted, args=(track["id"], name, model))


def show_essentia(track: dict, mine: dict) -> None:
    st.subheader("Essentia")
    st.caption("Change any value to correct the model. ✎ marks your corrections.")
    for name in MOODS:
        essentia_input(st, track, mine, name, name)

    cols = st.columns(2)
    essentia_input(cols[0], track, mine, "essentia_bpm", "BPM")
    essentia_input(cols[1], track, mine, "onset_rate", "Onsets / s")
    essentia_input(st, track, mine, "voice_prob", "voice")
    # Gender is only meaningful when there is a voice.
    voice = mine.get("voice_prob", track["voice_prob"])
    if voice is not None and voice >= 0.5:
        essentia_input(st, track, mine, "female_prob", "female voice")

    confidence = track["beat_confidence"]
    st.metric("Beat confidence", "—" if confidence is None else f"{confidence:.2f}",
              help="Above about 1.5 is a reliable beat track")
    st.button("Reset to model values", disabled=not mine, on_click=reset_essentia,
              args=(track,))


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


def bass_hint(track: dict) -> str:
    """The analyzer's bassline scores, strongest first, as a hint for the Bass tag."""
    scores = {o: track[f"bassline_{o.lower().replace(' ', '_')}"]
              for f in FIELDS if f.name == "bass" for o in f.options}
    ranked = sorted((s, o) for o, s in scores.items() if s is not None)[::-1]
    return " · ".join(f"{o} {s:.2f}" for s, o in ranked)


def show_tags(track: dict, current: dict) -> None:
    track_id = track["id"]
    for field in FIELDS:
        st.markdown(f"**{field.label}** ({'one or more' if field.multi else 'pick one'})")
        if field.name == "bass" and bass_hint(track):
            st.caption(f"Analyzer scores (0 to 1): {bass_hint(track)}")
        if field.multi:
            for option, meaning in field.options.items():
                st.checkbox(
                    option, value=option in current.get(field.name, []),
                    key=f"{track_id}:{field.name}:{option}", help=meaning,
                    on_change=autosave, args=(track_id,),
                )
                if field.name == "bass":  # the hardest to tell apart, so always visible
                    st.caption(meaning)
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
    names = data.load_names(DB_PATH)
    # Applied after sorting, so renaming never moves the open track in the list.
    data.apply_names(tracks, names)
    by_id = {t["id"]: t for t in tracks}
    tags = data.load_tags(DB_PATH)
    overrides = data.load_overrides(DB_PATH)
    comments = data.load_comments(DB_PATH)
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
            "Export my data (CSV)",
            data.export_frame(tracks, tags, overrides, comments).to_csv(index=False).encode("utf-8-sig"),
            file_name="track_tags.csv", mime="text/csv", disabled=not (tags or overrides or comments or names),
        )

    track = by_id[current]
    st.title(track["title"])
    st.header(track["artist"] or "Unknown artist")
    show_rename(track, names.get(current, {}))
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
        show_tags(track, tags.get(current, {}))
        st.text_area(
            "Comments", value=comments.get(current, ""), key=f"{current}:comment",
            on_change=save_comment, args=(current,),
            help="Saved when you click outside the box, press Ctrl+Enter or press Save tags",
        )
        st.button("Save tags", type="primary", on_click=save_clicked, args=(current,))
        # Popped so the message goes away on the next interaction.
        message = st.session_state.pop("save_message", None)
        if message:
            kind, text = message
            getattr(st, kind)(text)
    with right:
        show_essentia(track, overrides.get(current, {}))
        show_beatport(track)


main()
