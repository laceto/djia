"""The tag vocabulary: five fields, their allowed values and what each value means."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TagField:
    name: str  # column in track_tags
    label: str
    multi: bool
    options: dict  # tag -> meaning


FIELDS = (
    TagField("genre", "Genre: the musical skeleton", False, {
        "House": "Classic or vocal house: 909, organ, pianos, warm or funky bass",
        "Deep House": "Soft sounds, dreamy atmosphere, minor (dub) chords, relaxed rhythm",
        "Tech-House": "Straight rhythm, rubbery bass, driving percussion",
        "Minimal": "Essential, stripped-down tracks built on small elements",
        "Techno": "Hard kick, tight rhythm, dark or industrial atmosphere",
    }),
    TagField("texture", "Texture: how it sounds", True, {
        "Clicks & Pops": "Synthetic ticks, micro-noises, surgical frequencies (M_nus style)",
        "Organic & Percus": "Woodblocks, congas, \"liquid\" bubbles, water samples or real "
                            "percussion (Cecille, Cadenza, Desolat)",
        "Soul & Funk": "Detached basslines, happy vocal samples, horns, dancefloor funk",
        "Dub & Deep": "Long reverbs, echo, underwater atmosphere",
        "Acid": "303 synth lines, resonance, high frequencies that \"sizzle\"",
    }),
    TagField("energy", "Energy", False, {
        "E1_Aperitivo_Lounge": "Background listening, no pressure, soft groove",
        "E2_Warmup": "Gets feet moving and warms the floor without pushing",
        "E3_Mid_Groove": "The engine of the night: a steady rhythm that keeps people dancing",
        "E4_Peak_Time": "Maximum charge, prominent kick, high tension",
    }),
    TagField("role", "Role: what it does in the mix", True, {
        "Tool": "Dry, rhythmic track to layer over another for 3–4 minutes",
        "Vocal": "Clear spoken or sung voice that breaks the rhythmic hypnosis",
        "Chugg/Roller": "Continuous bassline that pushes the flow along",
        "Bridge": "Takes you from one genre to another, e.g. warm Deep House to drier Minimal",
    }),
    TagField("context", "Context", False, {
        "Ctx_Listening_Aperitivo": "Bars and aperitivo (Solchi style): elegant groove, "
                                   "unobtrusive frequencies, fluidity and detail",
        "Ctx_Clubbing": "The real dancefloor (Spazio Mast style): kick, sub-bass and pressure "
                        "that make people dance",
        "Ctx_Afterhour": "Hypnotic, mental, trippy: for a tired floor that wants to stay in "
                         "the flow",
    }),
)
