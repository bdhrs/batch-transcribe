import transcribe

# First 14 whisper segments of a test clip and the pyannote turns (count variant) that overlap them.
SEGMENTS = [
    {"start": 0.30, "end": 7.30, "text": "We're about a week into working with com"},
    {"start": 7.30, "end": 10.30, "text": "So do you mind if I get Sam up to sp"},
    {"start": 10.30, "end": 11.30, "text": "I think you should."},
    {"start": 11.30, "end": 15.30, "text": "So it will be a bit of a recap."},
    {"start": 15.30, "end": 17.30, "text": "Recaps are good."},
    {"start": 17.30, "end": 26.30, "text": "So I will go through the thought process"},
    {"start": 26.30, "end": 27.30, "text": "Sure."},
    {"start": 27.30, "end": 40.30, "text": "So the goal is to develop the state of c"},
    {"start": 40.30, "end": 45.30, "text": "Like find its near enemies."},
    {"start": 45.30, "end": 52.30, "text": "It's obvious opposite would be cruelty b"},
    {"start": 52.30, "end": 65.22, "text": "So I normally start with a couple of que"},
    {"start": 65.22, "end": 68.22, "text": "Do you experience suffering?"},
    {"start": 68.22, "end": 74.22, "text": "Physically, mentally is suffering the re"},
    {"start": 74.22, "end": 75.22, "text": "Yes."},
]
TURNS = [
    (0.60, 2.44, "SPEAKER_02"),
    (2.68, 5.94, "SPEAKER_02"),
    (6.43, 7.17, "SPEAKER_02"),
    (7.30, 30.10, "SPEAKER_02"),
    (10.38, 10.54, "SPEAKER_00"),
    (11.30, 11.64, "SPEAKER_00"),
    (17.40, 17.41, "SPEAKER_01"),
    (17.41, 18.48, "SPEAKER_00"),
    (31.25, 51.77, "SPEAKER_02"),
    (38.57, 39.18, "SPEAKER_01"),
    (51.65, 51.96, "SPEAKER_00"),
    (51.77, 51.85, "SPEAKER_01"),
    (51.96, 52.24, "SPEAKER_01"),
    (52.24, 52.85, "SPEAKER_02"),
    (52.85, 52.92, "SPEAKER_01"),
    (53.37, 54.22, "SPEAKER_01"),
    (55.47, 67.35, "SPEAKER_01"),
    (68.07, 68.27, "SPEAKER_01"),
    (68.97, 92.76, "SPEAKER_01"),
]


def test_fmt_ts_pads_to_two_digits():
    assert transcribe.fmt_ts(0) == "00:00:00"
    assert transcribe.fmt_ts(3661.9) == "01:01:01"


def test_fmt_ts_hundred_hours_or_more():
    assert transcribe.fmt_ts(100 * 3600) == "100:00:00"


def test_assign_speakers_takes_the_turn_with_most_overlap():
    # Worked out by hand: segments 0-9 overlap SPEAKER_02 most, segments 10-13 overlap SPEAKER_01 most.
    # SPEAKER_00 (the host's short interjections) never wins a whole segment.
    assert transcribe.assign_speakers(SEGMENTS, TURNS) == ["Speaker 1"] * 10 + ["Speaker 2"] * 4


def test_assign_speakers_renames_by_first_appearance():
    turns = [(0.0, 1.0, "A"), (10.0, 11.0, "B")]
    segments = [{"start": 10.2, "end": 10.8, "text": "x"}, {"start": 0.2, "end": 0.8, "text": "y"}]
    assert transcribe.assign_speakers(segments, turns) == ["Speaker 1", "Speaker 2"]


def test_assign_speakers_uses_nearest_turn_when_none_overlaps():
    turns = [(0.0, 1.0, "A"), (10.0, 11.0, "B")]
    near_a = {"start": 4.0, "end": 5.0, "text": "x"}
    near_b = {"start": 8.0, "end": 9.0, "text": "y"}
    assert transcribe.assign_speakers([near_b, near_a], turns) == ["Speaker 1", "Speaker 2"]


def test_assign_speakers_without_turns_gives_speaker_1():
    assert transcribe.assign_speakers(SEGMENTS, []) == ["Speaker 1"] * len(SEGMENTS)


def test_merge_blocks_closes_a_block_after_thirty_seconds_and_on_speaker_change():
    speakers = transcribe.assign_speakers(SEGMENTS, TURNS)
    blocks = transcribe.merge_blocks(SEGMENTS, speakers)
    assert [(b[0], b[1]) for b in blocks] == [(0.30, "Speaker 1"), (27.30, "Speaker 1"), (52.30, "Speaker 2")]
    assert blocks[0][2].startswith("We're about a week") and blocks[0][2].endswith("Sure.")
    assert blocks[2][2].endswith("Yes.")


def test_merge_blocks_keeps_a_single_long_segment_alone():
    segments = [{"start": 0, "end": 40, "text": "a"}, {"start": 40, "end": 45, "text": "b"}]
    assert transcribe.merge_blocks(segments, ["Speaker 1", "Speaker 1"]) == [
        (0, "Speaker 1", "a"), (40, "Speaker 1", "b")]


def test_space_needed_for_one_hour_file_of_100_mb():
    assert transcribe.space_needed(3600, 100 * 1024 * 1024) == (126720000, 115343360)


def test_build_transcript_header_and_blocks():
    text = transcribe.build_transcript("talk.mp3", 1234, "medium", "en",
                                       [(5.0, "Speaker 1", "hello"), (40.0, "Speaker 2", "hi")], 3)
    lines = text.splitlines()
    assert lines[0] == "# Transcript — talk.mp3"
    assert lines[2].startswith("*Source: talk.mp3, 1234 bytes · Transcribed ")
    assert "language en · 2 speakers · speaker engine pyannote community-1 · hint 3*" in lines[2]
    assert "**[00:00:05] Speaker 1:** hello" in lines
    assert "**[00:00:40] Speaker 2:** hi" in lines


def test_build_transcript_without_speech():
    text = transcribe.build_transcript("quiet.wav", 10, "medium", "en", [], None)
    assert "0 speakers" in text and "hint none" in text
    assert "*(no speech detected)*" in text
