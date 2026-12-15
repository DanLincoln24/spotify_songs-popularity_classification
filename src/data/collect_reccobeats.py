import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.data.prepare_base import DEFAULT_OUTPUT, FEATURES

API = "https://api.reccobeats.com/v1"
TERMS = ["The Hills", "Save Your Tears", "Take My Breath", "I Wanna Be Yours", "Do I Wanna Know", "505", "R U Mine", "Dance Monkey", "Shivers", "Lovely Day", "Summertime Sadness", "Summertime Sadness Remix", "Young and Beautiful", "Video Games", "Born To Die", "Ocean Eyes", "Lovely", "Everything I Wanted", "Bad Romance", "Poker Face", "Just Dance", "Telephone", "Applause", "Born This Way", "Halo", "Crazy In Love", "Single Ladies", "Umbrella", "Diamonds", "Stay With Me", "Set Fire To The Rain", "Skyfall", "Hello", "Easy On Me", "Someone You Loved", "Before You Go", "Forget Me", "Daylight", "Until I Found You", "Golden Hour", "Unstoppable", "Chandelier", "Cheap Thrills", "Titanium", "Wake Me Up", "Levels", "The Nights", "Without Me", "Humble", "Lose Yourself", "Stan", "Mockingbird", "The Real Slim Shady", "Smells Like Teen Spirit", "Come As You Are", "Creep", "No Surprises", "Karma Police", "Californication", "Under The Bridge", "Otherside", "Dreams", "Go Your Own Way", "Every Breath You Take", "Roxanne", "Hotel California", "Africa", "Sweet Child O Mine", "November Rain", "Nothing Else Matters", "Enter Sandman", "Numb", "In The End", "Faint", "What Ive Done", "Blinding Lights", "Shape of You", "Flowers", "As It Was", "Bad Guy", "Believer", "Starboy", "Perfect", "Someone Like You", "Shallow", "Yellow", "Viva La Vida", "Bohemian Rhapsody", "Billie Jean", "Counting Stars", "Another Love", "Heat Waves", "Cruel Summer", "Anti Hero", "Watermelon Sugar", "Bad Habits", "Levitating", "Stay", "Sunflower", "Circles", "Lovely", "One Dance", "Gods Plan", "Rolling in the Deep", "Happier Than Ever", "Uptown Funk", "Take On Me", "Radioactive", "Demons", "Thunder", "Photograph", "Thinking Out Loud", "Dynamite", "Butter", "Seven", "Kill Bill", "Snooze", "Espresso", "Birds of a Feather", "Die With A Smile", "Beautiful Things", "Lose Control", "Stick Season", "Sweater Weather", "Mr Brightside", "love", "heart", "night", "dream", "life", "time", "baby", "world", "blue", "dance", "rain", "fire", "light", "home", "music", "away", "stay", "never", "you", "summer"]
AUDIO = FEATURES[2:-1]


def get(session, path, params):
    for attempt in range(5):
        response = session.get(API + path, params=params, timeout=40)
        if response.status_code != 429:
            response.raise_for_status()
            return response.json()
        delay = response.headers.get("Retry-After", "5")
        time.sleep(float(delay) if delay.isdigit() else 5 * (attempt + 1))
    response.raise_for_status()


def select_pilot(df):
    groups = []
    for label in (0, 1):
        rows = df[df.selection_class == label].sample(frac=1, random_state=42).copy()
        rows["term_order"] = rows.groupby(rows.search_term.str.casefold()).cumcount()
        groups.append(rows.sort_values("term_order", kind="stable").head(25))
    return pd.concat(groups).sample(frac=1, random_state=42)


def write_annotation_batches(df, output_dir):
    if df["image_id"].isna().any() or df["image_id"].duplicated().any():
        raise ValueError("Идентификаторы треков должны быть заполнены и уникальны")

    pilot = select_pilot(df)
    main = df.loc[~df["image_id"].isin(pilot["image_id"])]
    columns = ["image_id"] + FEATURES
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pilot[columns].to_csv(output_dir / "label_studio_pilot.csv", index=False)
    main[columns].to_csv(output_dir / "label_studio_main.csv", index=False)


def collect(output_dir: Path):
    base = pd.read_csv(DEFAULT_OUTPUT)
    normalized = lambda value: str(value).strip().casefold()
    known = {(normalized(row.track_name), normalized(row.artists)) for row in base.itertuples()}
    known_primary = {(normalized(row.track_name), normalized(row.artists.split(";")[0])) for row in base.itertuples()}
    base_features = set(map(tuple, base[AUDIO + ["duration_ms"]].to_numpy()))
    session = requests.Session()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir = output_dir / "reccobeats"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    existing_path = candidates_dir / "reccobeats_candidates.csv"
    legacy_path = output_dir / "reccobeats_candidates.csv"
    input_path = existing_path if existing_path.exists() else legacy_path
    candidates = pd.read_csv(input_path).where(lambda frame: frame.notna(), None).to_dict("records") if input_path.exists() else []
    seen_ids = {row["reccobeats_id"] for row in candidates}
    seen_names = {(normalized(row["track_name"]), normalized(row["artists"])) for row in candidates}
    seen_isrc = {row["isrc"] for row in candidates if row.get("isrc")}
    counts = {label: sum(row["selection_class"] == label for row in candidates) for label in (0, 1)}
    term_counts = {}
    for row in candidates:
        term_key = normalized(row["search_term"])
        term_counts[term_key] = term_counts.get(term_key, 0) + 1
    for term in TERMS:
        term_key = normalized(term)
        if term_counts.get(term_key, 0) >= 25:
            continue
        pages = 1 if counts[0] >= 75 else 4
        for page in range(pages):
            tracks = get(session, "/track/search", {"searchText": term, "size": 50, "page": page}).get("content", [])
            if not tracks:
                break
            ids = [track["id"] for track in tracks if track.get("id")]
            features = []
            for start in range(0, len(ids), 40):
                features.extend(get(session, "/audio-features", {"ids": ",".join(ids[start:start + 40])}).get("content", []))
            by_id = {feature["id"]: feature for feature in features}
            for track in tracks:
                if term_counts.get(term_key, 0) >= 25:
                    break
                popularity = track.get("popularity")
                if not isinstance(popularity, int) or 25 < popularity < 60:
                    continue
                label = 0 if popularity <= 25 else 1
                if counts[label] >= 75:
                    continue
                artists = ";".join(artist["name"] for artist in track.get("artists", []))
                name = (normalized(track.get("trackTitle", "")), normalized(artists))
                isrc = track.get("isrc")
                feature = by_id.get(track["id"])
                if not feature or not all(feature.get(col) is not None for col in AUDIO) or not track.get("durationMs") or not artists or not track.get("trackTitle"):
                    continue
                vector = tuple(feature[col] for col in AUDIO) + (track["durationMs"],)
                if name in known or (name[0], normalized(artists.split(";")[0])) in known_primary or name in seen_names or track["id"] in seen_ids or (isrc and isrc in seen_isrc) or vector in base_features:
                    continue
                row = {"image_id": f"rb_{max((int(row['image_id'][3:]) for row in candidates), default=0)+1:04d}", "track_name": track["trackTitle"], "artists": artists}
                row.update({col: feature[col] for col in AUDIO})
                row["duration_ms"] = track["durationMs"]
                row.update({"reccobeats_id": track["id"], "spotify_url": track.get("href"), "isrc": isrc, "popularity": popularity, "selection_class": label, "source_url": API + "/track/" + track["id"], "access_date": datetime.now(timezone.utc).date().isoformat(), "search_term": term})
                candidates.append(row)
                counts[label] += 1
                term_counts[term_key] = term_counts.get(term_key, 0) + 1
                seen_names.add(name)
                seen_ids.add(track["id"])
                if isrc:
                    seen_isrc.add(isrc)
            pd.DataFrame(candidates).to_csv(existing_path, index=False)
            print("Собрано:", counts, flush=True)
            if min(counts.values()) >= 75 or term_counts.get(term_key, 0) >= 25:
                break
            time.sleep(0.5)
        if min(counts.values()) >= 75:
            break
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(candidates)
    df.to_csv(existing_path, index=False)
    if len(df):
        write_annotation_batches(df, output_dir / "label_studio")
    base_export = base.copy()
    base_export["source"] = "base"
    additions = df[FEATURES].copy()
    additions["is_popular"] = pd.NA
    additions["source"] = "reccobeats"
    additions["image_id"] = df["image_id"]
    dataset_dir = output_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([base_export, additions], ignore_index=True).to_csv(dataset_dir / "base_with_unlabeled.csv", index=False)
    print("Собрано:", counts, "пилот:", min(counts[0], 25) + min(counts[1], 25))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/interim"))
    collect(parser.parse_args().output)
