# ruff: noqa: E501, S311
# E501: lines to long
# S311: Standard pseudo-random generators are not suitable for cryptographic purposes
"""Synthetic data generator for function-calling dataset.

Generates high-entropy training examples using structured templates
and rich vocabularies to systematically cover all 5 canonical verbs
and allowed kind values, avoiding hardcoded values.
"""

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from src.data.row_builder import build_structured_row

# ---------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------

GAMES = [
    "candy crush", "subway surfers", "clash of clans", "pubg mobile", "minecraft",
    "angry birds", "roblox", "among us", "genshin impact", "temple run",
    "trivia crack", "words with friends", "sudoku", "chess master", "monopoly go",
    "pokemon go", "solitaire", "fortnite", "hearthstone", "temple run 2",
    "angry birds 2", "monopoly", "tetris", "fruit ninja", "pac-man",
    "crossy road", "plants vs zombies", "doodle jump", "hill climb racing", "clash royale",
    "brawl stars", "apex legends", "call of duty mobile", "mortal kombat", "asphalt 9",
    "real racing 3", "need for speed"
]

APPS = [
    "instagram", "youtube", "spotify", "netflix", "whatsapp", "google maps",
    "chrome", "tiktok", "twitter", "uber", "doordash", "slack", "zoom",
    "gmail", "outlook", "safari", "discord", "pinterest", "reddit", "linkedin",
    "airbnb", "tripadvisor", "hulu", "disney plus", "telegram", "signal",
    "viber", "skype", "teams", "trello", "asana", "notion", "evernote",
    "keep", "dropbox", "drive", "onedrive", "box", "tumblr", "medium",
    "quora", "wikipedia", "amazon", "ebay", "aliexpress", "shein", "temu"
]

CITIES = [
    "Paris",
    "London",
    "New York",
    "Tokyo",
    "Rome",
    "Sydney",
    "Barcelona",
    "Berlin",
    "Dubai",
    "Los Angeles",
    "Chicago",
    "San Francisco",
    "Miami",
    "Toronto",
    "Vancouver",
    "Seattle",
    "Boston",
    "Austin",
    "Dublin",
    "Singapore",
    "Hong Kong",
    "Seoul",
    "Bangkok",
    "Mumbai",
    "Cairo",
]

QUERIES = [
    "best coffee shops nearby", "weather tomorrow morning", "how to bake sourdough",
    "distance to public library", "latest news on artificial intelligence",
    "restaurants with vegetarian options", "upcoming movie releases",
    "train schedule to downtown", "how many calories in an apple", "definition of ephemeral",
    "historical facts about ancient egypt", "quantum computing basics", "how to tie a tie",
    "local recycling guidelines", "best movies of 2025", "eiffel tower height",
    "caffeine content of green tea", "how to write a cover letter", "git branching strategy",
    "python decorator examples", "capital of australia", "history of space exploration",
    "gardening tips for beginners", "easy dinner recipes", "meditation techniques"
]

SUBJECTS = [
    "Meeting details for next Monday",
    "Quick question regarding the project",
    "Dinner reservation details",
    "Flight confirmation number",
    "Checking in on your weekend",
    "Important updates to document guidelines",
    "Happy Birthday!",
    "Lunch tomorrow?",
    "Follow up from last discussion",
]

MESSAGES = [
    "Hey! Just checking if we are still on for dinner tonight.",
    "Please find the attached document containing project outlines.",
    "Can you send me the address of the restaurant?",
    "Running a bit late, should be there in ten minutes.",
    "Thank you for the wonderful recommendation yesterday!",
    "Are you free for a quick phone call sometime this afternoon?",
]

FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael",
    "Elizabeth", "William", "Linda", "David", "Barbara", "Richard", "Susan",
    "Joseph", "Jessica", "Thomas", "Sarah", "Charles", "Karen", "Christopher",
    "Nancy", "Daniel", "Lisa", "Matthew", "Betty", "Anthony", "Margaret",
    "Mark", "Sandra", "Donald", "Ashley", "Steven", "Kimberly", "Paul", "Emily"
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson",
    "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee",
    "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez"
]

ALARM_TITLES = [
    "Wake up",
    "Morning gym session",
    "Pick up kids",
    "Take medicine",
    "Flight check-in",
    "Water the plants",
    "Meeting reminder",
]

GENRES = [
    "comedy",
    "action",
    "sci-fi",
    "thriller",
    "horror",
    "drama",
    "documentary",
    "romance",
    "adventure",
    "fantasy",
    "anime",
    "independent",
]

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

TEMPLATES = [
    # search (flight, hotel, web, music, weather, restaurant, stock_prices, products, movies, games)
    {
        "verb": "search",
        "kind": "flight",
        "templates": [
            ("Find flights from {source} to {destination}", {"source": True, "destination": True}),
            (
                "Search flight deals from {source} to {destination}",
                {"source": True, "destination": True},
            ),
            (
                "Are there flights departing from {source} heading to {destination}",
                {"source": True, "destination": True},
            ),
        ],
    },
    {
        "verb": "search",
        "kind": "hotel",
        "templates": [
            ("Look for hotels in {destination}", {"destination": True}),
            ("Find a nice hotel reservation in {destination}", {"destination": True}),
            ("Search accommodation options around {destination}", {"destination": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "web",
        "templates": [
            ("Search the web for {query}", {"query": True}),
            ("Google search {query}", {"query": True}),
            ("Lookup {query} on the internet", {"query": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "music",
        "templates": [
            ("Search music for {query}", {"query": True}),
            ("Find the song {query}", {"query": True}),
            ("Look up track {query} on spotify", {"query": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "weather",
        "templates": [
            ("What is the weather forecast in {destination}", {"destination": True}),
            ("Check the weather around {destination}", {"destination": True}),
            ("Is it going to rain in {destination} tomorrow", {"destination": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "restaurant",
        "templates": [
            ("Find restaurants in {destination}", {"destination": True}),
            ("Search top rated places to eat around {destination}", {"destination": True}),
            ("Look up local cafes near {destination}", {"destination": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "stock_prices",
        "templates": [
            ("Search the stock price of {query}", {"query": True}),
            ("How is the stock market doing for {query} today", {"query": True}),
            ("Check financial trends for {query} ticker", {"query": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "products",
        "templates": [
            ("Search amazon products for {query}", {"query": True}),
            ("Find {query} on online store", {"query": True}),
            ("Look up reviews and pricing for {query}", {"query": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "movies",
        "templates": [
            ("Find {query} movies showing nearby", {"query": True}),
            ("Search movie recommendations for {query}", {"query": True}),
            ("Look up popular {query} films", {"query": True}),
        ],
    },
    {
        "verb": "search",
        "kind": "games",
        "templates": [
            ("Search the store for trending {query} games", {"query": True}),
            ("Find top {query} games available on mobile", {"query": True}),
        ],
    },
    # create (calendar_event, contact, alarm, reminder, note, photo_album)
    {
        "verb": "create",
        "kind": "calendar_event",
        "templates": [
            ("Create a calendar event titled {title} for {datetime}", {"title": True, "datetime": True}),
            ("Add event {title} to my calendar schedule for {datetime}", {"title": True, "datetime": True}),
            ("Schedule a new appointment called {title} at {datetime}", {"title": True, "datetime": True}),
        ],
    },
    {
        "verb": "create",
        "kind": "contact",
        "templates": [
            (
                "Create a contact named {first_name} {last_name}",
                {"first_name": True, "last_name": True},
            ),
            (
                "Save a new contact for {first_name} {last_name}",
                {"first_name": True, "last_name": True},
            ),
        ],
    },
    {
        "verb": "create",
        "kind": "alarm",
        "templates": [
            ("Set an alarm labeled {title} for {datetime}", {"title": True, "datetime": True}),
            ("Create a morning alarm called {title} at {datetime}", {"title": True, "datetime": True}),
        ],
    },
    {
        "verb": "create",
        "kind": "reminder",
        "templates": [
            ("Remind me to {title} at {datetime}", {"title": True, "datetime": True}),
            ("Create a reminder to {title} for {datetime}", {"title": True, "datetime": True}),
        ],
    },
    {
        "verb": "create",
        "kind": "note",
        "templates": [
            ("Create a new note about {title}", {"title": True}),
            ("Take a note: {text}", {"text": True}),
        ],
    },
    {
        "verb": "create",
        "kind": "photo_album",
        "templates": [
            ("Create a new photo album named {title}", {"title": True}),
            ("Add an album called {title} to my photos app", {"title": True}),
        ],
    },
    # send (email, sms, message)
    {
        "verb": "send",
        "kind": "email",
        "templates": [
            (
                "Send an email to {first_name} about {subject} saying {text}",
                {"first_name": True, "subject": True, "text": True},
            ),
            (
                "Compose email to {first_name} with subject {subject}",
                {"first_name": True, "subject": True},
            ),
        ],
    },
    {
        "verb": "send",
        "kind": "sms",
        "templates": [
            ("Send an SMS to {first_name} saying {text}", {"first_name": True, "text": True}),
            ("Text {first_name} that {text}", {"first_name": True, "text": True}),
        ],
    },
    {
        "verb": "send",
        "kind": "message",
        "templates": [
            (
                "Send a chat message to {first_name} saying {text}",
                {"first_name": True, "text": True},
            ),
        ],
    },
    # start (map, camera, browser, app, flashlight, wifi, bluetooth, mic, call, translate, music,
    # alarm, wifi_settings, text_to_speech_agent, speech_to_text_agent, text_agent, files, weather)
    {
        "verb": "start",
        "kind": "map",
        "templates": [
            ("Open map and show directions to {destination}", {"destination": True}),
            ("Navigate me to {destination}", {"destination": True}),
        ],
    },
    {
        "verb": "start",
        "kind": "camera",
        "templates": [
            ("Open camera to take a picture", {}),
            ("Launch camera app now", {}),
        ],
    },
    {
        "verb": "start",
        "kind": "browser",
        "templates": [
            ("Launch browser to lookup {destination}", {"destination": True}),
            ("Open safari web browser with URL {destination}", {"destination": True}),
        ],
    },
    {
        "verb": "start",
        "kind": "app",
        "templates": [
            ("Open the app {id}", {"id": True}),
            ("Launch {id} application", {"id": True}),
            ("I'd like to play {id}", {"id": True}),
        ],
    },
    {
        "verb": "start",
        "kind": "flashlight",
        "templates": [
            ("Turn on flashlight", {}),
            ("Enable the camera flashlight", {}),
        ],
    },
    {
        "verb": "start",
        "kind": "wifi",
        "templates": [
            ("Turn on wifi connection", {}),
            ("Enable my local wireless networking", {}),
        ],
    },
    {
        "verb": "start",
        "kind": "bluetooth",
        "templates": [
            ("Enable bluetooth now", {}),
            ("Turn on wireless bluetooth radio link", {}),
        ],
    },
    {
        "verb": "start",
        "kind": "mic",
        "templates": [
            ("Activate microphone now", {}),
            ("Turn on standard recording mic link", {}),
        ],
    },
    {
        "verb": "start",
        "kind": "call",
        "templates": [
            (
                "Make a phone call to {first_name} {last_name}",
                {"first_name": True, "last_name": True},
            ),
            ("Call {first_name} on mobile", {"first_name": True}),
        ],
    },
    {
        "verb": "start",
        "kind": "translate",
        "templates": [
            (
                "Translate {text} from {source} to {destination}",
                {"text": True, "source": True, "destination": True},
            ),
        ],
    },
    {
        "verb": "start",
        "kind": "music",
        "templates": [
            ("Play some music matching {query}", {"query": True}),
            ("Start streaming track {query}", {"query": True}),
        ],
    },
    {
        "verb": "start",
        "kind": "text_to_speech_agent",
        "templates": [
            ("Read out loud the following text: {text}", {"text": True}),
            ("Synthesize speech for this content: {text}", {"text": True}),
        ],
    },
    {
        "verb": "start",
        "kind": "speech_to_text_agent",
        "templates": [
            ("Transcribe this voice recording file", {}),
            ("Run speech to text conversion for my message", {}),
        ],
    },
    {
        "verb": "start",
        "kind": "text_agent",
        "templates": [
            ("Generate a random quote for my display", {}),
            ("Generate a random password to secure my wallet", {}),
        ],
    },
    {
        "verb": "start",
        "kind": "files",
        "templates": [
            ("Create a new directory at destination {destination}", {"destination": True}),
            ("List all folder files inside path {destination}", {"destination": True}),
        ],
    },
    {
        "verb": "start",
        "kind": "weather",
        "templates": [
            ("Launch weather details checker widget", {}),
            ("Start current weather report overview app", {}),
        ],
    },
    # stop
    {
        "verb": "stop",
        "kind": "flashlight",
        "templates": [
            ("Turn off flashlight", {}),
            ("Deactivate my flashlight bulb", {}),
        ],
    },
    {
        "verb": "stop",
        "kind": "wifi",
        "templates": [
            ("Turn off wireless link", {}),
            ("Deactivate wifi local network", {}),
        ],
    },
    {
        "verb": "stop",
        "kind": "bluetooth",
        "templates": [
            ("Disable bluetooth interface", {}),
            ("Turn off bluetooth link", {}),
        ],
    },
    {
        "verb": "stop",
        "kind": "music",
        "templates": [
            ("Stop playing current music track", {}),
            ("Pause my audio playback", {}),
        ],
    },
]

# ---------------------------------------------------------------------------
# Builder logic
# ---------------------------------------------------------------------------


def generate_entity(field: str) -> str:
    """Provides a randomized entity value based on field key."""
    if field == "source":
        return random.choice(CITIES)
    if field == "destination":
        return random.choice(CITIES)
    if field == "query":
        return random.choice(QUERIES)
    if field == "title":
        return random.choice(ALARM_TITLES)
    if field == "subject":
        return random.choice(SUBJECTS)
    if field == "text":
        return random.choice(MESSAGES)
    if field == "first_name":
        return random.choice(FIRST_NAMES)
    if field == "last_name":
        return random.choice(LAST_NAMES)
    if field == "id":
        # Can choose either app name or game name
        return random.choice(GAMES + APPS)
    return "example_value"


def generate_timestamp() -> tuple[str, str]:
    """Generates realistic date values."""
    start = datetime(2025, 1, 1)
    delta = timedelta(
        days=random.randint(0, 700),
        seconds=random.randint(0, 86400),
    )
    dt = start + delta
    return dt.strftime("%Y-%m-%dT%H:%M:%S"), dt.strftime("%A")


def generate_relative_datetime(ref_dt_str: str) -> tuple[str, str]:
    """Generates a relative human-readable datetime query string and its exact target ISO datetime."""
    ref_dt = datetime.strptime(ref_dt_str, "%Y-%m-%dT%H:%M:%S")

    options = [
        (1, 12, 0, "tomorrow at noon", "T12:00:00"),
        (1, 15, 0, "tomorrow at 3 PM", "T15:00:00"),
        (2, 9, 0, "in two days at 9 AM", "T09:00:00"),
        (0, 2, 0, "in two hours", None),
        (7, 10, 0, "next week at 10 AM", "T10:00:00"),
    ]
    # Add day of week offsets
    weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    target_day_idx = random.randint(0, 6)
    target_day = weekdays[target_day_idx]

    days_ahead = target_day_idx - ref_dt.weekday()
    if days_ahead <= 0:
        days_ahead += 7
    options.append((days_ahead, 14, 0, f"next {target_day} at 2 PM", "T14:00:00"))
    options.append((days_ahead, 9, 30, f"next {target_day} at 9:30 AM", "T09:30:00"))

    choice = random.choice(options)
    days, hours, minutes, query_str, time_str = choice

    target_dt = ref_dt + timedelta(days=days)
    if time_str is not None:
        target_dt_str = target_dt.strftime("%Y-%m-%d") + time_str
    else:
        target_dt = target_dt.replace(hour=(ref_dt.hour + hours) % 24, minute=(ref_dt.minute + minutes) % 60)
        target_dt_str = target_dt.strftime("%Y-%m-%dT%H:%M:%S")

    return query_str, target_dt_str


def generate_single_row(group: dict) -> dict:
    """Crafts one canonical row based on a selected template group configuration.

    1. High-level role:
       Selects a random template from the group, populates slot values, and
       assembles a structured canonical row via build_structured_row.
       Always stamps source="synthetic" on the returned row.

    2. Arguments:
       group (dict): A template group with 'verb', 'kind', and 'templates' keys.

    3. Return types:
       dict: Canonical row with source, tools, messages fields.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> row = generate_single_row(random.choice(TEMPLATES))
    """
    verb = group["verb"]
    kind = group["kind"]
    pattern, slot_config = random.choice(group["templates"])

    dt, day = generate_timestamp()

    # Handle datetime slots specially
    slots = {}
    target_args = {}
    for slot in slot_config:
        if slot == "datetime":
            query_val, target_val = generate_relative_datetime(dt)
            slots["datetime"] = query_val
            target_args["datetime"] = target_val
        else:
            val = generate_entity(slot)
            slots[slot] = val
            target_args[slot] = val

    query = pattern.format(**slots)
    calls = [{"verb": verb, "kind": kind, "mapped_args": target_args}]
    return build_structured_row("synthetic", calls, query, day, dt)


def run_generator(count: int, output_file: str) -> None:
    """Runs high-entropy generation to yield target counts."""
    results = []
    print(f"🎲 Generating {count} synthetic examples using template variations...")

    for _ in range(count):
        group = random.choice(TEMPLATES)
        results.append(generate_single_row(group))

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ Saved generated canonical rows to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic dataset row generator.")
    parser.add_argument("--count", type=int, default=15000, help="Number of rows to generate.")
    parser.add_argument("--output", type=str, default="data/synthetic.jsonl", help="Output path.")
    args = parser.parse_args()

    run_generator(args.count, args.output)
