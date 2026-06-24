"""Canonical schema definitions for the mobile function-calling dataset.

Defines the 5-verb canonical function schema, the 15 shared parameters,
and all mapping tables needed to convert source datasets (mobile_actions,
glaive, hermes) into the unified target format.

This module contains only pure data — no logic, no I/O.
"""

# ---------------------------------------------------------------------------
# Canonical Parameters
# ---------------------------------------------------------------------------

CANONICAL_PARAMS: tuple[str, ...] = (
    "kind",  # Discriminator — always set, identifies the sub-type.
    "query",  # Search input or generic short text.
    "text",  # Long body content: email body, SMS text, note content.
    "subject",  # Email subject line.
    "title",  # Event name, alarm label, contact name, note title.
    "datetime",  # Single point in time (ISO-like string).
    "start_datetime",  # Range start: departure, check-in, event start.
    "end_datetime",  # Range end: return, check-out, event end.
    "source",  # Origin city, source language, or base location.
    "destination",  # Target city, URL, app name, or target language.
    "first_name",  # Given name of a person.
    "last_name",  # Family name of a person.
    "phone_number",  # Phone number string.
    "email",  # Email address string.
    "id",  # Generic identifier (order, contact, track, flight).
)

# ---------------------------------------------------------------------------
# Canonical Tool Definitions
# ---------------------------------------------------------------------------

TOOL_DESCRIPTIONS: dict[str, str] = {
    "search": (
        "Searches for information or content of a specified kind, "
        "such as flights, hotels, weather, music, or web results."
    ),
    "create": (
        "Creates or schedules a new item of a specified kind, "
        "such as a calendar event, contact, alarm, reminder, or note."
    ),
    "send": ("Sends a message of a specified kind, such as an email, SMS, or instant message."),
    "start": (
        "Launches, opens, or activates a feature or service of a specified kind, "
        "such as the camera, a map, a phone call, or a translation."
    ),
    "stop": (
        "Closes, stops, or deactivates a feature or service of a specified kind, "
        "such as the flashlight, Wi-Fi, or Bluetooth."
    ),
}

# Parameters that are semantically meaningful for each verb.
# Parameters NOT in this set are set to None in tool definitions.
TOOL_ACTIVE_PARAMS: dict[str, frozenset[str]] = {
    "search": frozenset({
        "kind",
        "query",
        "source",
        "destination",
        "start_datetime",
        "end_datetime",
    }),
    "create": frozenset({
        "kind",
        "title",
        "text",
        "subject",
        "datetime",
        "start_datetime",
        "end_datetime",
        "first_name",
        "last_name",
        "phone_number",
        "email",
    }),
    "send": frozenset({
        "kind",
        "destination",
        "subject",
        "text",
        "first_name",
        "last_name",
        "phone_number",
    }),
    "start": frozenset({
        "kind",
        "query",
        "text",
        "source",
        "destination",
        "first_name",
        "last_name",
        "phone_number",
        "id",
    }),
    "stop": frozenset({
        "kind",
    }),
}

# Human-readable descriptions for each canonical parameter, per verb.
# Used to build the 'properties' block of each tool definition.
PARAM_DESCRIPTIONS: dict[str, dict[str, str]] = {
    # ruff: noqa: E501
    "kind": {
        "search": "The type of content to search for. One of: 'flight', 'hotel', 'web', 'music', 'weather', 'restaurant', 'stock_prices', 'products', 'movies', 'games'.",
        "create": "The type of item to create. One of: 'calendar_event', 'contact', 'alarm', 'reminder', 'note', 'photo_album'.",
        "send": "The type of message to send. One of: 'email', 'sms', 'message'.",
        "start": "The feature or service to start. One of: 'map', 'camera', 'browser', 'app', 'flashlight', 'wifi', 'bluetooth', 'mic', 'call', 'translate', 'music', 'alarm', 'wifi_settings', 'calc', 'text_to_speech_agent', 'speech_to_text_agent', 'text_agent', 'files', 'weather'.",
        "stop": "The feature or service to stop. One of: 'flashlight', 'wifi', 'bluetooth', 'music', 'alarm', 'call', 'mic', 'camera'.",
    },
    "query": {
        "search": "The search query or keywords.",
        "start": "The text to translate, the search term for music, or the query for web browsing.",
    },
    "text": {
        "create": "The body or content of the item (e.g. note content).",
        "send": "The body of the message or email.",
        "start": "The text to translate.",
    },
    "subject": {
        "create": "The subject line (for email-type items).",
        "send": "The subject line of the email.",
    },
    "title": {
        "create": "The title or name of the item (event title, alarm label, contact name).",
    },
    "datetime": {
        "create": "The date and time for the item (e.g. alarm time, event time).",
    },
    "start_datetime": {
        "search": "The start date/time of the range (e.g. departure date, check-in date).",
        "create": "The start date/time of the item (e.g. event start).",
    },
    "end_datetime": {
        "search": "The end date/time of the range (e.g. return date, check-out date).",
        "create": "The end date/time of the item (e.g. event end).",
    },
    "source": {
        "search": "The origin city or departure location.",
        "start": "The source language for translation.",
    },
    "destination": {
        "search": "The destination city or target location.",
        "send": "The recipient's email address or phone number.",
        "start": "The target language, URL, or app name.",
    },
    "first_name": {
        "create": "The first name of the contact.",
        "send": "The first name of the recipient.",
        "start": "The first name of the person to call.",
    },
    "last_name": {
        "create": "The last name of the contact.",
        "send": "The last name of the recipient.",
        "start": "The last name of the person to call.",
    },
    "phone_number": {
        "create": "The phone number of the contact.",
        "send": "The phone number of the recipient (for SMS).",
        "start": "The phone number to call.",
    },
    "email": {
        "create": "The email address of the contact.",
    },
    "id": {
        "start": "A generic identifier (e.g. app name, song ID, contact ID).",
    },
}

# ---------------------------------------------------------------------------
# Function → (verb, kind) Mapping
# ---------------------------------------------------------------------------

FUNCTION_KIND_MAP: dict[str, tuple[str, str]] = {
    # --- mobile_actions originals ---
    "create_calendar_event": ("create", "calendar_event"),
    "create_contact": ("create", "contact"),
    "open_wifi_settings": ("start", "wifi_settings"),
    "send_email": ("send", "email"),
    "show_map": ("start", "map"),
    "turn_on_flashlight": ("start", "flashlight"),
    "turn_off_flashlight": ("stop", "flashlight"),
    # --- search ---
    "search_flights": ("search", "flight"),
    "search_flight": ("search", "flight"),
    "book_flight": ("search", "flight"),
    "search_hotels": ("search", "hotel"),
    "search_hotel": ("search", "hotel"),
    "book_hotel": ("search", "hotel"),
    "search_web": ("search", "web"),
    "web_search": ("search", "web"),
    "search_internet": ("search", "web"),
    "search_query": ("search", "web"),
    "search_music": ("search", "music"),
    "search_song": ("search", "music"),
    "get_weather": ("search", "weather"),
    "get_weather_forecast": ("search", "weather"),
    "check_weather": ("search", "weather"),
    "fetch_weather": ("search", "weather"),
    "get_current_weather": ("search", "weather"),
    "find_restaurants": ("search", "restaurant"),
    "search_restaurants": ("search", "restaurant"),
    # --- search (extra variants from coverage audit) ---
    "get_flight_options": ("search", "flight"),
    "book_flights": ("search", "flight"),
    "find_available_flights": ("search", "flight"),
    "find_flights": ("search", "flight"),
    "get_available_hotels": ("search", "hotel"),
    "search_vacation_packages": ("search", "hotel"),
    "search_travel_deals": ("search", "flight"),
    "fetch_weather_data": ("search", "weather"),
    "get_hourly_weather_forecast": ("search", "weather"),
    "search_local_deals": ("search", "web"),
    "google_search": ("search", "web"),
    "search_duckduckgo": ("search", "web"),
    "search_music_apps": ("search", "app"),
    "get_movie_recommendations": ("search", "movies"),
    "get_trending_games": ("search", "games"),
    "search_products": ("search", "products"),
    "search_amazon_products": ("search", "products"),
    "fetch_product_details": ("search", "products"),
    # --- create ---
    "create_event": ("create", "calendar_event"),
    "add_calendar_event": ("create", "calendar_event"),
    "add_event": ("create", "calendar_event"),
    "add_contact": ("create", "contact"),
    "save_contact": ("create", "contact"),
    "new_contact": ("create", "contact"),
    "set_alarm": ("create", "alarm"),
    "create_alarm": ("create", "alarm"),
    "add_alarm": ("create", "alarm"),
    "set_reminder": ("create", "reminder"),
    "add_reminder": ("create", "reminder"),
    "create_reminder": ("create", "reminder"),
    "add_note": ("create", "note"),
    "create_note": ("create", "note"),
    "take_note": ("create", "note"),
    # --- create (extra variants) ---
    "createCalendarEvent": ("create", "calendar_event"),
    "createNote": ("create", "note"),
    "create_medication_reminder": ("create", "reminder"),
    "add_contact_to_outlook": ("create", "contact"),
    "update_contact_phone_number": ("create", "contact"),
    "create_directory": ("create", "files"),
    "create_photo_album": ("create", "photo_album"),
    "book_appointment": ("create", "calendar_event"),
    "schedule_appointment": ("create", "calendar_event"),
    # --- send ---
    "send_sms": ("send", "sms"),
    "send_text": ("send", "sms"),
    "send_text_message": ("send", "sms"),
    "send_message": ("send", "message"),
    # --- send (extra variants) ---
    "send_iMessage": ("send", "message"),
    "send_chat_message": ("send", "message"),
    "share_photo": ("send", "photo"),
    "share_music": ("send", "music"),
    "share_photo_album": ("send", "photo_album"),
    "share_event": ("send", "calendar_event"),
    "share_calendar_event": ("send", "calendar_event"),
    "share_note": ("send", "note"),
    # --- start ---
    "open_camera": ("start", "camera"),
    "launch_camera": ("start", "camera"),
    "open_browser": ("start", "browser"),
    "launch_browser": ("start", "browser"),
    "open_app": ("start", "app"),
    "launch_app": ("start", "app"),
    "open_map": ("start", "map"),
    "navigate": ("start", "map"),
    "navigate_to": ("start", "map"),
    "make_call": ("start", "call"),
    "call_contact": ("start", "call"),
    "phone_call": ("start", "call"),
    "make_phone_call": ("start", "call"),
    "translate_text": ("start", "translate"),
    "translate": ("start", "translate"),
    "play_music": ("start", "music"),
    "play_song": ("start", "music"),
    "enable_wifi": ("start", "wifi"),
    "turn_on_wifi": ("start", "wifi"),
    "activate_wifi": ("start", "wifi"),
    "enable_bluetooth": ("start", "bluetooth"),
    "turn_on_bluetooth": ("start", "bluetooth"),
    "activate_bluetooth": ("start", "bluetooth"),
    "activate_flashlight": ("start", "flashlight"),
    "enable_flashlight": ("start", "flashlight"),
    "turn_on_mic": ("start", "mic"),
    "activate_mic": ("start", "mic"),
    # --- start (extra variants) ---
    "initialize_browser": ("start", "browser"),
    "open_multiple_windows": ("start", "browser"),
    "activate_voice_search": ("start", "browser"),
    "launch_android_app": ("start", "app"),
    "play_game": ("start", "app"),
    "launch_game": ("start", "app"),
    "open_game": ("start", "app"),
    "translate_phrases": ("start", "translate"),
    "start_audio_recording": ("start", "mic"),
    "start_conference_call": ("start", "call"),
    # --- stop ---
    "disable_wifi": ("stop", "wifi"),
    "turn_off_wifi": ("stop", "wifi"),
    "deactivate_wifi": ("stop", "wifi"),
    "disable_bluetooth": ("stop", "bluetooth"),
    "turn_off_bluetooth": ("stop", "bluetooth"),
    "deactivate_bluetooth": ("stop", "bluetooth"),
    "stop_music": ("stop", "music"),
    "pause_music": ("stop", "music"),
    "turn_off_mic": ("stop", "mic"),
    "deactivate_mic": ("stop", "mic"),
    "deactivate_flashlight": ("stop", "flashlight"),
    "disable_flashlight": ("stop", "flashlight"),
    # --- speech, sub_agents ---
    "synthesize_speech": ("start", "text_to_speech_agent"),
    "transcribe_audio": ("start", "speech_to_text_agent"),
    "get_random_quote": ("start", "text_agent"),
    "generate_password": ("start", "text_agent"),
    "list_directory_contents": ("start", "files"),
}

# ---------------------------------------------------------------------------
# Parameter Name → Canonical Parameter Mapping
# ---------------------------------------------------------------------------

PARAM_MAP: dict[str, str] = {
    # query
    "query": "query",
    "search_query": "query",
    "search_term": "query",
    "keyword": "query",
    "keywords": "query",
    "search_text": "query",
    # text (body / message content)
    "text": "text",
    "body": "text",
    "message_body": "text",
    "content": "text",
    "message": "text",
    "note_content": "text",
    "note_text": "text",
    "email_body": "text",
    # subject
    "subject": "subject",
    "email_subject": "subject",
    # title
    "title": "title",
    "name": "title",
    "label": "title",
    "event_name": "title",
    "event_title": "title",
    "alarm_name": "title",
    "alarm_label": "title",
    "contact_name": "title",
    "note_title": "title",
    "reminder_title": "title",
    # datetime
    "datetime": "datetime",
    "time": "datetime",
    "scheduled_time": "datetime",
    "alarm_time": "datetime",
    "reminder_time": "datetime",
    "event_time": "datetime",
    # start_datetime
    "start_date": "start_datetime",
    "start_time": "start_datetime",
    "from_date": "start_datetime",
    "departure_date": "start_datetime",
    "check_in": "start_datetime",
    "check_in_date": "start_datetime",
    "start_datetime": "start_datetime",
    # end_datetime
    "end_date": "end_datetime",
    "end_time": "end_datetime",
    "to_date": "end_datetime",
    "return_date": "end_datetime",
    "check_out": "end_datetime",
    "check_out_date": "end_datetime",
    "end_datetime": "end_datetime",
    # source
    "source": "source",
    "from": "source",
    "base": "source",
    "source_language": "source",
    "from_language": "source",
    "origin": "source",
    "origin_city": "source",
    "departure_city": "source",
    # destination
    "to": "destination",
    "destination": "destination",
    "target": "destination",
    "url": "destination",
    "target_language": "destination",
    "to_language": "destination",
    "location": "destination",
    "destination_city": "destination",
    "arrival_city": "destination",
    "address": "destination",
    # first_name
    "first_name": "first_name",
    "given_name": "first_name",
    # last_name
    "last_name": "last_name",
    "surname": "last_name",
    "family_name": "last_name",
    # phone_number
    "phone_number": "phone_number",
    "phone": "phone_number",
    "contact_number": "phone_number",
    "mobile_number": "phone_number",
    # email
    "email": "email",
    "email_address": "email",
    "recipient_email": "email",
    # id
    "id": "id",
    "order_id": "id",
    "contact_id": "id",
    "track_id": "id",
    "flight_id": "id",
    "song_id": "id",
    "app_id": "id",
}
