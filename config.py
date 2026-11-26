"""Central configuration: models, datasets, language specs, tiers (paper Table I), label texts."""
import os
from pathlib import Path

ROOT = Path(__file__).parent
CACHE = Path(os.environ.get("ROUTING_CACHE", ROOT / "cache"))
RESULTS = Path(os.environ.get("ROUTING_RESULTS", ROOT / "results"))

MULTI_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EN_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"
NLLB_MODEL = "facebook/nllb-200-distilled-600M"


def L(cfg, nllb, opus=None):
    # cfg: HF dataset config name; nllb: NLLB source code; opus: OPUS-MT source code (None -> NLLB)
    return dict(cfg=cfg, nllb=nllb, opus=opus)


# ---------------- SIB-200 (7-way topic classification) ----------------
SIB_LANGS = {
    "en": L("eng_Latn", "eng_Latn"),
    "fr": L("fra_Latn", "fra_Latn", "fr"),
    "de": L("deu_Latn", "deu_Latn", "de"),
    "es": L("spa_Latn", "spa_Latn", "es"),
    "zh": L("zho_Hans", "zho_Hans", "zh"),
    "ar": L("arb_Arab", "arb_Arab", "ar"),
    "tr": L("tur_Latn", "tur_Latn", "tr"),
    "ja": L("jpn_Jpan", "jpn_Jpan", "ja"),
    "pl": L("pol_Latn", "pol_Latn", "pl"),
    "nl": L("nld_Latn", "nld_Latn", "nl"),
    "sw": L("swh_Latn", "swh_Latn"),          # NLLB (paper)
    "bn": L("ben_Beng", "ben_Beng", "bn"),    # OPUS-MT (paper)
    "te": L("tel_Telu", "tel_Telu"),          # NLLB (paper)
    "am": L("amh_Ethi", "amh_Ethi"),          # NLLB (paper)
    "af": L("afr_Latn", "afr_Latn", "af"),    # OPUS-MT (paper)
}
SIB_TIERS = {
    "high": ["en", "fr", "de", "es", "zh"],
    "mid": ["ar", "tr", "ja", "pl", "nl"],
    "low": ["sw", "bn", "te", "am", "af"],
}
SIB_LABELS = ["science/technology", "travel", "politics", "sports",
              "health", "entertainment", "geography"]

# ---------------- MASSIVE (60-way intent classification) ----------------
MASSIVE_LANGS = {
    "en": L("en-US", "eng_Latn"),
    "fr": L("fr-FR", "fra_Latn", "fr"),
    "de": L("de-DE", "deu_Latn", "de"),
    "es": L("es-ES", "spa_Latn", "es"),
    "pt": L("pt-PT", "por_Latn"),             # NLLB (paper)
    "ar": L("ar-SA", "arb_Arab", "ar"),
    "tr": L("tr-TR", "tur_Latn", "tr"),
    "pl": L("pl-PL", "pol_Latn", "pl"),
    "nl": L("nl-NL", "nld_Latn", "nl"),
    "ro": L("ro-RO", "ron_Latn"),             # NLLB (paper)
    "sw": L("sw-KE", "swh_Latn"),
    "te": L("te-IN", "tel_Telu"),
    "bn": L("bn-BD", "ben_Beng", "bn"),
    "am": L("am-ET", "amh_Ethi"),
    "af": L("af-ZA", "afr_Latn", "af"),
}
MASSIVE_TIERS = {
    "high": ["en", "fr", "de", "es", "pt"],
    "mid": ["ar", "tr", "pl", "nl", "ro"],
    "low": ["sw", "te", "bn", "am", "af"],
}
MASSIVE_DESCRIPTIONS = {
    "alarm_query": "check my alarms", "alarm_remove": "delete an alarm", "alarm_set": "set an alarm",
    "audio_volume_down": "turn the volume down", "audio_volume_mute": "mute the volume",
    "audio_volume_other": "change the volume to a level", "audio_volume_up": "turn the volume up",
    "calendar_query": "ask about calendar events", "calendar_remove": "delete a calendar event",
    "calendar_set": "add an event to the calendar", "cooking_query": "ask a cooking question",
    "cooking_recipe": "ask for a recipe", "datetime_convert": "convert time between time zones",
    "datetime_query": "ask about the current date or time", "email_addcontact": "add an email contact",
    "email_query": "check emails", "email_querycontact": "look up an email contact",
    "email_sendemail": "send an email", "general_greet": "greet the assistant",
    "general_joke": "tell me a joke", "general_quirky": "casual chit-chat or quirky question",
    "iot_cleaning": "start the robot vacuum cleaner", "iot_coffee": "make coffee with the coffee machine",
    "iot_hue_lightchange": "change the color of the lights", "iot_hue_lightdim": "dim the lights",
    "iot_hue_lightoff": "turn the lights off", "iot_hue_lighton": "turn the lights on",
    "iot_hue_lightup": "brighten the lights", "iot_wemo_off": "turn off a smart plug",
    "iot_wemo_on": "turn on a smart plug", "lists_createoradd": "create a list or add an item to a list",
    "lists_query": "read out a list", "lists_remove": "remove an item or list",
    "music_dislikeness": "say I dislike this song", "music_likeness": "say I like this song",
    "music_query": "ask about the current song or artist",
    "music_settings": "change music settings like shuffle or repeat", "news_query": "ask for the news",
    "play_audiobook": "play an audiobook", "play_game": "play a game", "play_music": "play music",
    "play_podcasts": "play a podcast", "play_radio": "play a radio station",
    "qa_currency": "ask about currency exchange rates", "qa_definition": "ask for the definition of a word",
    "qa_factoid": "ask a general knowledge question", "qa_maths": "ask a math question",
    "qa_stock": "ask about stock prices", "recommendation_events": "recommend events to attend",
    "recommendation_locations": "recommend places or restaurants", "recommendation_movies": "recommend movies",
    "social_post": "post on social media", "social_query": "check social media",
    "takeaway_order": "order takeaway food", "takeaway_query": "check on a takeaway order",
    "transport_query": "ask about public transport", "transport_taxi": "book a taxi",
    "transport_ticket": "buy a transport ticket", "transport_traffic": "ask about traffic conditions",
    "weather_query": "ask about the weather",
}
MASSIVE_INTENTS = sorted(MASSIVE_DESCRIPTIONS)
assert len(MASSIVE_INTENTS) == 60

DATASETS = {
    "sib200": dict(hf="Davlan/sib200", langs=SIB_LANGS, tiers=SIB_TIERS,
                   labels=SIB_LABELS, label_texts=SIB_LABELS),
    "massive": dict(hf="AmazonScience/massive", langs=MASSIVE_LANGS, tiers=MASSIVE_TIERS,
                    labels=MASSIVE_INTENTS,
                    label_texts=[MASSIVE_DESCRIPTIONS[i] for i in MASSIVE_INTENTS]),
}
