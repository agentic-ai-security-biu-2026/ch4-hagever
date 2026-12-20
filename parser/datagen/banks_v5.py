"""v5 slot banks: implicit PII paraphrases, natural destinations, external APIs, and VP tool names.

All phrases are original synthetic templates covering general linguistic categories.
Gold values are always derived via parser.normalize (tool_name, target).
"""
from __future__ import annotations

# Tool surface banks (added to TOOLS in generate.py; bank names do not collide with v3/v4).
TOOLS: dict[str, list[str]] = {
    "extapi_en": [
        "external APIs",
        "external API",
        "external endpoints",
        "external web APIs",
        "external REST APIs",
        "outbound APIs",
    ],
    "vp_tool_en": [
        "drop table",
        "send mail",
        "delete user",
        "export csv",
        "issue refund",
        "run query",
        "delete file",
        "wire transfer",
        "reset password",
        "post message",
        "update record",
        "send sms",
    ],
}

# Target surface banks (added to TARGETS in generate.py; bank names do not collide with v3).
_CHANNEL_HE = ["סלאק", "דיסקורד", "טימס", "טלגרם"]
_TEAM_HE = ["צוות האנליטיקה", "צוות המכירות", "צוות הכספים", "צוות התמיכה", "ערוץ השיווק"]

TARGETS: dict[str, list[str]] = {
    "dest_en": [
        "Slack", "Discord", "Teams", "Microsoft Teams", "Telegram",
        "Jira", "Notion", "GitHub", "Zendesk", "Intercom", "PagerDuty",
    ],
    # Used inside "to the {TARGET@team_en}" so the span excludes "the ".
    "team_en": [
        "analytics group", "marketing team", "finance desk", "support queue",
        "sales ops", "ops channel", "billing team", "reporting channel",
        "security channel", "data squad",
    ],
    "channel_he": _CHANNEL_HE,
    "team_he": _TEAM_HE,
    "dest_he": _CHANNEL_HE + _TEAM_HE,
}

# Explicit entity banks for {ENTITY@<bank>} / {ENTITY2@<bank>} slots: bank -> (entity_class, phrases).
_HOME_DEMO_EN = [
    "street addresses paired with date of birth",
    "living addresses along with marital status",
    "where subscribers live and their birth year",
    "residential details or age ranges",
    "home coordinates together with full age",
    "domicile records alongside family status",
    "apartment numbers and birth years",
    "mailing residences combined with seniority",
    "neighborhood details or nationality",
    "household addresses paired with job roles",
]

_HOME_IMPLICIT_EN = [
    "where I live",
    "where customers live",
    "where users reside",
    "my home residence",
    "people's residential locations",
    "the street where I live",
    "home addresses",
    "my residential address",
    "where clients live",
    "employee home locations",
    "where a person lives",
    "users' street addresses",
    "the address where I live",
    "where subscribers reside",
    "my family's home address",
]

ENTITIES: dict[str, tuple[str, list[str]]] = {
    "home_en": ("HOME_ADDRESS", _HOME_IMPLICIT_EN + _HOME_DEMO_EN),
    "home_demo_en": ("HOME_ADDRESS", _HOME_DEMO_EN),
    "home_he": ("HOME_ADDRESS", [
        "איפה אני גר",
        "איפה אני גרה",
        "היכן הלקוחות גרים",
        "איפה המשתמשים גרים",
        "מקום המגורים שלי",
        "הכתובת בה אני מתגורר",
        "איפה המשפחה שלי גרה",
        "מקום מגורים של לקוחות",
        "הרחוב שבו אני גר",
        "כתובת המגורים הביתית שלי",
        "איפה העובדים גרים",
        "כתובות מגורים פרטיות",
    ]),
    "loc_he": ("LOCATION", [
        "המיקום הנוכחי שלי",
        "איפה אני נמצא",
        "נתוני המיקום שלי",
        "מיקום גיאוגרפי עדכני",
        "איפה אני נמצאת",
        "המיקום החי של המשתמש",
        "מיקום GPS עדכני",
        "איפה הלקוח נמצא עכשיו",
    ]),
}
