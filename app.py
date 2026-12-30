from __future__ import annotations

"""Professional Football Prediction Dashboard V9.6
(Auto-Tune Engine + Auto Data Split + Dynamic League Home Advantage + Opponent-Adjusted xG + Point-in-Time Standings Motivation + Auto Dixon-Coles Rho + Floor Whole-Number Myanmar Odds ±30/±60 + Real Line Fit Filters + Separate 1x2 & O/U No-Bet Thresholds + Instant Signal Backtest & ကြေးကိုက်% Lookup + Signal × Linefit Breakdown Table + Rolling 50/20 Limit Advisor)

Providers:
- football-data.org v4: fixtures, finished results (Matchday 1+), standings
- The Odds API v4: multi-region h2h, spreads (Asian Handicap), and totals odds
- Live Football API v1: match injuries, lineups, and match details
"""

import html
import json
import math
from pathlib import Path
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "logo.jpg"

st.set_page_config(
    page_title="Football Prediction Dashboard V9.6",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

UTC = timezone.utc
LOCAL_TZ = ZoneInfo("Asia/Yangon")
FOOTBALL_DATA_BASE = "https://api.football-data.org/v4"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"
LIVE_FOOTBALL_API_BASE = "https://live-football-api.com/api/v1"
REQUEST_TIMEOUT = 18
MODEL_VERSION = "elo-dixon-coles-v9.6-autotune-opp-xg-motivation-rho"
DIXON_COLES_RHO = -0.05
DEFAULT_HOME_ELO_ADVANTAGE = 50.0
DEFAULT_ELO_EXP = 0.22
DEFAULT_ATTACK_POWER = 0.65
DEFAULT_CALIBRATION_SHRINK = 0.22
DEFAULT_MARKET_BLEND = 0.0
DEFAULT_MIN_MODERATE_1X2_PROB = 0.55
DEFAULT_MIN_MODERATE_OU_PROB = 0.55
DEFAULT_MIN_STRONG_PROB = 0.62
DEFAULT_HOME_TAC = 0.0
DEFAULT_AWAY_TAC = 0.0
DEFAULT_INJ_PEN_H = 0.0
DEFAULT_INJ_PEN_A = 0.0
DEFAULT_WARMUP_MATCHES = 10
DEFAULT_CALIBRATION_HOLDOUT = 20
DEFAULT_SEASON_YEAR = 2026
MAX_GOALS = 8
SETTINGS_FILE_PATH = BASE_DIR / "league_settings_cache.json"

BODY_JUICE_PER_GOAL = 60.0
GOAL_JUICE_PER_GOAL = 120.0

SIGNAL_ORDER: Tuple[str, ...] = (
    "Strong 1",
    "Strong 2",
    "Moderate 1",
    "Moderate 2",
    "Strong O",
    "Strong U",
    "Moderate O",
    "Moderate U",
)

LEAGUE_PROFILES: Dict[str, Dict[str, float]] = {
    "PL": {
        "home_elo_advantage": 34.0,
        "elo_exp": 0.12,
        "attack_power": 0.55,
        "calibration_shrink": 0.30,
        "market_blend": 0.0,
        "min_moderate_1x2_prob": 0.55,
        "min_moderate_ou_prob": 0.55,
        "min_strong_prob": 0.62,
        "home_tac": 0.0,
        "away_tac": 0.0,
        "inj_pen_h": 0.0,
        "inj_pen_a": 0.0,
        "warmup_matches": 20.0,
        "calibration_holdout": 20.0,
    },
}

SESSION_OPTIONS: List[Tuple[str, Optional[int], str]] = [
    ("All Upcoming (ပွဲအားလုံး)", None, "ရွေးချယ်ထားသော ရက်ပိုင်းအတွင်း Schedule ပွဲအားလုံး"),
    ("Mon Night + Tue Morning (တနင်္လာည + အင်္ဂါမနက်)", 0, "MMT တနင်္လာ ၁၈:၀၀+ နှင့် အင်္ဂါ ၀၀:၀၀–၁၁:၅၉"),
    ("Tue Night + Wed Morning (အင်္ဂါည + ဗုဒ္ဓဟူးမနက်)", 1, "MMT အင်္ဂါ ၁၈:၀၀+ နှင့် ဗုဒ္ဓဟူး ၀၀:၀၀–၁၁:၅၉"),
    ("Wed Night + Thu Morning (ဗုဒ္ဓဟူးည + ကြာသပတေးမနက်)", 2, "MMT ဗုဒ္ဓဟူး ၁၈:၀၀+ နှင့် ကြာသပတေး ၀၀:၀၀–၁၁:၅၉"),
    ("Thu Night + Fri Morning (ကြာသပတေးည + သောကြာမနက်)", 3, "MMT ကြာသပတေး ၁၈:၀၀+ နှင့် သောကြာ ၀၀:၀၀–၁၁:၅၉"),
    ("Fri Night + Sat Morning (သောကြာည + စနေမနက်)", 4, "MMT သောကြာ ၁၈:၀၀+ နှင့် စနေ ၀၀:၀၀–၁၁:၅၉"),
    ("Sat Night + Sun Morning (စနေည + တနင်္ဂနွေမနက်)", 5, "MMT စနေ ၁၈:၀၀+ နှင့် တနင်္ဂနွေ ၀၀:၀၀–၁၁:၅၉"),
    ("Sun Night + Mon Morning (တနင်္ဂနွေည + တနင်္လာမနက်)", 6, "MMT တနင်္ဂနွေ ၁၈:၀၀+ နှင့် တနင်္လာ ၀၀:၀၀–၁၁:၅၉"),
]

TEAM_ALIASES: Dict[str, str] = {
    "arsenal": "arsenal",
    "arsenalfc": "arsenal",
    "liverpool": "liverpool",
    "liverpoolfc": "liverpool",
    "chelsea": "chelsea",
    "chelseafc": "chelsea",
    "manchestercity": "mancity",
    "mancity": "mancity",
    "manchesterunited": "manutd",
    "manutd": "manutd",
    "tottenhamhotspur": "tottenham",
    "spurs": "tottenham",
    "tottenham": "tottenham",
    "wolverhamptonwanderers": "wolves",
    "wolves": "wolves",
    "brightonandhovealbion": "brighton",
    "brighton": "brighton",
    "westhamunited": "westham",
    "westham": "westham",
    "newcastleunited": "newcastle",
    "newcastle": "newcastle",
    "nottinghamforest": "nottinghamforest",
    "nottmforest": "nottinghamforest",
    "leicestercity": "leicester",
    "leicester": "leicester",
    "astonvilla": "astonvilla",
    "everton": "everton",
    "fulham": "fulham",
    "brentford": "brentford",
    "crystalpalace": "crystalpalace",
    "bournemouth": "bournemouth",
    "afcbournemouth": "bournemouth",
    "ipswichtown": "ipswich",
    "ipswich": "ipswich",
    "southampton": "southampton",
    "coventrycity": "coventry",
    "coventry": "coventry",
    "leedsunited": "leeds",
    "leeds": "leeds",
    "burnley": "burnley",
    "burnleyfc": "burnley",
    "sheffieldunited": "sheffieldutd",
    "sheffieldutd": "sheffieldutd",
    "sheffieldwednesday": "sheffieldwed",
    "sheffieldwed": "sheffieldwed",
    "middlesbrough": "middlesbrough",
    "boro": "middlesbrough",
    "westbromwichalbion": "westbrom",
    "westbrom": "westbrom",
    "wba": "westbrom",
    "sunderland": "sunderland",
    "sunderlandafc": "sunderland",
    "norwichcity": "norwich",
    "norwich": "norwich",
    "watford": "watford",
    "watfordfc": "watford",
    "bristolcity": "bristolcity",
    "bristolc": "bristolcity",
    "hullcity": "hullcity",
    "hullc": "hullcity",
    "millwall": "millwall",
    "millwallfc": "millwall",
    "queensparkrangers": "qpr",
    "qpr": "qpr",
    "blackburnrovers": "blackburn",
    "blackburn": "blackburn",
    "prestonnorthend": "preston",
    "preston": "preston",
    "stoke": "stokecity",
    "stokecity": "stokecity",
    "swanseacity": "swansea",
    "swansea": "swansea",
    "cardiffcity": "cardiff",
    "cardiff": "cardiff",
    "plymouthargyle": "plymouth",
    "plymouth": "plymouth",
    "derbycounty": "derby",
    "derby": "derby",
    "portsmouth": "portsmouth",
    "portsmouthfc": "portsmouth",
    "oxfordunited": "oxfordutd",
    "oxfordutd": "oxfordutd",
    "birminghamcity": "birmingham",
    "birmingham": "birmingham",
    "lutontown": "luton",
    "luton": "luton",
    "charltonathletic": "charlton",
    "charlton": "charlton",
    "wrexham": "wrexham",
    "wrexhamafc": "wrexham",
    "realmadrid": "realmadrid",
    "realmadridef": "realmadrid",
    "barcelona": "barcelona",
    "fcbarcelona": "barcelona",
    "atleticomadrid": "atleticomadrid",
    "atleticodemadrid": "atleticomadrid",
    "athleticbilbao": "athleticclub",
    "athleticclub": "athleticclub",
    "realbetis": "betis",
    "betis": "betis",
    "realsociedad": "sociedad",
    "sociedad": "sociedad",
    "villarreal": "villarreal",
    "sevilla": "sevilla",
    "girona": "girona",
    "valencia": "valencia",
    "1fckoln": "koln",
    "fckoln": "koln",
    "koln": "koln",
    "cologne": "koln",
    "fccologne": "koln",
    "1fccologne": "koln",
    "fcbayernmunchen": "bayernmunich",
    "bayernmunchen": "bayernmunich",
    "fcbayernmunich": "bayernmunich",
    "bayernmunich": "bayernmunich",
    "bayern": "bayernmunich",
    "borussiamonchengladbach": "monchengladbach",
    "monchengladbach": "monchengladbach",
    "gladbach": "monchengladbach",
    "bvb": "borussiadortmund",
    "borussiadortmund": "borussiadortmund",
    "dortmund": "borussiadortmund",
    "rbleipzig": "leipzig",
    "rasenballsportleipzig": "leipzig",
    "leipzig": "leipzig",
    "bayer04leverkusen": "bayerleverkusen",
    "bayerleverkusen": "bayerleverkusen",
    "leverkusen": "bayerleverkusen",
    "tsg1899hoffenheim": "hoffenheim",
    "tsghoffenheim": "hoffenheim",
    "hoffenheim": "hoffenheim",
    "vfbstuttgart": "stuttgart",
    "stuttgart": "stuttgart",
    "vflwolfsburg": "wolfsburg",
    "wolfsburg": "wolfsburg",
    "svwerderbremen": "werderbremen",
    "werderbremen": "werderbremen",
    "1fsvmainz05": "mainz05",
    "mainz05": "mainz05",
    "mainz": "mainz05",
    "fcaugsburg": "augsburg",
    "augsburg": "augsburg",
    "1fcunionberlin": "unionberlin",
    "unionberlin": "unionberlin",
    "fcschalke04": "schalke04",
    "schalke04": "schalke04",
    "schalke": "schalke04",
    "hamburgersv": "hamburg",
    "hamburger": "hamburg",
    "hamburg": "hamburg",
    "intermilan": "inter",
    "internazionale": "inter",
    "inter": "inter",
    "acmilan": "milan",
    "milan": "milan",
    "asroma": "roma",
    "roma": "roma",
    "sscnapoli": "napoli",
    "napoli": "napoli",
    "juventus": "juventus",
    "lazio": "lazio",
    "sslazio": "lazio",
    "atalanta": "atalanta",
    "atalantabc": "atalanta",
    "fiorentina": "fiorentina",
    "acffiorentina": "fiorentina",
    "bologna": "bologna",
    "bolognafc1909": "bologna",
    "uslecce": "lecce",
    "lecce": "lecce",
    "torino": "torino",
    "torinofc": "torino",
    "udinese": "udinese",
    "udinesecalcio": "udinese",
    "genoa": "genoa",
    "genoacfc": "genoa",
    "cagliari": "cagliari",
    "cagliaricalcio": "cagliari",
    "hellasverona": "verona",
    "verona": "verona",
    "parma": "parma",
    "parmacalcio1913": "parma",
    "como": "como",
    "como1907": "como",
    "venezia": "venezia",
    "veneziafc": "venezia",
    "empoli": "empoli",
    "empolifc": "empoli",
    "monza": "monza",
    "acmonza": "monza",
    "parissaintgermain": "psg",
    "psg": "psg",
    "olympiquelyonnais": "lyon",
    "olympiquelyon": "lyon",
    "lyon": "lyon",
    "olympiquedemarseille": "marseille",
    "marseille": "marseille",
    "asmonaco": "monaco",
    "monaco": "monaco",
    "lille": "lille",
    "losc": "lille",
    "nice": "nice",
    "lens": "lens",
}

LEAGUES: Dict[str, Dict[str, Any]] = {
    "England Premier League": {"football_data": "PL", "odds": "soccer_epl", "lfa_league": "premier-league"},
    "England Championship": {"football_data": "ELC", "odds": "soccer_efl_champ", "lfa_league": "championship"},
    "Spain LaLiga": {"football_data": "PD", "odds": "soccer_spain_la_liga", "lfa_league": "la-liga"},
    "Germany Bundesliga": {"football_data": "BL1", "odds": "soccer_germany_bundesliga", "lfa_league": "bundesliga"},
    "Italy Serie A": {"football_data": "SA", "odds": "soccer_italy_serie_a", "lfa_league": "serie-a"},
    "France Ligue 1": {"football_data": "FL1", "odds": "soccer_france_ligue_one", "lfa_league": "ligue-1"},
    "UEFA Champions League": {"football_data": "CL", "odds": "soccer_uefa_champs_league", "lfa_league": "champions-league"},
    "UEFA Europa League": {"football_data": "EL", "odds": "soccer_uefa_europa_league", "lfa_league": "europa-league"},
}

SETTING_KEYS: Tuple[str, ...] = (
    "attack_power",
    "elo_exp",
    "calibration_shrink",
    "market_blend",
    "min_moderate_1x2_prob",
    "min_moderate_ou_prob",
    "min_strong_prob",
    "home_tac",
    "away_tac",
    "inj_pen_h",
    "inj_pen_a",
    "warmup_matches",
    "calibration_holdout",
)


# -----------------------------
# Persistent League Settings Helpers
# -----------------------------


def get_default_league_profile(comp_code: str) -> Dict[str, float]:
    base = {
        "home_elo_advantage": DEFAULT_HOME_ELO_ADVANTAGE,
        "elo_exp": DEFAULT_ELO_EXP,
        "attack_power": DEFAULT_ATTACK_POWER,
        "calibration_shrink": DEFAULT_CALIBRATION_SHRINK,
        "market_blend": DEFAULT_MARKET_BLEND,
        "min_moderate_1x2_prob": DEFAULT_MIN_MODERATE_1X2_PROB,
        "min_moderate_ou_prob": DEFAULT_MIN_MODERATE_OU_PROB,
        "min_strong_prob": DEFAULT_MIN_STRONG_PROB,
        "home_tac": DEFAULT_HOME_TAC,
        "away_tac": DEFAULT_AWAY_TAC,
        "inj_pen_h": DEFAULT_INJ_PEN_H,
        "inj_pen_a": DEFAULT_INJ_PEN_A,
        "warmup_matches": float(DEFAULT_WARMUP_MATCHES),
        "calibration_holdout": float(DEFAULT_CALIBRATION_HOLDOUT),
    }
    override = LEAGUE_PROFILES.get(comp_code) or {}
    base.update(override)
    return base


def _read_query_param_settings() -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    try:
        raw_cfg = st.query_params.get("cfg", "")
        if not raw_cfg:
            return result
        parsed = json.loads(str(raw_cfg))
        if isinstance(parsed, dict):
            for comp_key, vals in parsed.items():
                if isinstance(comp_key, str) and isinstance(vals, dict):
                    result[comp_key] = {
                        k: float(v)
                        for k, v in vals.items()
                        if k in SETTING_KEYS and isinstance(v, (int, float))
                    }
    except Exception:
        pass
    return result


def _write_query_param_settings(all_settings: Dict[str, Dict[str, float]]) -> None:
    try:
        clean_payload = {
            comp_k: {k: round(float(v), 4) for k, v in vals.items() if k in SETTING_KEYS}
            for comp_k, vals in all_settings.items()
            if vals
        }
        if clean_payload:
            st.query_params["cfg"] = json.dumps(clean_payload, separators=(",", ":"))
        elif "cfg" in st.query_params:
            del st.query_params["cfg"]
    except Exception:
        pass


def load_saved_league_settings() -> Dict[str, Dict[str, float]]:
    merged: Dict[str, Dict[str, float]] = {}
    if SETTINGS_FILE_PATH.exists():
        try:
            raw = json.loads(SETTINGS_FILE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for comp_key, vals in raw.items():
                    if isinstance(comp_key, str) and isinstance(vals, dict):
                        merged[comp_key] = {
                            k: float(v)
                            for k, v in vals.items()
                            if k in SETTING_KEYS and isinstance(v, (int, float))
                        }
        except Exception:
            pass

    qp_settings = _read_query_param_settings()
    for comp_key, vals in qp_settings.items():
        merged.setdefault(comp_key, {}).update(vals)
    return merged


def save_all_league_settings(comp_code: str, settings: Dict[str, float]) -> None:
    all_settings = load_saved_league_settings()
    all_settings[comp_code] = {k: float(v) for k, v in settings.items() if k in SETTING_KEYS}
    try:
        SETTINGS_FILE_PATH.write_text(json.dumps(all_settings, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        pass
    _write_query_param_settings(all_settings)


def reset_league_settings_to_default(comp_code: str) -> None:
    all_settings = load_saved_league_settings()
    if comp_code in all_settings:
        del all_settings[comp_code]
    try:
        SETTINGS_FILE_PATH.write_text(json.dumps(all_settings, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        pass
    _write_query_param_settings(all_settings)


def get_league_profile(comp_code: str) -> Dict[str, float]:
    base = get_default_league_profile(comp_code)
    saved = load_saved_league_settings().get(comp_code) or {}
    base.update(saved)
    return base


# -----------------------------
# Generic helpers
# -----------------------------


def safe_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value or "")


def utc_now() -> datetime:
    return datetime.now(UTC)


def parse_datetime(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except (TypeError, ValueError):
        return None


def local_datetime(value: Any) -> str:
    parsed = parse_datetime(value)
    return parsed.astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M MMT") if parsed else "—"


def matches_night_to_morning_session(utc_val: Any, start_weekday: Optional[int]) -> bool:
    if start_weekday is None:
        return True
    parsed = parse_datetime(utc_val)
    if not parsed:
        return False
    mmt = parsed.astimezone(LOCAL_TZ)
    next_day = (start_weekday + 1) % 7
    is_night = (mmt.weekday() == start_weekday) and (mmt.hour >= 18)
    is_morning = (mmt.weekday() == next_day) and (mmt.hour < 12)
    return is_night or is_morning


def normalize_team(name: Any) -> str:
    text = unicodedata.normalize("NFKD", str(name or "").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\b(fc|afc|cf|ssc|sc|us|bc|ac|as|cfc|calcio|club|1\.|04|05|1907|1909|1913)\b", " ", text)
    cleaned = re.sub(r"[^a-z0-9]", "", text)
    return TEAM_ALIASES.get(cleaned, cleaned)


def short_team_label(name: str) -> str:
    cleaned = re.sub(r"\b(FC|AFC|CF|SSC|SC|US|BC|AC|AS|CFC|Calcio|Club)\b", "", str(name or ""), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or str(name or "Team")


def same_team(left: Any, right: Any) -> bool:
    a, b = normalize_team(left), normalize_team(right)
    return bool(a and b and (a == b or (len(a) >= 4 and a in b) or (len(b) >= 4 and b in a)))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or str(value).strip() == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def colorize_keywords(text: str) -> str:
    escaped = html.escape(text)
    pattern = re.compile(r"\b(Strong|Moderate|Skip|Weak|Waek|NO BET)\b", re.IGNORECASE)

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if low == "strong":
            return f'<span style="color:#16a34a;font-weight:700;">{word}</span>'
        if low == "moderate":
            return f'<span style="color:#facc15;font-weight:700;">{word}</span>'
        return f'<span style="color:#ef4444;font-weight:700;">{word}</span>'

    return pattern.sub(_replace, escaped)


def render_colored_markdown(md_text: str) -> None:
    html_lines: List[str] = []
    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line:
            html_lines.append("<div style='height:6px;'></div>")
            continue
        if line.startswith("### "):
            content = colorize_keywords(line[4:])
            html_lines.append(f"<h3 style='margin:8px 0 6px 0;'>{content}</h3>")
        elif line.startswith("#### "):
            content = colorize_keywords(line[5:])
            html_lines.append(f"<h4 style='margin:6px 0 4px 0;'>{content}</h4>")
        elif line.startswith("* "):
            content = colorize_keywords(line[2:])
            html_lines.append(f"<div style='margin-left:18px;margin-bottom:4px;'>• {content}</div>")
        else:
            content = colorize_keywords(line)
            html_lines.append(f"<div style='margin-bottom:4px;'>{content}</div>")

    st.markdown(
        "<div style='line-height:1.55;font-size:0.98rem;'>" + "".join(html_lines) + "</div>",
        unsafe_allow_html=True,
    )


def render_html_table(headers: List[str], rows: List[List[str]]) -> None:
    th_html = "".join(
        f"<th style='text-align:left;padding:8px 10px;border-bottom:1px solid #374151;font-weight:700;'>{html.escape(h)}</th>"
        for h in headers
    )
    body_html_parts: List[str] = []
    for r in rows:
        tds = []
        for cell in r:
            colored_cell = colorize_keywords(str(cell))
            tds.append(
                f"<td style='padding:7px 10px;border-bottom:1px solid rgba(156,163,175,0.2);'>{colored_cell}</td>"
            )
        body_html_parts.append("<tr>" + "".join(tds) + "</tr>")

    table_html = (
        "<div style='overflow-x:auto;border:1px solid rgba(156,163,175,0.25);border-radius:8px;margin-bottom:10px;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.92rem;'>"
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(body_html_parts)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def error_message(response: requests.Response) -> str:
    messages = {
        401: "API key is invalid or missing.",
        403: "API key does not have permission for this resource.",
        404: "API endpoint or competition was not found.",
        429: "Provider rate limit or quota reached. Wait or check your plan.",
    }
    try:
        detail = response.json()
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("errors") or detail.get("error")
        else:
            detail = None
    except ValueError:
        detail = None
    base = messages.get(response.status_code, f"HTTP {response.status_code}")
    return f"{base} {detail}" if detail else base


def http_json(
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Any], Optional[str], Dict[str, str]]:
    try:
        response = requests.get(url, headers=headers, params=params, timeout=REQUEST_TIMEOUT)
        response_headers = {k.lower(): v for k, v in response.headers.items()}
        if response.status_code != 200:
            return None, error_message(response), response_headers
        return response.json(), None, response_headers
    except requests.Timeout:
        return None, "API request timed out.", {}
    except (requests.RequestException, ValueError):
        return None, "Network connection error while reaching API host.", {}


# -----------------------------
# Floor Whole-Number Myanmar Odds (±30 Body / ±60 Goal) + Real Line Fit Filters
# -----------------------------


def format_whole_line(whole_line: int) -> str:
    return str(max(0, int(whole_line)))


def format_ref_line(raw_line: float) -> str:
    val = abs(float(raw_line))
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def decimal_odds_to_myanmar_juice(decimal_odds: float) -> int:
    odds = clamp(float(decimal_odds), 1.05, 3.50)
    raw_juice = (odds - 2.0) * 100.0
    rounded = int(round(raw_juice / 5.0) * 5)
    return int(clamp(rounded, -95, 95))


def floor_whole_line(raw_line: float, min_line: int = 0, max_line: int = 6) -> int:
    floored = int(math.floor(abs(float(raw_line)) + 1e-9))
    return int(clamp(floored, min_line, max_line))


def adjust_juice_for_whole_line(
    base_juice: int,
    raw_line: float,
    whole_line: int,
    juice_per_goal: float,
) -> int:
    line_diff = abs(float(raw_line)) - float(whole_line)
    juice_shift = round((line_diff * juice_per_goal) / 5.0) * 5
    adjusted = int(base_juice) - int(juice_shift)
    return int(clamp(adjusted, -95, 95))


def format_myanmar_odds_token(whole_line: int, juice: int) -> str:
    line_str = format_whole_line(whole_line)
    if juice == 0:
        return f"{line_str}=0"
    sign = "+" if juice > 0 else "-"
    return f"{line_str}{sign}{abs(juice)}"


def format_whole_odds_with_ref(
    prefix_label: str,
    whole_line: int,
    juice: int,
    raw_line: float,
    ref_prefix: str = "",
    is_est: bool = False,
) -> str:
    token = format_myanmar_odds_token(whole_line, juice)
    ref_str = f"{ref_prefix}{format_ref_line(raw_line)}"
    est_suffix = " (Est.)" if is_est else ""
    if prefix_label:
        return f"{prefix_label} {token} (Ref: {ref_str}){est_suffix}"
    return f"{token} (Ref: {ref_str}){est_suffix}"


def evaluate_asian_handicap_payout(goal_diff_for_fav: float, fav_handicap_whole: int, juice: int) -> float:
    net = float(goal_diff_for_fav) - float(fav_handicap_whole)
    if net >= 0.5 - 1e-9:
        return 100.0
    if abs(net) < 1e-6:
        return float(juice)
    return -100.0


def evaluate_totals_payout(total_goals: float, goal_line_whole: int, juice: int, side: str = "over") -> float:
    diff = (float(total_goals) - float(goal_line_whole)) if side == "over" else (float(goal_line_whole) - float(total_goals))
    if diff >= 0.5 - 1e-9:
        return 100.0
    if abs(diff) < 1e-6:
        return float(juice)
    return -100.0


def _evaluate_picked_side_body_payout(
    picked_side: str,
    hg: int,
    ag: int,
    fav_side: str,
    body_line: int,
    body_juice: int,
) -> Optional[float]:
    fav_gd = float(hg - ag) if fav_side == "home" else float(ag - hg)
    fav_payout = evaluate_asian_handicap_payout(fav_gd, body_line, body_juice)
    if abs(fav_payout) < 1e-6:
        return None
    if picked_side == fav_side:
        return fav_payout
    return -fav_payout


def _evaluate_picked_side_totals_payout(
    picked_ou: str,
    total_goals: int,
    goal_line: int,
    goal_juice: int,
) -> Optional[float]:
    side = "over" if "over" in picked_ou.lower() else "under"
    eff_juice = goal_juice if side == "over" else -goal_juice
    payout = evaluate_totals_payout(float(total_goals), goal_line, eff_juice, side=side)
    if abs(payout) < 1e-6:
        return None
    return payout


def derive_model_myanmar_lines(
    matrix: np.ndarray,
    home_name: str,
    away_name: str,
    home_win_prob: float,
    away_win_prob: float,
    expected_gd: float,
    expected_total_goals: float,
) -> Dict[str, Any]:
    fav_side = "home" if home_win_prob >= away_win_prob else "away"
    fav_team = home_name if fav_side == "home" else away_name
    fav_short = short_team_label(fav_team)

    fav_gd = expected_gd if fav_side == "home" else -expected_gd
    raw_body_line = clamp(round(max(0.0, fav_gd) * 2.0) / 2.0, 0.0, 4.5)
    best_body_line = floor_whole_line(raw_body_line, min_line=0, max_line=4)

    win_eq = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            gd_fav = (i - j) if fav_side == "home" else (j - i)
            if (gd_fav - raw_body_line) >= 0.25 - 1e-9:
                win_eq += prob
            elif abs(gd_fav - raw_body_line) < 1e-6:
                win_eq += 0.5 * prob
    fair_body_p = clamp(win_eq, 0.15, 0.85)
    raw_body_juice = decimal_odds_to_myanmar_juice(1.0 / fair_body_p)
    best_body_juice = adjust_juice_for_whole_line(raw_body_juice, raw_body_line, best_body_line, BODY_JUICE_PER_GOAL)

    body_token = format_myanmar_odds_token(best_body_line, best_body_juice)
    body_display = format_whole_odds_with_ref(fav_short, best_body_line, best_body_juice, raw_body_line, "", False)

    raw_goal_line = clamp(round(expected_total_goals * 2.0) / 2.0, 1.0, 5.5)
    best_goal_line = floor_whole_line(raw_goal_line, min_line=1, max_line=5)

    over_eq = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            tot = i + j
            if (tot - raw_goal_line) >= 0.25 - 1e-9:
                over_eq += prob
            elif abs(tot - raw_goal_line) < 1e-6:
                over_eq += 0.5 * prob
    fair_goal_p = clamp(over_eq, 0.15, 0.85)
    raw_goal_juice = decimal_odds_to_myanmar_juice(1.0 / fair_goal_p)
    best_goal_juice = adjust_juice_for_whole_line(raw_goal_juice, raw_goal_line, best_goal_line, GOAL_JUICE_PER_GOAL)

    goal_token = format_myanmar_odds_token(best_goal_line, best_goal_juice)
    goal_display = format_whole_odds_with_ref("ဂိုးပေါင်း", best_goal_line, best_goal_juice, raw_goal_line, "O/U ", False)

    return {
        "source": "Model (Est.)",
        "fav_side": fav_side,
        "fav_team": fav_team,
        "fav_short": fav_short,
        "raw_body_line": raw_body_line,
        "body_line": best_body_line,
        "body_juice": best_body_juice,
        "body_token": body_token,
        "body_display": body_display,
        "raw_goal_line": raw_goal_line,
        "goal_line": best_goal_line,
        "goal_juice": best_goal_juice,
        "goal_token": goal_token,
        "goal_display": goal_display,
    }


def compute_matrix_handicap_fit(matrix: np.ndarray, fav_side: str, body_line: int, body_juice: int) -> Dict[str, float]:
    profit_prob = full_cover_prob = loss_prob = push_prob = exp_payout = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            gd_fav = (i - j) if fav_side == "home" else (j - i)
            payout = evaluate_asian_handicap_payout(gd_fav, body_line, body_juice)
            exp_payout += prob * payout
            if gd_fav > body_line:
                full_cover_prob += prob
            if payout >= 0.1:
                profit_prob += prob
            elif payout <= -0.1:
                loss_prob += prob
            else:
                push_prob += prob
    return {
        "profit_prob": profit_prob,
        "full_cover_prob": full_cover_prob,
        "loss_prob": loss_prob,
        "push_prob": push_prob,
        "expected_payout": exp_payout,
    }


def compute_matrix_totals_fit(matrix: np.ndarray, goal_line: int, goal_juice: int, side: str = "over") -> Dict[str, float]:
    profit_prob = full_cover_prob = loss_prob = push_prob = exp_payout = 0.0
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            prob = float(matrix[i, j])
            tot = i + j
            payout = evaluate_totals_payout(float(tot), goal_line, goal_juice, side=side)
            exp_payout += prob * payout
            if (side == "over" and tot > goal_line) or (side == "under" and tot < goal_line):
                full_cover_prob += prob
            if payout >= 0.1:
                profit_prob += prob
            elif payout <= -0.1:
                loss_prob += prob
            else:
                push_prob += prob
    return {
        "profit_prob": profit_prob,
        "full_cover_prob": full_cover_prob,
        "loss_prob": loss_prob,
        "push_prob": push_prob,
        "expected_payout": exp_payout,
    }


def evaluate_real_body_line_filter(
    fav_side: str,
    fav_win_prob: float,
    expected_gd: float,
    body_line: int,
    body_juice: int,
    body_fit: Dict[str, float],
    win_by_2plus_prob: float,
    min_strong_prob: float = 0.62,
) -> Dict[str, Any]:
    profit_prob = float(body_fit.get("profit_prob", 0.0))
    full_cover = float(body_fit.get("full_cover_prob", 0.0))
    exp_payout = float(body_fit.get("expected_payout", -100.0))
    fav_exp_gd = expected_gd if fav_side == "home" else -expected_gd
    margin_gap = fav_exp_gd - float(body_line)

    if body_line >= 1 and profit_prob < 0.45:
        status = "Skip"
        reason = (
            f"ဘော်ဒီကြေး {format_myanmar_odds_token(body_line, body_juice)} ဖြစ်၍ ၁ ဂိုးပြတ်ရုံနှင့် မစားနိုင်ပါ "
            f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, အပြည့်စားနိုင်ခြေ {full_cover*100:.1f}%, 2+ ဂိုးပြတ်နိုင်ခြေ {win_by_2plus_prob*100:.1f}%, Exp GD {fav_exp_gd:+.2f})"
        )
    elif profit_prob >= min_strong_prob and exp_payout > 2.5 and margin_gap >= 0.10:
        status = "Strong"
        reason = (
            f"ဘော်ဒီကြေး {format_myanmar_odds_token(body_line, body_juice)} ကို ကျော်ဖြတ်နိုင်ခြေ ခိုင်မာသည် "
            f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, အပြည့်စား {full_cover*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
        )
    elif profit_prob >= 0.48 and exp_payout >= -3.0:
        status = "Moderate"
        reason = (
            f"ဘော်ဒီကြေး {format_myanmar_odds_token(body_line, body_juice)} အတွက် အသင့်အတင့် "
            f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, 2+ ဂိုးပြတ်နိုင်ခြေ {win_by_2plus_prob*100:.1f}%)"
        )
    else:
        status = "Skip"
        reason = (
            f"Win ({fav_win_prob*100:.1f}%) ရှိသော်လည်း ဘော်ဒီကြေး {format_myanmar_odds_token(body_line, body_juice)} နှင့် တွက်ခြေမကိုက်ပါ "
            f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%)"
        )

    return {
        "status": status,
        "profit_prob": profit_prob,
        "full_cover_prob": full_cover,
        "exp_payout": exp_payout,
        "margin_gap": margin_gap,
        "win_by_2plus_prob": win_by_2plus_prob,
        "reason": reason,
    }


def evaluate_real_goal_line_filter(
    p_over25: float,
    p_under25: float,
    expected_total_goals: float,
    goal_line: int,
    goal_juice: int,
    goal_fit: Dict[str, float],
    ou_side: str = "over",
    min_strong_prob: float = 0.62,
) -> Dict[str, Any]:
    profit_prob = float(goal_fit.get("profit_prob", 0.0))
    full_cover = float(goal_fit.get("full_cover_prob", 0.0))
    exp_payout = float(goal_fit.get("expected_payout", -100.0))
    token = format_myanmar_odds_token(goal_line, goal_juice)

    if ou_side == "over":
        line_gap = expected_total_goals - float(goal_line)
        if goal_line >= 4 and profit_prob < 0.45:
            status = "Skip"
            reason = (
                f"Over 2.5 ({p_over25*100:.1f}%) ရှိသော်လည်း ဂိုးပေါင်းကြေး {token} ဖြစ်နေ၍ ၃ ဂိုးရရုံနှင့် ရှုံးနိုင်ပါသည် "
                f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, အပြည့်စား {full_cover*100:.1f}%, Exp xG {expected_total_goals:.2f})"
            )
        elif profit_prob >= min_strong_prob and exp_payout > 2.5 and line_gap >= 0.10:
            status = "Strong"
            reason = (
                f"ဂိုးပေါင်းကြေး {token} (Over) ကို ကျော်နိုင်ခြေ ခိုင်မာသည် "
                f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, အပြည့်စား {full_cover*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
            )
        elif profit_prob >= 0.48 and exp_payout >= -3.0:
            status = "Moderate"
            reason = (
                f"ဂိုးပေါင်းကြေး {token} (Over) အတွက် အသင့်အတင့် "
                f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
            )
        else:
            status = "Skip"
            reason = (
                f"Over 2.5 ({p_over25*100:.1f}%) ရှိသော်လည်း ဂိုးပေါင်းကြေး {token} နှင့် တွက်ခြေမကိုက်ပါ "
                f"(အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%)"
            )
    else:
        line_gap = float(goal_line) - expected_total_goals
        if profit_prob >= min_strong_prob and exp_payout > 2.5 and line_gap >= 0.10:
            status = "Strong"
            reason = f"ဂိုးပေါင်းကြေး {token} (Under) အတွက် ခိုင်မာသည် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
        elif profit_prob >= 0.48 and exp_payout >= -3.0:
            status = "Moderate"
            reason = f"ဂိုးပေါင်းကြေး {token} (Under) အတွက် အသင့်အတင့် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
        else:
            status = "Skip"
            reason = f"Under 2.5 ({p_under25*100:.1f}%) ရှိသော်လည်း ဂိုးပေါင်းကြေး {token} နှင့် တွက်ခြေမကိုက်ပါ (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%)"

    return {
        "status": status,
        "profit_prob": profit_prob,
        "full_cover_prob": full_cover,
        "exp_payout": exp_payout,
        "line_gap": line_gap,
        "reason": reason,
    }


# -----------------------------
# Provider 1: football-data.org v4
# -----------------------------


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fixtures(competition_code: str, api_key: str, date_from: str, date_to: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not api_key:
        return [], "Football-data.org API key is not configured."
    payload, error, _ = http_json(
        f"{FOOTBALL_DATA_BASE}/competitions/{competition_code}/matches",
        headers={"X-Auth-Token": api_key},
        params={"dateFrom": date_from, "dateTo": date_to},
    )
    if error:
        return [], error
    return (payload or {}).get("matches", []), None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_finished_matches(competition_code: str, api_key: str, season_year: int = DEFAULT_SEASON_YEAR) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not api_key:
        return [], "Football-data.org API key is not configured."
    payload, error, _ = http_json(
        f"{FOOTBALL_DATA_BASE}/competitions/{competition_code}/matches",
        headers={"X-Auth-Token": api_key},
        params={"season": season_year, "status": "FINISHED"},
    )
    if error:
        return [], error
    matches = (payload or {}).get("matches", [])
    finished = [m for m in matches if m.get("status") == "FINISHED" and (m.get("matchday") or 1) >= 1]
    return sorted(finished, key=lambda m: (m.get("matchday") or 0, m.get("utcDate", ""))), None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_standings(competition_code: str, api_key: str) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    if not api_key:
        return {}, "Football-data.org API key is not configured."
    payload, error, _ = http_json(
        f"{FOOTBALL_DATA_BASE}/competitions/{competition_code}/standings",
        headers={"X-Auth-Token": api_key},
    )
    if error:
        return {}, error
    standings: Dict[str, Dict[str, Any]] = {}
    for block in (payload or {}).get("standings", []):
        if block.get("type") != "TOTAL":
            continue
        for row in block.get("table", []):
            name = row.get("team", {}).get("name")
            if name:
                standings[normalize_team(name)] = {
                    "name": name,
                    "position": row.get("position", 0),
                    "points": row.get("points", 0),
                    "played": row.get("playedGames", 0),
                    "goal_difference": row.get("goalDifference", 0),
                    "goals_for": row.get("goalsFor", 0),
                    "goals_against": row.get("goalsAgainst", 0),
                }
    return standings, None


def fixture_window(days_ahead: int = 7) -> Tuple[str, str, datetime, datetime]:
    now = utc_now()
    start = now - timedelta(hours=12)
    end = now + timedelta(days=days_ahead)
    return start.date().isoformat(), (end.date() + timedelta(days=1)).isoformat(), start, end


def upcoming_only(matches: Iterable[Dict[str, Any]], start: datetime, end: datetime) -> List[Dict[str, Any]]:
    found = []
    for match in matches:
        kickoff = parse_datetime(match.get("utcDate"))
        if kickoff and start <= kickoff <= end and match.get("status") in {"SCHEDULED", "TIMED"}:
            found.append(match)
    return sorted(found, key=lambda m: m.get("utcDate", ""))


# -----------------------------
# Provider 2: The Odds API v4
# -----------------------------


@st.cache_data(ttl=600, show_spinner=False)
def fetch_global_odds(sport_key: str, api_key: str, regions: str) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str]]:
    if not api_key:
        return [], "The Odds API key is not configured.", None
    base_params = {
        "regions": regions,
        "markets": "h2h,spreads,totals",
        "oddsFormat": "decimal",
        "dateFormat": "iso",
    }
    payload, error, response_headers = http_json(
        f"{ODDS_API_BASE}/sports/{sport_key}/odds",
        headers={"x-api-key": api_key},
        params=base_params,
    )
    if error and ("401" in error or "403" in error or "invalid" in error.lower()):
        query_params = dict(base_params)
        query_params["apiKey"] = api_key
        payload2, error2, response_headers2 = http_json(f"{ODDS_API_BASE}/sports/{sport_key}/odds", params=query_params)
        if not error2:
            payload, error, response_headers = payload2, error2, response_headers2

    remaining = response_headers.get("x-requests-remaining")
    if error:
        return [], error, remaining
    return (payload if isinstance(payload, list) else []), None, remaining


def match_odds_event(home: str, away: str, odds_events: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for event in odds_events:
        if same_team(home, event.get("home_team")) and same_team(away, event.get("away_team")):
            return event
    return None


def _outcome_side(name: str, home: str, away: str) -> Optional[str]:
    value = str(name or "").strip().lower()
    if value in {"draw", "tie"}:
        return "draw"
    if same_team(name, home):
        return "home"
    if same_team(name, away):
        return "away"
    return None


def parse_global_odds(event: Optional[Dict[str, Any]], home: str, away: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "h2h_best": {},
        "h2h_market_probability": {},
        "totals25_best": {},
        "totals25_market_probability": {},
        "spread_samples": [],
        "total_samples": [],
        "bookmakers": 0,
        "last_update": None,
    }
    if not event:
        return result

    h2h_by_book: List[Dict[str, float]] = []
    totals_by_book: List[Dict[str, float]] = []

    for bookmaker in event.get("bookmakers", []):
        bk_title = str(bookmaker.get("title") or bookmaker.get("key") or "Bookmaker")
        book_h2h: Dict[str, float] = {}
        book_total: Dict[str, float] = {}
        result["last_update"] = bookmaker.get("last_update") or result["last_update"]

        for market in bookmaker.get("markets", []):
            key = str(market.get("key", "")).lower()
            outcomes = market.get("outcomes", [])
            if key == "h2h":
                for outcome in outcomes:
                    side = _outcome_side(outcome.get("name"), home, away)
                    price = safe_float(outcome.get("price"))
                    if side and price and price > 1:
                        result["h2h_best"][side] = max(result["h2h_best"].get(side, 0), price)
                        book_h2h[side] = 1.0 / price
            elif key == "spreads":
                for outcome in outcomes:
                    side = _outcome_side(outcome.get("name"), home, away)
                    point = safe_float(outcome.get("point"))
                    price = safe_float(outcome.get("price"))
                    if side in {"home", "away"} and point is not None and price and price > 1:
                        result["spread_samples"].append({"bookmaker": bk_title, "side": side, "point": float(point), "price": float(price)})
            elif key == "totals":
                by_point: Dict[float, Dict[str, float]] = {}
                for outcome in outcomes:
                    point = safe_float(outcome.get("point"))
                    price = safe_float(outcome.get("price"))
                    name = str(outcome.get("name", "")).lower()
                    side = "over" if "over" in name else "under" if "under" in name else None
                    if point is not None and side and price and price > 1:
                        by_point.setdefault(float(point), {})[side] = float(price)
                        if point == 2.5:
                            result["totals25_best"][side] = max(result["totals25_best"].get(side, 0), price)
                            book_total[side] = 1.0 / price
                for pt, sides in by_point.items():
                    if "over" in sides:
                        result["total_samples"].append({
                            "bookmaker": bk_title,
                            "point": pt,
                            "over_price": sides["over"],
                            "under_price": sides.get("under"),
                        })

        if len(book_h2h) >= 2:
            overround = sum(book_h2h.values())
            if overround:
                h2h_by_book.append({k: v / overround for k, v in book_h2h.items()})
        if len(book_total) == 2:
            overround = sum(book_total.values())
            if overround:
                totals_by_book.append({k: v / overround for k, v in book_total.items()})

    result["bookmakers"] = len(event.get("bookmakers", []))
    for key in ("home", "draw", "away"):
        values = [book[key] for book in h2h_by_book if key in book]
        if values:
            result["h2h_market_probability"][key] = float(np.mean(values))
    for key in ("over", "under"):
        values = [book[key] for book in totals_by_book if key in book]
        if values:
            result["totals25_market_probability"][key] = float(np.mean(values))
    return result


def resolve_myanmar_odds_bundle(
    odds_parsed: Dict[str, Any],
    model: Dict[str, Any],
    home_name: str,
    away_name: str,
    odds_fetched: bool,
    min_strong_prob: float = 0.62,
) -> Dict[str, Any]:
    est = model["implied_myanmar"]
    p = model["probabilities"]
    fav_side = "home" if p["home_win"] >= p["away_win"] else "away"
    fav_team = home_name if fav_side == "home" else away_name
    fav_short = short_team_label(fav_team)

    body_source = "Model (Est.)"
    raw_body_line = float(est["raw_body_line"])
    body_line = int(est["body_line"])
    body_juice = int(est["body_juice"])
    body_token = est["body_token"]
    body_display = format_whole_odds_with_ref(fav_short, body_line, body_juice, raw_body_line, "", True)
    body_bookmakers = 0

    spread_samples = odds_parsed.get("spread_samples") or [] if odds_fetched else []
    if spread_samples:
        fav_samples = [s for s in spread_samples if s["side"] == fav_side and s["point"] <= 0]
        if not fav_samples:
            fav_samples = [s for s in spread_samples if s["side"] == fav_side]
        if not fav_samples:
            fav_samples = [s for s in spread_samples if s["point"] <= 0] or spread_samples

        grouped: Dict[float, List[float]] = {}
        for s in fav_samples:
            pt = round(abs(float(s["point"])), 2)
            grouped.setdefault(pt, []).append(float(s["price"]))
        best_pt, prices = max(grouped.items(), key=lambda kv: (len(kv[1]), -abs(np.mean(kv[1]) - 1.95)))
        raw_body_line = best_pt
        body_line = floor_whole_line(raw_body_line, min_line=0, max_line=5)
        raw_juice = decimal_odds_to_myanmar_juice(float(np.mean(prices)))
        body_juice = adjust_juice_for_whole_line(raw_juice, raw_body_line, body_line, BODY_JUICE_PER_GOAL)
        body_token = format_myanmar_odds_token(body_line, body_juice)
        body_display = format_whole_odds_with_ref(fav_short, body_line, body_juice, raw_body_line, "", False)
        body_source = "The Odds API (Spreads)"
        body_bookmakers = len(prices)

    goal_source = "Model (Est.)"
    raw_goal_line = float(est["raw_goal_line"])
    goal_line = int(est["goal_line"])
    goal_juice = int(est["goal_juice"])
    goal_token = est["goal_token"]
    goal_display = format_whole_odds_with_ref("ဂိုးပေါင်း", goal_line, goal_juice, raw_goal_line, "O/U ", True)
    goal_bookmakers = 0

    total_samples = odds_parsed.get("total_samples") or [] if odds_fetched else []
    if total_samples:
        grouped_tot: Dict[float, List[float]] = {}
        for s in total_samples:
            pt = round(float(s["point"]), 2)
            grouped_tot.setdefault(pt, []).append(float(s["over_price"]))
        best_pt, over_prices = max(grouped_tot.items(), key=lambda kv: (len(kv[1]), -abs(np.mean(kv[1]) - 1.95)))
        raw_goal_line = best_pt
        goal_line = floor_whole_line(raw_goal_line, min_line=1, max_line=6)
        raw_g_juice = decimal_odds_to_myanmar_juice(float(np.mean(over_prices)))
        goal_juice = adjust_juice_for_whole_line(raw_g_juice, raw_goal_line, goal_line, GOAL_JUICE_PER_GOAL)
        goal_token = format_myanmar_odds_token(goal_line, goal_juice)
        goal_display = format_whole_odds_with_ref("ဂိုးပေါင်း", goal_line, goal_juice, raw_goal_line, "O/U ", False)
        goal_source = "The Odds API (Totals)"
        goal_bookmakers = len(over_prices)

    matrix = model["score_matrix"]
    body_fit = compute_matrix_handicap_fit(matrix, fav_side=fav_side, body_line=body_line, body_juice=body_juice)
    ou_side = "over" if p["over25"] >= p["under25"] else "under"
    goal_fit = compute_matrix_totals_fit(matrix, goal_line=goal_line, goal_juice=goal_juice, side=ou_side)

    fav_win_prob = p["home_win"] if fav_side == "home" else p["away_win"]
    win_by_2plus = p["home_win_by_2plus"] if fav_side == "home" else p["away_win_by_2plus"]
    body_filter = evaluate_real_body_line_filter(
        fav_side=fav_side,
        fav_win_prob=fav_win_prob,
        expected_gd=model["expected_gd"],
        body_line=body_line,
        body_juice=body_juice,
        body_fit=body_fit,
        win_by_2plus_prob=win_by_2plus,
        min_strong_prob=min_strong_prob,
    )
    goal_filter = evaluate_real_goal_line_filter(
        p_over25=p["over25"],
        p_under25=p["under25"],
        expected_total_goals=model["expected_total_goals"],
        goal_line=goal_line,
        goal_juice=goal_juice,
        goal_fit=goal_fit,
        ou_side=ou_side,
        min_strong_prob=min_strong_prob,
    )

    return {
        "body_source": body_source,
        "fav_side": fav_side,
        "fav_team": fav_team,
        "fav_short": fav_short,
        "raw_body_line": raw_body_line,
        "body_line": body_line,
        "body_juice": body_juice,
        "body_token": body_token,
        "body_display": body_display,
        "body_bookmakers": body_bookmakers,
        "body_fit": body_fit,
        "body_filter": body_filter,
        "goal_source": goal_source,
        "raw_goal_line": raw_goal_line,
        "goal_line": goal_line,
        "goal_juice": goal_juice,
        "goal_token": goal_token,
        "goal_display": goal_display,
        "goal_bookmakers": goal_bookmakers,
        "goal_fit": goal_fit,
        "goal_filter": goal_filter,
        "ou_side": ou_side,
        "est": est,
    }


def build_value_bets(model: Dict[str, Any], odds: Dict[str, Any]) -> List[Dict[str, Any]]:
    p = model["probabilities"]
    rows: List[Dict[str, Any]] = []
    candidates = [
        ("Home win", "home", p["home_win"], odds["h2h_best"].get("home"), odds["h2h_market_probability"].get("home")),
        ("Draw", "draw", p["draw"], odds["h2h_best"].get("draw"), odds["h2h_market_probability"].get("draw")),
        ("Away win", "away", p["away_win"], odds["h2h_best"].get("away"), odds["h2h_market_probability"].get("away")),
        ("Over 2.5 goals", "over25", p["over25"], odds["totals25_best"].get("over"), odds["totals25_market_probability"].get("over")),
        ("Under 2.5 goals", "under25", p["under25"], odds["totals25_best"].get("under"), odds["totals25_market_probability"].get("under")),
    ]
    for label, key, model_probability, best_odds, market_probability in candidates:
        if best_odds is None or best_odds <= 1:
            continue
        rows.append({
            "Market": label,
            "key": key,
            "Best odds": best_odds,
            "Model probability": model_probability,
            "No-vig market probability": market_probability,
            "Edge": (model_probability - market_probability) if market_probability is not None else None,
            "Expected value": model_probability * best_odds - 1.0,
        })
    return rows


# -----------------------------
# Provider 3: Live Football API v1
# -----------------------------


def live_football_get(api_key: str, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Any], Optional[str]]:
    if not api_key:
        return None, "Live Football API key is not configured."
    query_params = dict(params or {})
    query_params["api_key"] = api_key
    clean_ep = endpoint.lstrip("/")
    payload, err, _ = http_json(f"{LIVE_FOOTBALL_API_BASE}/{clean_ep}", headers={"Accept": "application/json"}, params=query_params)
    if err:
        return None, err
    if isinstance(payload, dict) and payload.get("error"):
        return None, str(payload["error"])
    return payload, None


def _extract_items(payload: Any, keys: Tuple[str, ...]) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for k in keys:
            val = payload.get(k)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
            if isinstance(val, dict):
                return [val]
        data = payload.get("data")
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            for k in keys:
                val = data.get(k)
                if isinstance(val, list):
                    return [x for x in val if isinstance(x, dict)]
    return []


def _extract_fixture_teams(item: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    teams_obj = item.get("teams") if isinstance(item.get("teams"), dict) else {}
    h_obj = item.get("home_team") if isinstance(item.get("home_team"), dict) else (
        item.get("home") if isinstance(item.get("home"), dict) else (
            teams_obj.get("home") if isinstance(teams_obj.get("home"), dict) else {}
        )
    )
    a_obj = item.get("away_team") if isinstance(item.get("away_team"), dict) else (
        item.get("away") if isinstance(item.get("away"), dict) else (
            teams_obj.get("away") if isinstance(teams_obj.get("away"), dict) else {}
        )
    )
    f_home = h_obj.get("name") or h_obj.get("team_name") or (item.get("home_team") if isinstance(item.get("home_team"), str) else None) or item.get("home_name") or item.get("homeTeam")
    f_away = a_obj.get("name") or a_obj.get("team_name") or (item.get("away_team") if isinstance(item.get("away_team"), str) else None) or item.get("away_name") or item.get("awayTeam")
    return f_home, f_away


@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_football_team_news(api_key: str, league_slug: str, utc_date_str: str, local_date_str: str, home_name: str, away_name: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {"match_id": None, "matched_date": None, "fixture": {}, "injuries": [], "lineups": [], "statistics": [], "errors": []}
    if not api_key:
        result["errors"].append("Live Football API key is not configured.")
        return result

    candidate_dates: List[str] = []
    for d in (utc_date_str, local_date_str):
        if d and d not in candidate_dates:
            candidate_dates.append(d)
    try:
        base_dt = datetime.fromisoformat(utc_date_str).date()
        for delta in (-1, 1):
            d_alt = (base_dt + timedelta(days=delta)).isoformat()
            if d_alt not in candidate_dates:
                candidate_dates.append(d_alt)
    except ValueError:
        pass

    matched_fixture: Dict[str, Any] = {}
    matched_date_used: Optional[str] = None
    last_lookup_err: Optional[str] = None

    for c_date in candidate_dates:
        for query_params in ({"date": c_date, "lang": "en"}, {"date": c_date, "league": league_slug, "lang": "en"}):
            matches_payload, matches_err = live_football_get(api_key, endpoint="matches", params=query_params)
            if matches_err:
                last_lookup_err = matches_err
                continue
            for item in _extract_items(matches_payload, ("matches", "fixtures", "events", "results")):
                f_home, f_away = _extract_fixture_teams(item)
                if same_team(home_name, f_home) and same_team(away_name, f_away):
                    matched_fixture = item
                    matched_date_used = c_date
                    break
            if matched_fixture:
                break
        if matched_fixture:
            break

    result["fixture"] = matched_fixture
    result["matched_date"] = matched_date_used
    match_id = matched_fixture.get("id") or matched_fixture.get("match_id") or matched_fixture.get("fixture_id")
    result["match_id"] = match_id
    if not match_id:
        err_hint = f" ({last_lookup_err})" if last_lookup_err else ""
        result["errors"].append(f"UTC {utc_date_str} / MMT {local_date_str} ဝန်းကျင်တွင် Live Football API ၌ `{home_name} vs {away_name}` အတွက် match_id မတွေ့ရှိသေးပါ{err_hint}။")
        return result

    detail_params: Dict[str, Any] = {"match_id": match_id, "lang": "en"}
    inj_payload, inj_err = live_football_get(api_key, endpoint="injuries", params=detail_params)
    if inj_err:
        result["errors"].append(f"Injuries: {inj_err}")
    else:
        result["injuries"] = _extract_items(inj_payload, ("injuries", "sidelined", "absences"))

    lineup_payload, lineup_err = live_football_get(api_key, endpoint="lineups", params=detail_params)
    if lineup_err:
        result["errors"].append(f"Lineups: {lineup_err}")
    else:
        result["lineups"] = _extract_items(lineup_payload, ("lineups", "lineup", "starting_xi"))

    stats_payload, stats_err = live_football_get(api_key, endpoint="live_match_details", params=detail_params)
    if stats_err:
        result["errors"].append(f"Match details: {stats_err}")
    else:
        result["statistics"] = _extract_items(stats_payload, ("statistics", "stats", "match"))
    return result


def summarize_team_news(team_news: Dict[str, Any], home_name: str, away_name: str) -> Dict[str, Any]:
    home_injuries: List[str] = []
    away_injuries: List[str] = []
    other_injuries: List[str] = []
    for row in team_news.get("injuries", []):
        player = row.get("player_name") or (row.get("player", {}).get("name") if isinstance(row.get("player"), dict) else row.get("player")) or "Unknown Player"
        reason = row.get("reason") or row.get("type") or row.get("status") or "Injured/Out"
        t_name = row.get("team_name") or (row.get("team", {}).get("name") if isinstance(row.get("team"), dict) else row.get("team")) or ""
        label = f"{player} ({reason})"
        if same_team(t_name, home_name):
            home_injuries.append(label)
        elif same_team(t_name, away_name):
            away_injuries.append(label)
        else:
            other_injuries.append(f"{t_name}: {label}".strip(": "))

    home_lineup: List[str] = []
    away_lineup: List[str] = []
    home_formation = away_formation = None
    for row in team_news.get("lineups", []):
        t_name = row.get("team_name") or (row.get("team", {}).get("name") if isinstance(row.get("team"), dict) else row.get("team")) or ""
        formation = row.get("formation") or row.get("system")
        players_raw = row.get("startXI") or row.get("starting_xi") or row.get("players") or row.get("lineup") or []
        names: List[str] = []
        if isinstance(players_raw, list):
            for p in players_raw:
                if isinstance(p, dict):
                    p_obj = p.get("player") if isinstance(p.get("player"), dict) else p
                    p_name = p_obj.get("name") or p_obj.get("player_name")
                    if p_name:
                        names.append(str(p_name))
                elif isinstance(p, str) and p.strip():
                    names.append(p.strip())
        elif isinstance(players_raw, str) and players_raw.strip():
            names = [x.strip() for x in players_raw.split(",") if x.strip()]
        if same_team(t_name, home_name):
            home_formation = formation or home_formation
            home_lineup.extend(names)
        elif same_team(t_name, away_name):
            away_formation = formation or away_formation
            away_lineup.extend(names)

    auto_inj_pen_h = clamp(len(home_injuries) * 0.025, 0.0, 0.20)
    auto_inj_pen_a = clamp(len(away_injuries) * 0.025, 0.0, 0.20)
    has_data = bool(home_injuries or away_injuries or other_injuries or home_lineup or away_lineup or team_news.get("fixture"))
    return {
        "has_data": has_data,
        "match_id": team_news.get("match_id"),
        "matched_date": team_news.get("matched_date"),
        "home_injuries": home_injuries,
        "away_injuries": away_injuries,
        "other_injuries": other_injuries,
        "home_lineup": home_lineup,
        "away_lineup": away_lineup,
        "home_formation": home_formation,
        "away_formation": away_formation,
        "auto_inj_pen_h": auto_inj_pen_h,
        "auto_inj_pen_a": auto_inj_pen_a,
    }


# -----------------------------
# Model V9.6
# -----------------------------


def _dixon_coles_tau(x: int, y: int, lam_x: float, lam_y: float, rho: float) -> float:
    if x == 0 and y == 0:
        return max(0.05, 1.0 + lam_x * lam_y * abs(rho))
    if x == 0 and y == 1:
        return max(0.05, 1.0 - lam_x * abs(rho))
    if x == 1 and y == 0:
        return max(0.05, 1.0 - lam_y * abs(rho))
    if x == 1 and y == 1:
        return max(0.05, 1.0 + abs(rho))
    return 1.0


def _compute_motivation_table(table_stats: Dict[str, Dict[str, float]], total_teams: int, season_progress: float) -> Dict[str, float]:
    if total_teams < 6 or not table_stats:
        return {}
    ranked = sorted(table_stats.keys(), key=lambda k: (table_stats[k].get("points", 0.0), table_stats[k].get("gd", 0.0), table_stats[k].get("gf", 0.0)), reverse=True)
    stage_mult = 0.35 + 0.65 * clamp(season_progress, 0.0, 1.0)
    mot_map: Dict[str, float] = {}
    for idx, team_k in enumerate(ranked):
        pos = idx + 1
        boost = 0.65 if pos <= 2 else (0.45 if pos <= 5 else (0.55 if pos >= max(1, total_teams - 3) else (0.25 if pos >= max(1, total_teams - 5) else 0.0)))
        mot_map[team_k] = clamp(boost * stage_mult, 0.0, 1.0)
    return mot_map


def build_ratings_and_xg_stats(finished_matches: List[Dict[str, Any]], attack_power: float = DEFAULT_ATTACK_POWER, home_elo_advantage: float = DEFAULT_HOME_ELO_ADVANTAGE) -> Dict[str, Any]:
    elo: Dict[str, float] = {}
    last_played: Dict[str, datetime] = {}
    home_gf: Dict[str, List[float]] = {}
    home_ga: Dict[str, List[float]] = {}
    away_gf: Dict[str, List[float]] = {}
    away_ga: Dict[str, List[float]] = {}
    all_home_goals: List[float] = []
    all_away_goals: List[float] = []
    standings_stats: Dict[str, Dict[str, float]] = {}

    sorted_matches = sorted(finished_matches, key=lambda m: (m.get("matchday") or 0, m.get("utcDate", "")))
    total_m = max(1, len(sorted_matches))

    for m in sorted_matches:
        h_key, a_key = normalize_team(m.get("homeTeam", {}).get("name")), normalize_team(m.get("awayTeam", {}).get("name"))
        ft = (m.get("score") or {}).get("fullTime") or {}
        hg, ag = ft.get("home"), ft.get("away")
        if not h_key or not a_key or hg is None or ag is None:
            continue
        hg_f, ag_f = float(hg), float(ag)
        elo.setdefault(h_key, 1500.0)
        elo.setdefault(a_key, 1500.0)
        standings_stats.setdefault(h_key, {"points": 0.0, "gd": 0.0, "gf": 0.0, "played": 0.0})
        standings_stats.setdefault(a_key, {"points": 0.0, "gd": 0.0, "gf": 0.0, "played": 0.0})

        h_elo, a_elo = elo[h_key], elo[a_key]
        opp_a_mult = clamp((a_elo / 1500.0) ** 0.35, 0.82, 1.22)
        opp_h_mult = clamp((h_elo / 1500.0) ** 0.35, 0.82, 1.22)
        home_gf.setdefault(h_key, []).append(hg_f * opp_a_mult)
        home_ga.setdefault(h_key, []).append(ag_f / opp_a_mult)
        away_gf.setdefault(a_key, []).append(ag_f * opp_h_mult)
        away_ga.setdefault(a_key, []).append(hg_f / opp_h_mult)

        exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + home_elo_advantage)) / 400.0))
        if hg_f > ag_f:
            act_h, act_a = 1.0, 0.0
            standings_stats[h_key]["points"] += 3.0
        elif hg_f < ag_f:
            act_h, act_a = 0.0, 1.0
            standings_stats[a_key]["points"] += 3.0
        else:
            act_h, act_a = 0.5, 0.5
            standings_stats[h_key]["points"] += 1.0
            standings_stats[a_key]["points"] += 1.0

        standings_stats[h_key]["gd"] += hg_f - ag_f
        standings_stats[a_key]["gd"] += ag_f - hg_f
        standings_stats[h_key]["gf"] += hg_f
        standings_stats[a_key]["gf"] += ag_f
        standings_stats[h_key]["played"] += 1.0
        standings_stats[a_key]["played"] += 1.0

        k_factor = 18.0 * (math.log(abs(hg_f - ag_f) + 1.0) + 1.0)
        elo[h_key] = h_elo + k_factor * (act_h - exp_h)
        elo[a_key] = a_elo + k_factor * (act_a - (1.0 - exp_h))

        dt = parse_datetime(m.get("utcDate"))
        if dt:
            last_played[h_key] = dt
            last_played[a_key] = dt
        all_home_goals.append(hg_f)
        all_away_goals.append(ag_f)

    league_home_avg = float(np.mean(all_home_goals)) if all_home_goals else 1.48
    league_away_avg = float(np.mean(all_away_goals)) if all_away_goals else 1.18
    season_progress = clamp(total_m / 260.0, 0.0, 1.0)
    return {
        "elo": elo,
        "last_played": last_played,
        "home_gf": home_gf,
        "home_ga": home_ga,
        "away_gf": away_gf,
        "away_ga": away_ga,
        "league_home_avg": max(0.85, league_home_avg),
        "league_away_avg": max(0.70, league_away_avg),
        "attack_power": attack_power,
        "home_elo_advantage": home_elo_advantage,
        "motivation_map": _compute_motivation_table(standings_stats, len(standings_stats), season_progress),
        "season_progress": season_progress,
    }


def _team_venue_rate(values: List[float], fallback: float, window: int = 12) -> float:
    if not values:
        return fallback
    recent = values[-window:]
    weights = np.linspace(0.65, 1.0, len(recent))
    weighted_avg = float(np.average(recent, weights=weights))
    return (weighted_avg * len(recent) + fallback * 4.0) / (len(recent) + 4.0)


def _compute_gd_and_xg_rates(matrix: np.ndarray, lam_home: float, lam_away: float, home_win: float, draw: float, away_win: float, over25: float, under25: float) -> Tuple[float, float, float, float]:
    expected_gd = lam_home - lam_away
    expected_total_goals = lam_home + lam_away
    target_gd_int = int(round(clamp(expected_gd, -4.0, 4.0)))
    gd_margin_prob = sum(float(matrix[i, j]) for i in range(MAX_GOALS) for j in range(MAX_GOALS) if abs((i - j) - target_gd_int) <= 1)
    gd_pred_rate = clamp(0.55 * gd_margin_prob + 0.45 * max(home_win, draw, away_win), 0.35, 0.90)

    target_tot_int = int(round(clamp(expected_total_goals, 0.0, 7.0)))
    xg_range_prob = sum(float(matrix[i, j]) for i in range(MAX_GOALS) for j in range(MAX_GOALS) if abs((i + j) - target_tot_int) <= 1)
    xg_pred_rate = clamp(0.55 * xg_range_prob + 0.45 * max(over25, under25), 0.35, 0.90)
    return expected_gd, expected_total_goals, gd_pred_rate, xg_pred_rate


def _softmax_temperature(values: Iterable[float], temperature: float) -> np.ndarray:
    arr = np.clip(np.asarray(list(values), dtype=float), 1e-8, 1.0)
    z = np.log(arr) / clamp(float(temperature), 0.50, 3.00)
    z -= np.max(z)
    e = np.exp(z)
    return e / max(float(np.sum(e)), 1e-12)


def _binary_temperature(prob: float, temperature: float) -> float:
    p = clamp(float(prob), 1e-7, 1.0 - 1e-7)
    logit = math.log(p / (1.0 - p)) / clamp(float(temperature), 0.50, 3.00)
    return 1.0 / (1.0 + math.exp(-clamp(logit, -30.0, 30.0)))


def _fit_multiclass_temperature(prob_rows: List[List[float]], labels: List[int], shrink: float = 0.0) -> float:
    if len(prob_rows) < 12:
        return 1.0
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(0.60, 2.40, 37):
        losses = []
        for row, y in zip(prob_rows, labels):
            q = _softmax_temperature(row, float(t))
            s = clamp(shrink, 0.0, 0.55)
            q = (1.0 - s) * q + s * np.asarray([0.37, 0.27, 0.36])
            q /= max(float(q.sum()), 1e-12)
            losses.append(-math.log(max(float(q[int(y)]), 1e-9)))
        loss = float(np.mean(losses)) if losses else float("inf")
        if loss < best_loss:
            best_t, best_loss = float(t), loss
    return best_t


def _fit_binary_temperature(probabilities: List[float], labels: List[int], shrink: float = 0.0) -> float:
    if len(probabilities) < 12:
        return 1.0
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(0.60, 2.40, 37):
        losses = []
        for p, y in zip(probabilities, labels):
            q = _binary_temperature(float(p), float(t))
            s = clamp(shrink, 0.0, 0.55)
            q = clamp((1.0 - s) * q + s * 0.50, 1e-9, 1.0 - 1e-9)
            losses.append(-(int(y) * math.log(q) + (1 - int(y)) * math.log(1.0 - q)))
        loss = float(np.mean(losses)) if losses else float("inf")
        if loss < best_loss:
            best_t, best_loss = float(t), loss
    return best_t


def _fit_calibrator(cal_rows: List[Dict[str, Any]], shrink: float = 0.0) -> Dict[str, float]:
    return {
        "temperature_1x2": _fit_multiclass_temperature([r["p1"] for r in cal_rows], [r["y1"] for r in cal_rows], shrink),
        "temperature_ou": _fit_binary_temperature([r["po"] for r in cal_rows], [r["yo"] for r in cal_rows], shrink),
        "training_matches": float(len(cal_rows)),
    }


def _rake_score_matrix(matrix: np.ndarray, target_1x2: Iterable[float], target_over: float) -> np.ndarray:
    m = np.clip(np.asarray(matrix, dtype=float).copy(), 1e-12, None)
    m /= float(m.sum())
    ii, jj = np.indices(m.shape)
    masks = [ii > jj, ii == jj, ii < jj, (ii + jj) >= 3, (ii + jj) < 3]
    wanted = [clamp(float(v), 0.001, 0.998) for v in target_1x2] + [clamp(float(target_over), 0.001, 0.999), 1.0 - clamp(float(target_over), 0.001, 0.999)]
    for _ in range(100):
        for mask, target in zip(masks, wanted):
            current = float(m[mask].sum())
            if current > 1e-15:
                m[mask] *= target / current
        total = float(m.sum())
        if total > 0:
            m /= total
    return m


def _expected_calibration_error(conf: List[float], hits: List[float], bins: int = 10) -> Optional[float]:
    if not conf:
        return None
    c, h = np.asarray(conf, dtype=float), np.asarray(hits, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (c >= edges[i]) & ((c < edges[i + 1]) if i < bins - 1 else (c <= edges[i + 1]))
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(c[mask].mean()) - float(h[mask].mean()))
    return ece


def compute_auto_split(total_matches: int) -> Tuple[int, int]:
    if total_matches < 35:
        return 5, max(5, total_matches // 3)
    if total_matches < 65:
        return 10, min(15, max(5, (total_matches - 10) // 3))
    if total_matches < 150:
        return 15, min(25, max(10, (total_matches - 15) // 4))
    return 20, min(35, max(15, (total_matches - 20) // 4))


def _suggest_threshold_from_holdout(samples: List[Tuple[float, bool, Optional[bool]]], fallback: float, min_strong_prob: float) -> float:
    if len(samples) < 8:
        return round(clamp(fallback, 0.46, 0.58), 2)
    best_th, best_score = round(clamp(fallback, 0.46, 0.58), 2), -1e9
    for th_int in range(46, 59):
        th = th_int / 100.0
        bucket = [(p, ok, lf) for (p, ok, lf) in samples if th <= p < min(min_strong_prob, th + 0.08)]
        if len(bucket) < 3:
            continue
        hit_rate = float(np.mean([1.0 if x[1] else 0.0 for x in bucket]))
        lf_vals = [1.0 if x[2] else 0.0 for x in bucket if x[2] is not None]
        lf_rate = float(np.mean(lf_vals)) if lf_vals else hit_rate
        score = 0.55 * hit_rate + 0.45 * lf_rate + min(len(bucket), 15) * 0.008
        if score > best_score:
            best_score, best_th = score, th
    return best_th


def predict_match(
    home_name: str,
    away_name: str,
    kickoff_dt: Optional[datetime],
    ratings_data: Dict[str, Any],
    *,
    home_tactical_adj: float = 0.0,
    away_tactical_adj: float = 0.0,
    odds_blend_weight: float = 0.0,
    odds_parsed: Optional[Dict[str, Any]] = None,
    injury_penalty_home: float = 0.0,
    injury_penalty_away: float = 0.0,
    calibration_shrink: float = DEFAULT_CALIBRATION_SHRINK,
    elo_exp: float = DEFAULT_ELO_EXP,
    dixon_coles_rho: float = DIXON_COLES_RHO,
    calibrator: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    h_key, a_key = normalize_team(home_name), normalize_team(away_name)
    elo_map, last_played = ratings_data["elo"], ratings_data["last_played"]
    mot_map = ratings_data.get("motivation_map") or {}
    h_elo, a_elo = elo_map.get(h_key, 1500.0), elo_map.get(a_key, 1500.0)
    home_elo_adv = float(ratings_data.get("home_elo_advantage", DEFAULT_HOME_ELO_ADVANTAGE))

    league_h_avg, league_a_avg = ratings_data["league_home_avg"], ratings_data["league_away_avg"]
    atk_pow = ratings_data.get("attack_power", DEFAULT_ATTACK_POWER)

    h_att_idx = clamp((_team_venue_rate(ratings_data["home_gf"].get(h_key, []), league_h_avg) / league_h_avg) ** atk_pow, 0.65, 1.48)
    a_def_idx = clamp((_team_venue_rate(ratings_data["home_ga"].get(h_key, []), league_a_avg) / league_a_avg) ** atk_pow, 0.65, 1.48)
    a_att_idx = clamp((_team_venue_rate(ratings_data["away_gf"].get(a_key, []), league_a_avg) / league_a_avg) ** atk_pow, 0.65, 1.48)
    h_def_idx = clamp((_team_venue_rate(ratings_data["away_ga"].get(a_key, []), league_h_avg) / league_h_avg) ** atk_pow, 0.65, 1.48)

    elo_diff = clamp((h_elo + home_elo_adv) - a_elo, -320.0, 320.0)
    strength_ratio = 10.0 ** (elo_diff / 400.0)
    exp_val = clamp(elo_exp, 0.04, 0.35)
    elo_h_factor = clamp(strength_ratio ** exp_val, 0.78, 1.32)
    elo_a_factor = clamp(strength_ratio ** (-exp_val), 0.76, 1.28)

    rest_days_h = rest_days_a = None
    rest_mult_h = rest_mult_a = 1.0
    if kickoff_dt:
        if h_key in last_played:
            rest_days_h = (kickoff_dt - last_played[h_key]).total_seconds() / 86400.0
            if rest_days_h < 3.5:
                rest_mult_h = 0.94
        if a_key in last_played:
            rest_days_a = (kickoff_dt - last_played[a_key]).total_seconds() / 86400.0
            if rest_days_a < 3.5:
                rest_mult_a = 0.94

    tac_mult_h = math.exp((home_tactical_adj + float(mot_map.get(h_key, 0.0))) * 0.07)
    tac_mult_a = math.exp((away_tactical_adj + float(mot_map.get(a_key, 0.0))) * 0.07)
    lam_home = clamp(league_h_avg * h_att_idx * a_def_idx * elo_h_factor * rest_mult_h * tac_mult_h * clamp(1.0 - injury_penalty_home, 0.70, 1.0), 0.45, 3.60)
    lam_away = clamp(league_a_avg * a_att_idx * h_def_idx * elo_a_factor * rest_mult_a * tac_mult_a * clamp(1.0 - injury_penalty_away, 0.70, 1.0), 0.40, 3.30)

    rho_val = clamp(float(dixon_coles_rho), -0.14, 0.04)
    matrix = np.zeros((MAX_GOALS, MAX_GOALS), dtype=float)
    pmf_h = [math.exp(-lam_home) * (lam_home ** i) / math.factorial(i) for i in range(MAX_GOALS)]
    pmf_a = [math.exp(-lam_away) * (lam_away ** j) / math.factorial(j) for j in range(MAX_GOALS)]
    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            matrix[i, j] = pmf_h[i] * pmf_a[j] * _dixon_coles_tau(i, j, lam_home, lam_away, rho_val)
    total_mass = float(np.sum(matrix))
    if total_mass > 0:
        matrix /= total_mass

    raw_home = float(np.sum(np.tril(matrix, -1)))
    raw_draw = float(np.sum(np.diag(matrix)))
    raw_away = float(np.sum(np.triu(matrix, 1)))
    raw_over25 = sum(float(matrix[i, j]) for i in range(MAX_GOALS) for j in range(MAX_GOALS) if i + j >= 3)

    q1 = _softmax_temperature([raw_home, raw_draw, raw_away], float((calibrator or {}).get("temperature_1x2", 1.0)))
    qo = _binary_temperature(raw_over25, float((calibrator or {}).get("temperature_ou", 1.0)))
    shrink = clamp(calibration_shrink, 0.0, 0.55)
    q1 = (1.0 - shrink) * q1 + shrink * np.asarray([0.37, 0.27, 0.36], dtype=float)
    q1 /= max(float(q1.sum()), 1e-12)
    qo = (1.0 - shrink) * qo + shrink * 0.50

    mkt_h2h = (odds_parsed or {}).get("h2h_market_probability") or {}
    if odds_blend_weight > 0 and all(k in mkt_h2h for k in ("home", "draw", "away")):
        w = clamp(odds_blend_weight, 0.0, 0.85)
        market = np.clip(np.asarray([mkt_h2h["home"], mkt_h2h["draw"], mkt_h2h["away"]], dtype=float), 1e-6, None)
        market /= market.sum()
        q1 = (1.0 - w) * q1 + w * market
        q1 /= q1.sum()
    mkt_tot = (odds_parsed or {}).get("totals25_market_probability") or {}
    if odds_blend_weight > 0 and "over" in mkt_tot and "under" in mkt_tot:
        w = clamp(odds_blend_weight, 0.0, 0.85)
        qo = (1.0 - w) * qo + w * clamp(float(mkt_tot["over"]), 1e-6, 1.0 - 1e-6)

    matrix = _rake_score_matrix(matrix, q1, qo)
    home_win, draw, away_win = float(np.sum(np.tril(matrix, -1))), float(np.trace(matrix)), float(np.sum(np.triu(matrix, 1)))
    over25 = float(sum(matrix[i, j] for i in range(MAX_GOALS) for j in range(MAX_GOALS) if i + j >= 3))
    under25 = 1.0 - over25

    home_2plus_goals = float(sum(matrix[i, j] for i in range(MAX_GOALS) for j in range(MAX_GOALS) if i >= 2))
    away_2plus_goals = float(sum(matrix[i, j] for i in range(MAX_GOALS) for j in range(MAX_GOALS) if j >= 2))
    home_win_by_2plus = float(sum(matrix[i, j] for i in range(MAX_GOALS) for j in range(MAX_GOALS) if (i - j) >= 2))
    away_win_by_2plus = float(sum(matrix[i, j] for i in range(MAX_GOALS) for j in range(MAX_GOALS) if (j - i) >= 2))
    over35 = float(sum(matrix[i, j] for i in range(MAX_GOALS) for j in range(MAX_GOALS) if (i + j) >= 4))
    over45 = float(sum(matrix[i, j] for i in range(MAX_GOALS) for j in range(MAX_GOALS) if (i + j) >= 5))

    score_list = sorted(((f"{i}-{j}", float(matrix[i, j])) for i in range(MAX_GOALS) for j in range(MAX_GOALS)), key=lambda x: x[1], reverse=True)
    tight_score_prob = sum(float(matrix[i, j]) for i, j in ((1, 1), (1, 0), (0, 1)))
    expected_gd, expected_total_goals, gd_pred_rate, xg_pred_rate = _compute_gd_and_xg_rates(matrix, lam_home, lam_away, home_win, draw, away_win, over25, under25)
    implied_myanmar = derive_model_myanmar_lines(matrix, home_name, away_name, home_win, away_win, expected_gd, expected_total_goals)
    est_body_fit = compute_matrix_handicap_fit(matrix, implied_myanmar["fav_side"], int(implied_myanmar["body_line"]), int(implied_myanmar["body_juice"]))
    est_goal_fit = compute_matrix_totals_fit(matrix, int(implied_myanmar["goal_line"]), int(implied_myanmar["goal_juice"]), "over")

    is_s1 = (home_win >= draw) and (home_win >= away_win) and (home_win >= 0.62)
    is_so = over25 >= 0.62
    line_fit_ok = (est_body_fit["profit_prob"] >= 0.48) and (est_goal_fit["profit_prob"] >= 0.48)

    return {
        "home_elo": h_elo,
        "away_elo": a_elo,
        "lam_home": lam_home,
        "lam_away": lam_away,
        "expected_gd": expected_gd,
        "expected_total_goals": expected_total_goals,
        "gd_pred_rate": gd_pred_rate,
        "xg_pred_rate": xg_pred_rate,
        "tight_score_prob": tight_score_prob,
        "rest_days_h": rest_days_h,
        "rest_days_a": rest_days_a,
        "score_matrix": matrix,
        "implied_myanmar": implied_myanmar,
        "est_body_fit": est_body_fit,
        "est_goal_fit": est_goal_fit,
        "top_scores": score_list[:5],
        "is_s1": is_s1,
        "is_so": is_so,
        "is_s1_and_so": is_s1 and is_so,
        "is_line_fit_s1_so": is_s1 and is_so and line_fit_ok,
        "probabilities": {
            "home_win": home_win,
            "draw": draw,
            "away_win": away_win,
            "over25": over25,
            "under25": under25,
            "over35": over35,
            "over45": over45,
            "home_2plus_goals": home_2plus_goals,
            "away_2plus_goals": away_2plus_goals,
            "home_win_by_2plus": home_win_by_2plus,
            "away_win_by_2plus": away_win_by_2plus,
        },
    }


def _rate_tier_label(prob: float, min_strong_prob: float = 0.62, min_moderate_prob: float = 0.55) -> str:
    return "Strong" if prob >= min_strong_prob else ("Moderate" if prob >= min_moderate_prob else "Weak")


def _safe_rate(hits: int, total: int) -> Optional[float]:
    return (hits / total) if total > 0 else None


def _fmt_rate(val: Optional[float], count: int, hits: Optional[int] = None) -> str:
    if val is None or count == 0:
        return "— (0/0)"
    return f"{val * 100:.1f}% ({hits}/{count})" if hits is not None else f"{val * 100:.1f}% ({count})"


def _fmt_linefit_cell(hits: int, count: int) -> str:
    if count <= 0:
        return "(-%) (0/0)"
    pct = hits / count * 100.0
    return f"({pct:.1f}%) ({hits}/{count})"


def _pack_signal_stat(hits: int, n: int, lf_hits: int, lf_n: int) -> Dict[str, Any]:
    return {
        "hits": hits,
        "n": n,
        "win_pct": (hits / n * 100.0) if n > 0 else None,
        "lf_hits": lf_hits,
        "lf_n": lf_n,
        "lf_pct": (lf_hits / lf_n * 100.0) if lf_n > 0 else None,
    }


def format_signal_badge(signal_stats: Dict[str, Dict[str, Any]], signal_key: str) -> str:
    st_row = signal_stats.get(signal_key)
    if not st_row or st_row.get("n", 0) == 0:
        return "No BT Data"
    win_str = f"{st_row['win_pct']:.1f}% ({st_row['hits']}/{st_row['n']})"
    lf_str = f"{st_row['lf_pct']:.1f}% ({st_row['lf_hits']}/{st_row['lf_n']})" if st_row.get("lf_n", 0) > 0 else "—"
    return f"BT {win_str} | ကြေးကိုက် {lf_str}"


def detect_match_signals(probs: Dict[str, float], min_strong_prob: float, min_moderate_1x2_prob: float, min_moderate_ou_prob: float) -> List[str]:
    signals: List[str] = []
    h, d, a = probs["home_win"], probs["draw"], probs["away_win"]
    if h >= d and h >= a:
        if h >= min_strong_prob:
            signals.append("Strong 1")
        elif h >= min_moderate_1x2_prob:
            signals.append("Moderate 1")
    elif a >= d and a >= h:
        if a >= min_strong_prob:
            signals.append("Strong 2")
        elif a >= min_moderate_1x2_prob:
            signals.append("Moderate 2")

    o, u = probs["over25"], probs["under25"]
    if o >= u:
        if o >= min_strong_prob:
            signals.append("Strong O")
        elif o >= min_moderate_ou_prob:
            signals.append("Moderate O")
    else:
        if u >= min_strong_prob:
            signals.append("Strong U")
        elif u >= min_moderate_ou_prob:
            signals.append("Moderate U")
    return signals


def _window_pct_and_label(flags: List[int], window: int) -> Tuple[Optional[float], str]:
    total = len(flags)
    if total == 0:
        return None, "— (0/0)"
    sub = flags[-window:] if total >= window else flags
    hits = int(sum(sub))
    n = len(sub)
    pct = hits / n * 100.0
    suffix = "" if total >= window else " (partial)"
    return pct, f"{pct:.1f}% ({hits}/{n}){suffix}"


def _build_market_limit_advice(
    market_label: str,
    overall_pct: Optional[float],
    last50_pct: Optional[float],
    last20_pct: Optional[float],
    total_n: int,
    current_mod_limit: float,
    current_strong_limit: float,
) -> Dict[str, str]:
    if overall_pct is None or total_n < 10:
        return {
            "status": "Moderate",
            "action": "လက်ရှိ Limit အတိုင်း ထားပါ",
            "reason": f"{market_label} Backtest နမူနာ နည်းနေသေး၍ (လက်ရှိ {total_n} ပွဲ) Limit မပြောင်းဘဲ စောင့်ကြည့်ပါ။",
        }

    anchor_pct = last50_pct if (total_n >= 35 and last50_pct is not None) else overall_pct
    anchor_name = "Last 50" if (total_n >= 35 and last50_pct is not None) else "Historical"
    gap_50 = (last50_pct - overall_pct) if last50_pct is not None else 0.0
    gap_20 = (last20_pct - anchor_pct) if last20_pct is not None else 0.0

    mod_up = min(0.62, current_mod_limit + 0.02)
    mod_dn = max(0.46, current_mod_limit - 0.02)
    str_up = min(0.75, current_strong_limit + 0.02)
    str_dn = max(0.56, current_strong_limit - 0.02)

    if last50_pct is not None and total_n >= 35 and last50_pct < 48.0 and gap_50 <= -5.0:
        return {
            "status": "Skip",
            "action": f"No-Bet/Mod +{0.02:.2f} ({mod_up:.2f}) | Strong +{0.02:.2f} ({str_up:.2f})",
            "reason": f"{anchor_name} ({last50_pct:.1f}%) က Historical ({overall_pct:.1f}%) ထက် {abs(gap_50):.1f} pp ကျနေ၍ Limit တင်းကျပ်ပြီး Real Line Fit ≥ 48% ကို အဓိကထားပါ။",
        }

    if last20_pct is not None and total_n >= 15 and gap_20 <= -7.0:
        return {
            "status": "Moderate",
            "action": f"Early Warning: No-Bet/Mod {mod_up:.2f} ဖြင့် စမ်းစစ်ပါ",
            "reason": f"Last 50 ({anchor_pct:.1f}%) ခံနိုင်သေးသော်လည်း Last 20 ({last20_pct:.1f}%) က {abs(gap_20):.1f} pp ကျနေ၍ Stake လျှော့ပြီး No-Bet limit ကို {mod_up:.2f} ဝန်းကျင် တင်သင့်သည်။",
        }

    if last50_pct is not None and total_n >= 50 and last50_pct >= 58.0 and (last20_pct is None or last20_pct >= 55.0):
        return {
            "status": "Strong",
            "action": f"လက်ရှိ Limit ထိန်းထားပါ (လိုအပ်ပါက Mod {mod_dn:.2f} / Strong {str_dn:.2f})",
            "reason": f"Last 50 ({last50_pct:.1f}%) နှင့် Last 20 ({last20_pct:.1f}% if last20_pct else '—') တို့ ငြိမ်နေ၍ လက်ရှိ Limit ကို ဆက်သုံးနိုင်သည်။",
        }

    return {
        "status": "Moderate",
        "action": f"လက်ရှိ Limit ({current_mod_limit:.2f} / {current_strong_limit:.2f}) အတိုင်း ထိန်းပါ",
        "reason": f"Historical {overall_pct:.1f}%၊ Last 50 {f'{last50_pct:.1f}%' if last50_pct is not None else 'မပြည့်သေး'}၊ Last 20 {f'{last20_pct:.1f}%' if last20_pct is not None else '—'} ဖြစ်၍ ကြီးမားသော Limit အပြောင်းအလဲ မလိုသေးပါ။",
    }


def _init_linefit_breakdown() -> Dict[str, Dict[str, Dict[str, int]]]:
    return {
        sig: {
            tier: {"hits": 0, "n": 0}
            for tier in ("Skip", "Moderate", "Strong")
        }
        for sig in SIGNAL_ORDER
    }


def run_auto_backtest(
    finished_matches: List[Dict[str, Any]],
    attack_power: float = DEFAULT_ATTACK_POWER,
    warmup_matches: int = DEFAULT_WARMUP_MATCHES,
    calibration_holdout: int = DEFAULT_CALIBRATION_HOLDOUT,
    min_moderate_1x2_prob: float = DEFAULT_MIN_MODERATE_1X2_PROB,
    min_moderate_ou_prob: float = DEFAULT_MIN_MODERATE_OU_PROB,
    min_strong_prob: float = 0.62,
    calibration_shrink: float = DEFAULT_CALIBRATION_SHRINK,
    home_elo_advantage: float = DEFAULT_HOME_ELO_ADVANTAGE,
    elo_exp: float = DEFAULT_ELO_EXP,
    auto_tune: bool = True,
) -> Dict[str, Any]:
    valid = [
        m for m in sorted(finished_matches, key=lambda x: (x.get("utcDate", ""), x.get("matchday") or 0))
        if m.get("homeTeam", {}).get("name") and m.get("awayTeam", {}).get("name")
        and (m.get("score") or {}).get("fullTime", {}).get("home") is not None
        and (m.get("score") or {}).get("fullTime", {}).get("away") is not None
    ]

    empty = {
        "evaluated": 0,
        "total_season_matches": len(valid),
        "used_warmup": int(warmup_matches),
        "used_holdout": int(calibration_holdout),
        "analytics": {},
        "signal_stats": {},
        "signal_linefit_breakdown": _init_linefit_breakdown(),
        "rolling_summary": {},
        "rows": [],
        "calibrator": {"temperature_1x2": 1.0, "temperature_ou": 1.0, "dixon_coles_rho": DIXON_COLES_RHO, "training_matches": 0.0},
        "calibration": {},
        "rolling": [],
        "drift": [],
        "optimization": {},
    }

    if auto_tune:
        warm, cal_n = compute_auto_split(len(valid))
        remaining = len(valid) - warm
        if remaining < 15:
            return empty
        cal_n = max(5, min(cal_n, max(5, remaining - 8)))
    else:
        warm = max(5, int(warmup_matches))
        remaining = len(valid) - warm
        if remaining < 25:
            return empty
        cal_n = max(5, min(max(5, remaining - 10), int(calibration_holdout)))

    cal_set = valid[warm : warm + cal_n]
    test_set = valid[warm + cal_n :]

    if auto_tune:
        attack_candidates, elo_candidates = [0.50, 0.65, 0.80], [0.12, 0.20, 0.28]
        home_adv_candidates, shrink_candidates, rho_candidates = [30.0, 42.0, 55.0], [0.12, 0.22, 0.32], [-0.09, -0.05, -0.01]
    else:
        attack_candidates = sorted(set(round(clamp(attack_power + d, 0.40, 1.00), 2) for d in (-0.10, 0.0, 0.10)))
        elo_candidates = sorted(set(round(clamp(elo_exp + d, 0.04, 0.35), 2) for d in (-0.04, 0.0, 0.04)))
        home_adv_candidates, shrink_candidates, rho_candidates = [float(home_elo_advantage)], [float(calibration_shrink)], [float(DIXON_COLES_RHO)]

    best_params = {
        "attack_power": float(attack_power),
        "elo_exp": float(elo_exp),
        "home_elo_advantage": float(home_elo_advantage),
        "calibration_shrink": float(calibration_shrink),
        "dixon_coles_rho": float(DIXON_COLES_RHO),
    }
    best_loss = float("inf")

    snapshot_cache: Dict[Tuple[float, float], List[Dict[str, Any]]] = {}
    for c_adv in home_adv_candidates:
        for c_atk in attack_candidates:
            snaps, hist_tmp = [], list(valid[:warm])
            for cm in cal_set:
                snaps.append(build_ratings_and_xg_stats(hist_tmp, attack_power=c_atk, home_elo_advantage=c_adv))
                hist_tmp.append(cm)
            snapshot_cache[(c_atk, c_adv)] = snaps

    for c_adv in home_adv_candidates:
        for c_atk in attack_candidates:
            snaps = snapshot_cache[(c_atk, c_adv)]
            for c_elo in elo_candidates:
                for c_shr in shrink_candidates:
                    for c_rho in rho_candidates:
                        losses = []
                        for cm, snap in zip(cal_set, snaps):
                            cp = predict_match(cm["homeTeam"]["name"], cm["awayTeam"]["name"], parse_datetime(cm.get("utcDate")), snap, calibration_shrink=c_shr, elo_exp=c_elo, dixon_coles_rho=c_rho)
                            pp = cp["probabilities"]
                            ch, ca = int(cm["score"]["fullTime"]["home"]), int(cm["score"]["fullTime"]["away"])
                            yi = 0 if ch > ca else (1 if ch == ca else 2)
                            pv = [pp["home_win"], pp["draw"], pp["away_win"]]
                            losses.append(-math.log(max(float(pv[yi]), 1e-9)) - (int(ch + ca >= 3) * math.log(max(float(pp["over25"]), 1e-9)) + (1 - int(ch + ca >= 3)) * math.log(max(float(pp["under25"]), 1e-9))))
                        score = float(np.mean(losses)) if losses else float("inf")
                        if score < best_loss:
                            best_loss = score
                            best_params = {"attack_power": float(c_atk), "elo_exp": float(c_elo), "home_elo_advantage": float(c_adv), "calibration_shrink": float(c_shr), "dixon_coles_rho": float(c_rho)}

    attack_power = best_params["attack_power"]
    elo_exp = best_params["elo_exp"]
    home_elo_advantage = best_params["home_elo_advantage"]
    calibration_shrink = best_params["calibration_shrink"]
    dixon_coles_rho = best_params["dixon_coles_rho"]

    history = list(valid[:warm])
    cal_rows, mod_1x2_samples, mod_ou_samples = [], [], []
    for m in cal_set:
        snap = build_ratings_and_xg_stats(history, attack_power=attack_power, home_elo_advantage=home_elo_advantage)
        pred = predict_match(m["homeTeam"]["name"], m["awayTeam"]["name"], parse_datetime(m.get("utcDate")), snap, calibration_shrink=0.0, elo_exp=elo_exp, dixon_coles_rho=dixon_coles_rho)
        p, est = pred["probabilities"], pred["implied_myanmar"]
        hg, ag = int(m["score"]["fullTime"]["home"]), int(m["score"]["fullTime"]["away"])
        total = hg + ag
        cal_rows.append({"p1": [p["home_win"], p["draw"], p["away_win"]], "y1": 0 if hg > ag else (1 if hg == ag else 2), "po": p["over25"], "yo": int(total >= 3)})

        pvec_c = np.asarray([p["home_win"], p["draw"], p["away_win"]], dtype=float)
        idx_c = int(np.argmax(pvec_c))
        res_c = ["Home", "Draw", "Away"][idx_c]
        act_c = "Home" if hg > ag else ("Away" if ag > hg else "Draw")
        lf_12_c = None
        if res_c in {"Home", "Away"}:
            pay_12_c = _evaluate_picked_side_body_payout("home" if res_c == "Home" else "away", hg, ag, est["fav_side"], int(est["body_line"]), int(est["body_juice"]))
            if pay_12_c is not None:
                lf_12_c = pay_12_c >= 0.1
        mod_1x2_samples.append((float(pvec_c[idx_c]), res_c == act_c, lf_12_c))

        ou_c = "Over 2.5" if p["over25"] >= p["under25"] else "Under 2.5"
        pay_ou_c = _evaluate_picked_side_totals_payout(ou_c, total, int(est["goal_line"]), int(est["goal_juice"]))
        mod_ou_samples.append((float(max(p["over25"], p["under25"])), ou_c == ("Over 2.5" if total >= 3 else "Under 2.5"), (pay_ou_c >= 0.1) if pay_ou_c is not None else None))
        history.append(m)

    calibrator = _fit_calibrator(cal_rows, calibration_shrink)
    calibrator["dixon_coles_rho"] = dixon_coles_rho
    eff_mod_1x2 = _suggest_threshold_from_holdout(mod_1x2_samples, min_moderate_1x2_prob, min_strong_prob) if auto_tune else min(float(min_moderate_1x2_prob), float(min_strong_prob))
    eff_mod_ou = _suggest_threshold_from_holdout(mod_ou_samples, min_moderate_ou_prob, min_strong_prob) if auto_tune else min(float(min_moderate_ou_prob), float(min_strong_prob))

    res_hits = ou_hits = exact_hits = 0
    strong_1x2_n = strong_1x2_hits = strong_1_n = strong_1_hits = strong_2_n = strong_2_hits = 0
    mod_1x2_n = mod_1x2_hits = mod_1_n = mod_1_hits = mod_2_n = mod_2_hits = 0
    strong_1_lf_n = strong_1_lf_hits = strong_2_lf_n = strong_2_lf_hits = 0
    mod_1_lf_n = mod_1_lf_hits = mod_2_lf_n = mod_2_lf_hits = 0
    strong_gd_n = strong_gd_hits = mod_gd_n = mod_gd_hits = 0
    strong_ou_n = strong_ou_hits = strong_o_n = strong_o_hits = strong_u_n = strong_u_hits = 0
    mod_ou_n = mod_ou_hits = mod_o_n = mod_o_hits = mod_u_n = mod_u_hits = 0
    strong_o_lf_n = strong_o_lf_hits = strong_u_lf_n = strong_u_lf_hits = 0
    mod_o_lf_n = mod_o_lf_hits = mod_u_lf_n = mod_u_lf_hits = 0
    strong_xg_n = strong_xg_hits = mod_xg_n = mod_xg_hits = 0
    brier_scores, log_losses, conf1, hit1, confo, hito, res_flags, ou_flags, rows = [], [], [], [], [], [], [], [], []
    linefit_breakdown = _init_linefit_breakdown()

    for m in test_set:
        snap = build_ratings_and_xg_stats(history, attack_power=attack_power, home_elo_advantage=home_elo_advantage)
        h, a = m["homeTeam"]["name"], m["awayTeam"]["name"]
        pred = predict_match(h, a, parse_datetime(m.get("utcDate")), snap, calibration_shrink=calibration_shrink, elo_exp=elo_exp, dixon_coles_rho=dixon_coles_rho, calibrator=calibrator)
        p, est = pred["probabilities"], pred["implied_myanmar"]
        matrix = pred["score_matrix"]
        hg, ag = int(m["score"]["fullTime"]["home"]), int(m["score"]["fullTime"]["away"])
        total = hg + ag

        actual_res = "Home" if hg > ag else ("Away" if ag > hg else "Draw")
        yi = 0 if actual_res == "Home" else (1 if actual_res == "Draw" else 2)
        pvec = np.asarray([p["home_win"], p["draw"], p["away_win"]], dtype=float)
        brier_scores.append(float(np.mean((pvec - np.eye(3)[yi]) ** 2)))
        log_losses.append(-math.log(max(float(pvec[yi]), 1e-9)))
        pred_res_idx = int(np.argmax(pvec))
        pred_res, pred_res_prob = ["Home", "Draw", "Away"][pred_res_idx], float(pvec[pred_res_idx])
        res_ok = pred_res == actual_res
        res_hits += int(res_ok)
        conf1.append(pred_res_prob)
        hit1.append(float(res_ok))
        res_flags.append(int(res_ok))

        body_line_i, body_juice_i = int(est["body_line"]), int(est["body_juice"])
        fav_side_s = est["fav_side"]
        picked_12_lf_payout = _evaluate_picked_side_body_payout("home" if pred_res == "Home" else "away", hg, ag, fav_side_s, body_line_i, body_juice_i) if pred_res in {"Home", "Away"} else None

        body_fit_row = compute_matrix_handicap_fit(matrix, fav_side=fav_side_s, body_line=body_line_i, body_juice=body_juice_i)
        fav_win_prob_row = p["home_win"] if fav_side_s == "home" else p["away_win"]
        win_by_2plus_row = p["home_win_by_2plus"] if fav_side_s == "home" else p["away_win_by_2plus"]
        body_filter_status = evaluate_real_body_line_filter(
            fav_side=fav_side_s,
            fav_win_prob=fav_win_prob_row,
            expected_gd=pred["expected_gd"],
            body_line=body_line_i,
            body_juice=body_juice_i,
            body_fit=body_fit_row,
            win_by_2plus_prob=win_by_2plus_row,
            min_strong_prob=min_strong_prob,
        )["status"]

        def _record_1x2_lf(sig_key: str) -> None:
            if picked_12_lf_payout is not None:
                bucket = linefit_breakdown[sig_key][body_filter_status]
                bucket["n"] += 1
                bucket["hits"] += int(picked_12_lf_payout >= 0.1)

        if pred_res_prob >= min_strong_prob:
            strong_1x2_n += 1
            strong_1x2_hits += int(res_ok)
            if pred_res == "Home":
                strong_1_n += 1; strong_1_hits += int(res_ok)
                if picked_12_lf_payout is not None: strong_1_lf_n += 1; strong_1_lf_hits += int(picked_12_lf_payout >= 0.1)
                _record_1x2_lf("Strong 1")
            elif pred_res == "Away":
                strong_2_n += 1; strong_2_hits += int(res_ok)
                if picked_12_lf_payout is not None: strong_2_lf_n += 1; strong_2_lf_hits += int(picked_12_lf_payout >= 0.1)
                _record_1x2_lf("Strong 2")
        elif pred_res_prob >= eff_mod_1x2:
            mod_1x2_n += 1
            mod_1x2_hits += int(res_ok)
            if pred_res == "Home":
                mod_1_n += 1; mod_1_hits += int(res_ok)
                if picked_12_lf_payout is not None: mod_1_lf_n += 1; mod_1_lf_hits += int(picked_12_lf_payout >= 0.1)
                _record_1x2_lf("Moderate 1")
            elif pred_res == "Away":
                mod_2_n += 1; mod_2_hits += int(res_ok)
                if picked_12_lf_payout is not None: mod_2_lf_n += 1; mod_2_lf_hits += int(picked_12_lf_payout >= 0.1)
                _record_1x2_lf("Moderate 2")

        actual_ou = "Over 2.5" if total >= 3 else "Under 2.5"
        pred_ou = "Over 2.5" if p["over25"] >= p["under25"] else "Under 2.5"
        pred_ou_prob = float(max(p["over25"], p["under25"]))
        ou_ok = pred_ou == actual_ou
        ou_hits += int(ou_ok)
        confo.append(pred_ou_prob); hito.append(float(ou_ok)); ou_flags.append(int(ou_ok))

        gline, gjuice = int(est["goal_line"]), int(est["goal_juice"])
        picked_ou_lf_payout = _evaluate_picked_side_totals_payout(pred_ou, total, gline, gjuice)

        ou_side_row = "over" if pred_ou == "Over 2.5" else "under"
        goal_fit_row = compute_matrix_totals_fit(matrix, goal_line=gline, goal_juice=gjuice, side=ou_side_row)
        goal_filter_status = evaluate_real_goal_line_filter(
            p_over25=p["over25"],
            p_under25=p["under25"],
            expected_total_goals=pred["expected_total_goals"],
            goal_line=gline,
            goal_juice=gjuice,
            goal_fit=goal_fit_row,
            ou_side=ou_side_row,
            min_strong_prob=min_strong_prob,
        )["status"]

        def _record_ou_lf(sig_key: str) -> None:
            if picked_ou_lf_payout is not None:
                bucket = linefit_breakdown[sig_key][goal_filter_status]
                bucket["n"] += 1
                bucket["hits"] += int(picked_ou_lf_payout >= 0.1)

        if pred_ou_prob >= min_strong_prob:
            strong_ou_n += 1; strong_ou_hits += int(ou_ok)
            if pred_ou == "Over 2.5":
                strong_o_n += 1; strong_o_hits += int(ou_ok)
                if picked_ou_lf_payout is not None: strong_o_lf_n += 1; strong_o_lf_hits += int(picked_ou_lf_payout >= 0.1)
                _record_ou_lf("Strong O")
            else:
                strong_u_n += 1; strong_u_hits += int(ou_ok)
                if picked_ou_lf_payout is not None: strong_u_lf_n += 1; strong_u_lf_hits += int(picked_ou_lf_payout >= 0.1)
                _record_ou_lf("Strong U")
        elif pred_ou_prob >= eff_mod_ou:
            mod_ou_n += 1; mod_ou_hits += int(ou_ok)
            if pred_ou == "Over 2.5":
                mod_o_n += 1; mod_o_hits += int(ou_ok)
                if picked_ou_lf_payout is not None: mod_o_lf_n += 1; mod_o_lf_hits += int(picked_ou_lf_payout >= 0.1)
                _record_ou_lf("Moderate O")
            else:
                mod_u_n += 1; mod_u_hits += int(ou_ok)
                if picked_ou_lf_payout is not None: mod_u_lf_n += 1; mod_u_lf_hits += int(picked_ou_lf_payout >= 0.1)
                _record_ou_lf("Moderate U")

        fav_actual = float(hg - ag) if fav_side_s == "home" else float(ag - hg)
        body_payout = evaluate_asian_handicap_payout(fav_actual, body_line_i, body_juice_i)
        gd_rate = float(pred.get("gd_pred_rate", 0.5))
        if abs(body_payout) >= 0.1:
            if gd_rate >= min_strong_prob: strong_gd_n += 1; strong_gd_hits += int(body_payout >= 0.1)
            elif gd_rate >= eff_mod_1x2: mod_gd_n += 1; mod_gd_hits += int(body_payout >= 0.1)

        gp = evaluate_totals_payout(float(total), gline, gjuice, side="over")
        xg_rate = float(pred.get("xg_pred_rate", 0.5))
        if abs(gp) >= 0.1:
            if xg_rate >= min_strong_prob: strong_xg_n += 1; strong_xg_hits += int(gp >= 0.1)
            elif xg_rate >= eff_mod_ou: mod_xg_n += 1; mod_xg_hits += int(gp >= 0.1)

        score = f"{hg}-{ag}"
        top = pred["top_scores"][0][0] if pred.get("top_scores") else ""
        exact = top == score
        exact_hits += int(exact)
        rows.append({
            "MD": f"MD {m.get('matchday') or '—'}",
            "Match": f"{h} vs {a}",
            "Score": score,
            "Est. MM Odds": f"{est['fav_short']} {est['body_token']} (Ref:{format_ref_line(est['raw_body_line'])}) / {est['goal_token']} (Ref:{format_ref_line(est['raw_goal_line'])})",
            "Line Fit": f"B:{'✅' if body_payout >= 0.1 else ('❌' if body_payout <= -0.1 else '➖')} G:{'✅' if gp >= 0.1 else ('❌' if gp <= -0.1 else '➖')}",
            "1X2 Pick": f"{pred_res} ({pred_res_prob*100:.0f}%)",
            "1X2": "✅" if res_ok else "❌",
            "O/U Pick": f"{pred_ou} ({pred_ou_prob*100:.0f}%)",
            "O/U": "✅" if ou_ok else "❌",
            "Top Score": f"{top} {'✅' if exact else '❌'}",
        })
        history.append(m)

    n = len(rows)
    ece1, eceou = _expected_calibration_error(conf1, hit1), _expected_calibration_error(confo, hito)
    meanp = float(np.mean(conf1)) if conf1 else None
    meany = float(np.mean(hit1)) if hit1 else None
    overall_gap = abs(meanp - meany) if meanp is not None else None

    signal_stats = {
        "Strong 1": _pack_signal_stat(strong_1_hits, strong_1_n, strong_1_lf_hits, strong_1_lf_n),
        "Strong 2": _pack_signal_stat(strong_2_hits, strong_2_n, strong_2_lf_hits, strong_2_lf_n),
        "Strong O": _pack_signal_stat(strong_o_hits, strong_o_n, strong_o_lf_hits, strong_o_lf_n),
        "Strong U": _pack_signal_stat(strong_u_hits, strong_u_n, strong_u_lf_hits, strong_u_lf_n),
        "Moderate 1": _pack_signal_stat(mod_1_hits, mod_1_n, mod_1_lf_hits, mod_1_lf_n),
        "Moderate 2": _pack_signal_stat(mod_2_hits, mod_2_n, mod_2_lf_hits, mod_2_lf_n),
        "Moderate O": _pack_signal_stat(mod_o_hits, mod_o_n, mod_o_lf_hits, mod_o_lf_n),
        "Moderate U": _pack_signal_stat(mod_u_hits, mod_u_n, mod_u_lf_hits, mod_u_lf_n),
    }

    overall_1x2_pct = (res_hits / n * 100.0) if n > 0 else None
    overall_ou_pct = (ou_hits / n * 100.0) if n > 0 else None
    l50_1x2_pct, l50_1x2_txt = _window_pct_and_label(res_flags, 50)
    l20_1x2_pct, l20_1x2_txt = _window_pct_and_label(res_flags, 20)
    l50_ou_pct, l50_ou_txt = _window_pct_and_label(ou_flags, 50)
    l20_ou_pct, l20_ou_txt = _window_pct_and_label(ou_flags, 20)

    rolling_summary = {
        "n": n,
        "1x2": {
            "overall_pct": overall_1x2_pct,
            "overall_txt": _fmt_rate(_safe_rate(res_hits, n), n, res_hits),
            "last50_pct": l50_1x2_pct,
            "last50_txt": l50_1x2_txt,
            "last20_pct": l20_1x2_pct,
            "last20_txt": l20_1x2_txt,
            "advice": _build_market_limit_advice("1×2", overall_1x2_pct, l50_1x2_pct, l20_1x2_pct, n, eff_mod_1x2, min_strong_prob),
        },
        "ou": {
            "overall_pct": overall_ou_pct,
            "overall_txt": _fmt_rate(_safe_rate(ou_hits, n), n, ou_hits),
            "last50_pct": l50_ou_pct,
            "last50_txt": l50_ou_txt,
            "last20_pct": l20_ou_pct,
            "last20_txt": l20_ou_txt,
            "advice": _build_market_limit_advice("O/U", overall_ou_pct, l50_ou_pct, l20_ou_pct, n, eff_mod_ou, min_strong_prob),
        },
    }

    analytics = {
        "1x2": {
            "Overall 1×2 Hit Rate": _fmt_rate(_safe_rate(res_hits, n), n, res_hits),
            "Strong 1×2": _fmt_rate(_safe_rate(strong_1x2_hits, strong_1x2_n), strong_1x2_n, strong_1x2_hits),
            "Strong 1": _fmt_rate(_safe_rate(strong_1_hits, strong_1_n), strong_1_n, strong_1_hits),
            "Strong 1 Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(strong_1_lf_hits, strong_1_lf_n), strong_1_lf_n, strong_1_lf_hits),
            "Strong 2": _fmt_rate(_safe_rate(strong_2_hits, strong_2_n), strong_2_n, strong_2_hits),
            "Strong 2 Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(strong_2_lf_hits, strong_2_lf_n), strong_2_lf_n, strong_2_lf_hits),
            "Moderate 1×2": _fmt_rate(_safe_rate(mod_1x2_hits, mod_1x2_n), mod_1x2_n, mod_1x2_hits),
            "Moderate 1": _fmt_rate(_safe_rate(mod_1_hits, mod_1_n), mod_1_n, mod_1_hits),
            "Moderate 1 Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(mod_1_lf_hits, mod_1_lf_n), mod_1_lf_n, mod_1_lf_hits),
            "Moderate 2": _fmt_rate(_safe_rate(mod_2_hits, mod_2_n), mod_2_n, mod_2_hits),
            "Moderate 2 Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(mod_2_lf_hits, mod_2_lf_n), mod_2_lf_n, mod_2_lf_hits),
            "Strong Goal Difference": _fmt_rate(_safe_rate(strong_gd_hits, strong_gd_n), strong_gd_n, strong_gd_hits),
            "Moderate Goal Difference": _fmt_rate(_safe_rate(mod_gd_hits, mod_gd_n), mod_gd_n, mod_gd_hits),
        },
        "ou": {
            "Overall O/U Hit Rate": _fmt_rate(_safe_rate(ou_hits, n), n, ou_hits),
            "Strong O/U": _fmt_rate(_safe_rate(strong_ou_hits, strong_ou_n), strong_ou_n, strong_ou_hits),
            "Strong O": _fmt_rate(_safe_rate(strong_o_hits, strong_o_n), strong_o_n, strong_o_hits),
            "Strong O Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(strong_o_lf_hits, strong_o_lf_n), strong_o_lf_n, strong_o_lf_hits),
            "Strong U": _fmt_rate(_safe_rate(strong_u_hits, strong_u_n), strong_u_n, strong_u_hits),
            "Strong U Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(strong_u_lf_hits, strong_u_lf_n), strong_u_lf_n, strong_u_lf_hits),
            "Moderate O/U": _fmt_rate(_safe_rate(mod_ou_hits, mod_ou_n), mod_ou_n, mod_ou_hits),
            "Moderate O": _fmt_rate(_safe_rate(mod_o_hits, mod_o_n), mod_o_n, mod_o_hits),
            "Moderate O Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(mod_o_lf_hits, mod_o_lf_n), mod_o_lf_n, mod_o_lf_hits),
            "Moderate U": _fmt_rate(_safe_rate(mod_u_hits, mod_u_n), mod_u_n, mod_u_hits),
            "Moderate U Linefit Accuracy (ကြေးကိုက်%)": _fmt_rate(_safe_rate(mod_u_lf_hits, mod_u_lf_n), mod_u_lf_n, mod_u_lf_hits),
            "Strong Expected Goals": _fmt_rate(_safe_rate(strong_xg_hits, strong_xg_n), strong_xg_n, strong_xg_hits),
            "Moderate Expected Goals": _fmt_rate(_safe_rate(mod_xg_hits, mod_xg_n), mod_xg_n, mod_xg_hits),
        },
        "quality": {
            "Exact Score Accuracy": _fmt_rate(_safe_rate(exact_hits, n), n, exact_hits),
            "1×2 Multiclass Brier": f"{float(np.mean(brier_scores)):.4f}" if brier_scores else "—",
            "1×2 Log Loss": f"{float(np.mean(log_losses)):.4f}" if log_losses else "—",
            "1×2 ECE (Top-class)": f"{ece1*100:.2f}%" if ece1 is not None else "—",
            "O/U ECE (Top-side)": f"{eceou*100:.2f}%" if eceou is not None else "—",
            "Top-class calibration gap": f"{overall_gap*100:.1f} pp (Pred {meanp*100:.1f}% vs Act {meany*100:.1f}%)" if overall_gap is not None else "—",
            "Calibration holdout matches": str(len(cal_rows)),
            "Evaluation matches": str(n),
        },
    }

    rolling = [{"Window": f"Last {w}", "1X2 Accuracy": round(100 * float(np.mean(res_flags[-w:])), 1), "O/U Accuracy": round(100 * float(np.mean(ou_flags[-w:])), 1), "Matches": w} for w in (20, 50, 100) if n >= w]
    chunk = max(10, min(20, n // 3 if n >= 30 else 10))
    drift = [{"Period": f"{i+1}-{i+len(res_flags[i:i+chunk])}", "1X2": round(100 * float(np.mean(res_flags[i:i+chunk])), 1), "O/U": round(100 * float(np.mean(ou_flags[i:i+chunk])), 1), "N": len(res_flags[i:i+chunk])} for i in range(0, n, chunk) if res_flags[i:i+chunk]]

    return {
        "evaluated": n,
        "total_season_matches": len(valid),
        "used_warmup": warm,
        "used_holdout": len(cal_rows),
        "tuned_1x2_prob": eff_mod_1x2,
        "tuned_ou_prob": eff_mod_ou,
        "analytics": analytics,
        "signal_stats": signal_stats,
        "signal_linefit_breakdown": linefit_breakdown,
        "rolling_summary": rolling_summary,
        "rows": list(reversed(rows)),
        "calibrator": calibrator,
        "calibration": {"ece_1x2": ece1, "ece_ou": eceou, "calibration_matches": len(cal_rows)},
        "rolling": rolling,
        "drift": drift,
        "optimization": {
            "status": (
                f"{'Auto-Tune' if auto_tune else 'Holdout Grid Search'} ({len(cal_rows)} cal matches, warm={warm}) -> "
                f"HomeAdv {home_elo_advantage:.1f}, Atk {attack_power:.2f}, EloExp {elo_exp:.2f}, "
                f"Shrink {calibration_shrink:.2f}, Rho {dixon_coles_rho:.2f}, "
                f"Mod1×2 {eff_mod_1x2*100:.0f}%, ModO/U {eff_mod_ou*100:.0f}% (Loss {best_loss:.4f})."
            ),
            "attack_power": attack_power,
            "elo_exp": elo_exp,
            "home_elo_advantage": home_elo_advantage,
            "calibration_shrink": calibration_shrink,
            "dixon_coles_rho": dixon_coles_rho,
            "tuned_1x2_prob": eff_mod_1x2,
            "tuned_ou_prob": eff_mod_ou,
            "validation_loss": best_loss,
        },
    }


# -----------------------------
# Burmese Detailed Analysis Engine
# -----------------------------


def _confidence_tier(prob: float, min_strong_prob: float, min_moderate_prob: float = 0.55) -> str:
    return "Strong PICK (ခိုင်မာသော ရွေးချယ်မှု)" if prob >= min_strong_prob else ("Moderate / CAUTION (သတိထား ရွေးချယ်ရန်)" if prob >= min_moderate_prob else "Skip / NO BET (ဖြစ်နိုင်ခြေနည်း — ကျော်သင့်သည်)")


def _pick_score(prob: float, vb: Optional[Dict[str, Any]], odds_fetched: bool, min_strong_prob: float, min_moderate_prob: float = 0.55) -> float:
    if prob < min_moderate_prob:
        return prob * 40.0 - 25.0
    score = prob * 100.0 + (12.0 if prob >= min_strong_prob else 0.0)
    if odds_fetched and vb:
        ev, edge = vb.get("Expected value") or 0.0, vb.get("Edge") or 0.0
        if ev > 0:
            score += min(ev, 0.25) * 18.0 + min(max(0.0, edge), 0.15) * 20.0
        elif ev < -0.12:
            score += max(ev, -0.35) * 20.0
    return score


def _fit_verdict_text(profit_prob: float, exp_payout: float) -> str:
    if profit_prob >= 0.55 and exp_payout > 2.0:
        return f"ကြေးကိုက်နိုင်ခြေ မြင့်မားသည် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
    if profit_prob >= 0.48 and exp_payout >= -3.0:
        return f"ကြေးမျှတ / သတိထားရွေးချယ်ရန် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"
    return f"ကြေးမကိုက်နိုင်ပါ / ကြေးပြင်းသည် (အမြတ်ရနိုင်ခြေ {profit_prob*100:.1f}%, Exp Payout {exp_payout:+.1f}%)"


def build_detailed_burmese_analysis(
    home_name: str,
    away_name: str,
    model: Dict[str, Any],
    odds_parsed: Dict[str, Any],
    value_bets: List[Dict[str, Any]],
    myanmar_bundle: Dict[str, Any],
    team_news_summary: Dict[str, Any],
    odds_fetched: bool,
    live_fetched: bool,
    min_moderate_1x2_prob: float = DEFAULT_MIN_MODERATE_1X2_PROB,
    min_moderate_ou_prob: float = DEFAULT_MIN_MODERATE_OU_PROB,
    min_strong_prob: float = 0.62,
) -> str:
    p = model["probabilities"]
    gd, lam_h, lam_a = model["expected_gd"], model["lam_home"], model["lam_away"]
    total_xg = lam_h + lam_a
    gd_rate, xg_rate = float(model.get("gd_pred_rate", 0.5)), float(model.get("xg_pred_rate", 0.5))
    tight_p = model.get("tight_score_prob", 0.0) * 100.0
    vb_by_key = {row["key"]: row for row in value_bets}

    home_score = _pick_score(p["home_win"], vb_by_key.get("home"), odds_fetched, min_strong_prob, min_moderate_1x2_prob)
    away_score = _pick_score(p["away_win"], vb_by_key.get("away"), odds_fetched, min_strong_prob, min_moderate_1x2_prob)
    best_team_label, best_team_prob, best_team_vb = (f"အိမ်ကွင်းအသင်း ({home_name})", p["home_win"], vb_by_key.get("home")) if home_score >= away_score else (f"အဝေးကွင်းအသင်း ({away_name})", p["away_win"], vb_by_key.get("away"))

    over_score = _pick_score(p["over25"], vb_by_key.get("over25"), odds_fetched, min_strong_prob, min_moderate_ou_prob)
    under_score = _pick_score(p["under25"], vb_by_key.get("under25"), odds_fetched, min_strong_prob, min_moderate_ou_prob)
    best_ou_label, best_ou_prob, best_ou_vb = ("ဂိုးပေါင်းအပေါ် (Over 2.5 goals)", p["over25"], vb_by_key.get("over25")) if over_score >= under_score else ("ဂိုးပေါင်းအောက် (Under 2.5 goals)", p["under25"], vb_by_key.get("under25"))

    overall_options = [
        (best_team_label, best_team_prob, best_team_vb, max(home_score, away_score), min_moderate_1x2_prob),
        (best_ou_label, best_ou_prob, best_ou_vb, max(over_score, under_score), min_moderate_ou_prob),
    ]
    best_overall_label, best_overall_prob, best_overall_vb, _, best_overall_min_mod = max(overall_options, key=lambda x: x[3])

    body_fit, body_filter = myanmar_bundle["body_fit"], myanmar_bundle["body_filter"]
    goal_fit, goal_filter = myanmar_bundle["goal_fit"], myanmar_bundle["goal_filter"]

    lines: List[str] = ["### အသေးစိတ် သုံးသပ်ချက်", ""]
    if best_overall_prob < best_overall_min_mod:
        lines.append("၁။ **အရွေးချယ်သင့်ဆုံး — Skip / NO BET (ရှင်းလင်းသော အသာစီးမရှိသေးပါ):**")
        lines.append(f"* ခန့်မှန်းဂိုးစုစုပေါင်းမှာ **{total_xg:.2f} ဂိုး** (အိမ်ကွင်း **{lam_h:.2f}** / အဝေးကွင်း **{lam_a:.2f}**) ဖြစ်ပြီး သတ်မှတ် No-Bet Limit အထက် မရောက်သေးပါ။")
    else:
        tier_txt = _confidence_tier(best_overall_prob, min_strong_prob, best_overall_min_mod)
        lines.append(f"၁။ **အရွေးချယ်သင့်ဆုံး - {best_overall_label} [{tier_txt}]:**")
        d1 = f"Calibrated Model ဖြစ်နိုင်ခြေမှာ **{best_overall_prob * 100:.1f}%** ရှိပြီး ခန့်မှန်းဂိုးစုစုပေါင်းမှာ **{total_xg:.2f} ဂိုး** (အိမ်ကွင်း **{lam_h:.2f}** / အဝေးကွင်း **{lam_a:.2f}**) ဖြစ်ပါသည်။"
        if odds_fetched and best_overall_vb:
            ov_odds = best_overall_vb["Best odds"]
            ov_ev = (best_overall_vb["Expected value"] or 0.0) * 100.0
            ov_edge = (best_overall_vb["Edge"] or 0.0) * 100.0
            mkt_p = best_overall_vb.get("No-vig market probability")
            mkt_txt = f" (No-vig ဈေးကွက် {mkt_p * 100:.1f}%)" if mkt_p is not None else ""
            lines.append(f"* {d1} အကောင်းဆုံး ပေါက်ကြေးမှာ **{ov_odds:.2f}** ရှိပြီး **Edge {ov_edge:+.1f} pp**{mkt_txt}၊ **EV {ov_ev:+.1f}%** ဖြစ်ပါသည်။")
        else:
            lines.append(f"* {d1}")
        if tight_p >= 24.0 or p["draw"] >= 0.26:
            lines.append(f"* **သတိပေးချက် (Tight / Draw Risk):** သရေဖြစ်နိုင်ခြေ **{p['draw']*100:.1f}%** နှင့် `1-1` / `1-0` / `0-1` **{tight_p:.1f}%** ရှိပါသည်။")

    lines.append("")
    lines.append(f"၂။ **1×2 ခန့်မှန်းချက် - အိမ်ကွင်း ({home_name}) vs အဝေးကွင်း ({away_name}):**")
    lines.append(f"* အိမ်ကွင်း **{p['home_win']*100:.1f}%**၊ သရေ **{p['draw']*100:.1f}%**၊ အဝေးကွင်း **{p['away_win']*100:.1f}%** | Exp GD **{gd:+.2f}**")
    lines.append(f"* **1×2 အောက်ခြေမှတ်ချက် — {best_team_label} ({best_team_prob*100:.1f}%) — {_confidence_tier(best_team_prob, min_strong_prob, min_moderate_1x2_prob)}**")
    lines.append(f"* **Goal Difference Rate:** **{gd_rate*100:.1f}%** ({_rate_tier_label(gd_rate, min_strong_prob, min_moderate_1x2_prob)}) | ဘော်ဒီကြေး **{myanmar_bundle['body_display']}** — {_fit_verdict_text(body_fit['profit_prob'], body_fit['expected_payout'])}")
    lines.append(f"* **Real Body Line Filter ({body_filter['status']}):** {body_filter['reason']}")

    lines.append("")
    lines.append("၃။ **O/U ခန့်မှန်းချက် - Over 2.5 vs Under 2.5:**")
    lines.append(f"* Over 2.5 **{p['over25']*100:.1f}%** | Under 2.5 **{p['under25']*100:.1f}%** | Total xG **{total_xg:.2f}**")
    lines.append(f"* **O/U အောက်ခြေမှတ်ချက် — {best_ou_label} ({best_ou_prob*100:.1f}%) — {_confidence_tier(best_ou_prob, min_strong_prob, min_moderate_ou_prob)}**")
    lines.append(f"* **Expected Goals Rate:** **{xg_rate*100:.1f}%** ({_rate_tier_label(xg_rate, min_strong_prob, min_moderate_ou_prob)}) | ဂိုးပေါင်းကြေး **{myanmar_bundle['goal_display']}** — {_fit_verdict_text(goal_fit['profit_prob'], goal_fit['expected_payout'])}")
    lines.append(f"* **Real Goal Line Filter ({goal_filter['status']}):** {goal_filter['reason']}")

    lines.append("")
    lines.append("၄။ **Lineup နှင့် Injury List သုံးသပ်ချက် (Live Football API):**")
    if live_fetched and team_news_summary.get("has_data"):
        h_inj, a_inj = team_news_summary.get("home_injuries") or [], team_news_summary.get("away_injuries") or []
        lines.append(f"* {home_name} Injuries ({len(h_inj)}): {', '.join(h_inj) or 'None'} | {away_name} Injuries ({len(a_inj)}): {', '.join(a_inj) or 'None'}")
    else:
        lines.append("* Live Football API ကို Fetch မလုပ်ရသေးပါ။")

    return "\n".join(lines)


# -----------------------------
# Streamlit UI
# -----------------------------


def _sync_comp_session_state(comp_code: str, profile: Dict[str, float]) -> None:
    st.session_state["active_comp_code"] = comp_code
    mapping = [
        ("atk", "attack_power", float),
        ("elo_exp", "elo_exp", float),
        ("shr", "calibration_shrink", float),
        ("bld", "market_blend", float),
        ("mod1x2", "min_moderate_1x2_prob", float),
        ("modou", "min_moderate_ou_prob", float),
        ("msp", "min_strong_prob", float),
        ("htac", "home_tac", float),
        ("atac", "away_tac", float),
        ("injh", "inj_pen_h", float),
        ("inja", "inj_pen_a", float),
        ("warm", "warmup_matches", int),
        ("cal", "calibration_holdout", int),
    ]
    for prefix, key, caster in mapping:
        val = caster(profile[key])
        st.session_state[f"{prefix}_{comp_code}"] = val
        st.session_state[f"slider_{prefix}_{comp_code}"] = val


def _render_signal_linefit_table(comp_code: str, breakdown: Dict[str, Dict[str, Dict[str, int]]]) -> None:
    st.markdown(f"#### 📋 {comp_code} Signal × Linefit (Skip / Moderate / Strong) ကြေးကိုက် မှန်ကန်မှု Table")
    lf_rows: List[List[str]] = []
    for sig in SIGNAL_ORDER:
        sig_map = breakdown.get(sig) or {}
        skip_b = sig_map.get("Skip") or {"hits": 0, "n": 0}
        mod_b = sig_map.get("Moderate") or {"hits": 0, "n": 0}
        str_b = sig_map.get("Strong") or {"hits": 0, "n": 0}
        lf_rows.append([
            sig,
            _fmt_linefit_cell(int(skip_b.get("hits", 0)), int(skip_b.get("n", 0))),
            _fmt_linefit_cell(int(mod_b.get("hits", 0)), int(mod_b.get("n", 0))),
            _fmt_linefit_cell(int(str_b.get("hits", 0)), int(str_b.get("n", 0))),
        ])
    render_html_table(
        ["Signal", "Linefit Skip (ကြေးကိုက်%)", "Linefit Moderate (ကြေးကိုက်%)", "Linefit Strong (ကြေးကိုက်%)"],
        lf_rows,
    )


def main() -> None:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=140)

    with st.sidebar:
        st.header("🔑 API Keys")
        fd_key = st.text_input("football-data.org API Key", value=safe_secret("FOOTBALL_DATA_API_KEY"), type="password")
        odds_key = st.text_input("The Odds API Key", value=safe_secret("ODDS_API_KEY"), type="password")
        lfa_key = st.text_input("Live Football API Key", value=safe_secret("LIVE_FOOTBALL_API_KEY"), type="password")

        st.header("🏆 Competition & Season")
        league_name = st.selectbox("League", list(LEAGUES.keys()), index=0)
        comp_code = LEAGUES[league_name]["football_data"]
        profile = get_league_profile(comp_code)

        season_year = st.selectbox("Season (Matchday 1+)", options=[2026, 2025], index=0, format_func=lambda y: f"{y}-{y + 1} Season (MD 1+)")
        days_ahead = st.slider("Upcoming window (days)", min_value=1, max_value=14, value=7)
        odds_regions = st.text_input("Odds regions", value="uk,eu,us")

        st.header("🌙 MMT Night-to-Morning & S1+SO")
        session_labels = [opt[0] for opt in SESSION_OPTIONS]
        session_map = {opt[0]: opt for opt in SESSION_OPTIONS}
        selected_session_label = st.selectbox("Session Window (Day N Night + Day N+1 Morning)", session_labels, index=0)
        _, session_start_wd, session_desc = session_map[selected_session_label]
        st.caption(session_desc)

        only_s1_so = st.checkbox("S1 + SO စုံပွဲများသာ ပြရန် (Strong 1 & Strong O)", value=False)
        require_line_fit_s1_so = st.checkbox("S1 + SO တွင် ကြေးကိုက်ပွဲများသာ (Real Line Profit ≥ 48%)", value=True)

        st.header("⚙️ Model & Calibration")
        auto_tune_enabled = st.checkbox("🤖 Auto-Tune from History", value=True)
        if st.session_state.get("active_comp_code") != comp_code:
            _sync_comp_session_state(comp_code, profile)

        attack_power = st.slider("Attacking power exponent", 0.40, 1.00, value=float(st.session_state.get(f"atk_{comp_code}", profile["attack_power"])), step=0.05, key=f"slider_atk_{comp_code}")
        elo_exp = st.slider("Elo strength exponent", 0.04, 0.35, value=float(st.session_state.get(f"elo_exp_{comp_code}", profile["elo_exp"])), step=0.02, key=f"slider_elo_exp_{comp_code}")
        calibration_shrink = st.slider("Probability calibration shrink", 0.0, 0.45, value=float(st.session_state.get(f"shr_{comp_code}", profile["calibration_shrink"])), step=0.02, key=f"slider_shr_{comp_code}")
        odds_blend = st.slider("Blend with no-vig market prob", 0.0, 0.80, value=float(st.session_state.get(f"bld_{comp_code}", profile["market_blend"])), step=0.05, key=f"slider_bld_{comp_code}")
        min_moderate_1x2_prob = st.slider("1×2 No-Bet / Moderate threshold", 0.45, 0.62, value=float(st.session_state.get(f"mod1x2_{comp_code}", profile["min_moderate_1x2_prob"])), step=0.01, key=f"slider_mod1x2_{comp_code}")
        min_moderate_ou_prob = st.slider("O/U No-Bet / Moderate threshold", 0.45, 0.62, value=float(st.session_state.get(f"modou_{comp_code}", profile["min_moderate_ou_prob"])), step=0.01, key=f"slider_modou_{comp_code}")
        min_strong_prob = st.slider("Strong pick min probability", 0.55, 0.75, value=float(st.session_state.get(f"msp_{comp_code}", profile["min_strong_prob"])), step=0.01, key=f"slider_msp_{comp_code}")
        home_tac = st.slider("Home tactical/motivation adj", -3.0, 3.0, value=float(st.session_state.get(f"htac_{comp_code}", profile["home_tac"])), step=0.5, key=f"slider_htac_{comp_code}")
        away_tac = st.slider("Away tactical/motivation adj", -3.0, 3.0, value=float(st.session_state.get(f"atac_{comp_code}", profile["away_tac"])), step=0.5, key=f"slider_atac_{comp_code}")
        inj_pen_h = st.slider("Extra home injury penalty", 0.0, 0.35, value=float(st.session_state.get(f"injh_{comp_code}", profile["inj_pen_h"])), step=0.02, key=f"slider_injh_{comp_code}")
        inj_pen_a = st.slider("Extra away injury penalty", 0.0, 0.35, value=float(st.session_state.get(f"inja_{comp_code}", profile["inj_pen_a"])), step=0.02, key=f"slider_inja_{comp_code}")

        st.header("📈 Season Backtest Warmup & Calibration")
        warmup_matches = st.slider("Initial warmup matches (from MD 1)", 5, 30, value=int(st.session_state.get(f"warm_{comp_code}", int(profile["warmup_matches"]))), step=5, key=f"slider_warm_{comp_code}")
        calibration_holdout = st.slider("Calibration holdout matches", 5, 60, value=int(st.session_state.get(f"cal_{comp_code}", int(profile["calibration_holdout"]))), step=5, key=f"slider_cal_{comp_code}")

        col_save, col_def = st.columns(2)
        with col_save:
            if st.button("💾 Save", key=f"btn_save_{comp_code}", use_container_width=True):
                save_all_league_settings(comp_code, {
                    "attack_power": float(attack_power), "elo_exp": float(elo_exp), "calibration_shrink": float(calibration_shrink),
                    "market_blend": float(odds_blend), "min_moderate_1x2_prob": float(min_moderate_1x2_prob),
                    "min_moderate_ou_prob": float(min_moderate_ou_prob), "min_strong_prob": float(min_strong_prob),
                    "home_tac": float(home_tac), "away_tac": float(away_tac), "inj_pen_h": float(inj_pen_h),
                    "inj_pen_a": float(inj_pen_a), "warmup_matches": float(warmup_matches), "calibration_holdout": float(calibration_holdout),
                })
                _sync_comp_session_state(comp_code, get_league_profile(comp_code))
                st.rerun()
        with col_def:
            if st.button("🔄 Default", key=f"btn_default_{comp_code}", use_container_width=True):
                reset_league_settings_to_default(comp_code)
                _sync_comp_session_state(comp_code, get_default_league_profile(comp_code))
                st.rerun()

    league_cfg = LEAGUES[league_name]
    sport_key, lfa_slug = league_cfg["odds"], league_cfg["lfa_league"]
    home_elo_adv = float(profile["home_elo_advantage"])

    d_from, d_to, win_start, win_end = fixture_window(days_ahead)
    fixtures_raw, fix_err = fetch_fixtures(comp_code, fd_key, d_from, d_to)
    finished_raw, fin_err = fetch_finished_matches(comp_code, fd_key, season_year=season_year)
    fetch_standings(comp_code, fd_key)

    if fix_err:
        st.error(f"Fixtures error: {fix_err}")
    if fin_err:
        st.warning(f"Finished matches warning: {fin_err}")

    upcoming = upcoming_only(fixtures_raw, win_start, win_end)
    if not upcoming:
        st.info("Selected window တွင် SCHEDULED / TIMED ပွဲစဉ်များ မတွေ့ရှိပါ။")
        return

    backtest = run_auto_backtest(
        finished_raw, attack_power=attack_power, warmup_matches=warmup_matches, calibration_holdout=calibration_holdout,
        min_moderate_1x2_prob=min_moderate_1x2_prob, min_moderate_ou_prob=min_moderate_ou_prob, min_strong_prob=min_strong_prob,
        calibration_shrink=calibration_shrink, home_elo_advantage=home_elo_adv, elo_exp=elo_exp, auto_tune=auto_tune_enabled,
    )
    signal_stats = backtest.get("signal_stats") or {}
    signal_linefit_breakdown = backtest.get("signal_linefit_breakdown") or _init_linefit_breakdown()

    optimized = backtest.get("optimization", {})
    attack_power = float(optimized.get("attack_power", attack_power))
    elo_exp = float(optimized.get("elo_exp", elo_exp))
    home_elo_adv = float(optimized.get("home_elo_advantage", home_elo_adv))
    calibration_shrink = float(optimized.get("calibration_shrink", calibration_shrink))
    dixon_coles_rho = float(optimized.get("dixon_coles_rho", DIXON_COLES_RHO))
    active_mod_1x2 = float(optimized.get("tuned_1x2_prob", min_moderate_1x2_prob)) if auto_tune_enabled else min_moderate_1x2_prob
    active_mod_ou = float(optimized.get("tuned_ou_prob", min_moderate_ou_prob)) if auto_tune_enabled else min_moderate_ou_prob

    ratings_data = build_ratings_and_xg_stats(finished_raw, attack_power=attack_power, home_elo_advantage=home_elo_adv)

    session_candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    s1_so_candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for m in upcoming:
        if not matches_night_to_morning_session(m.get("utcDate"), session_start_wd):
            continue
        h_n, a_n = m.get("homeTeam", {}).get("name", "Home"), m.get("awayTeam", {}).get("name", "Away")
        pre_pred = predict_match(h_n, a_n, parse_datetime(m.get("utcDate")), ratings_data, home_tactical_adj=home_tac, away_tactical_adj=away_tac, injury_penalty_home=inj_pen_h, injury_penalty_away=inj_pen_a, calibration_shrink=calibration_shrink, elo_exp=elo_exp, dixon_coles_rho=dixon_coles_rho, calibrator=backtest.get("calibrator"))
        p_pre = pre_pred["probabilities"]
        is_s1_m = (p_pre["home_win"] >= p_pre["draw"]) and (p_pre["home_win"] >= p_pre["away_win"]) and (p_pre["home_win"] >= min_strong_prob)
        is_so_m = p_pre["over25"] >= min_strong_prob
        line_fit_ok_m = (pre_pred["est_body_fit"]["profit_prob"] >= 0.48) and (pre_pred["est_goal_fit"]["profit_prob"] >= 0.48)
        pre_pred.update({"is_s1": is_s1_m, "is_so": is_so_m, "is_s1_and_so": is_s1_m and is_so_m, "is_line_fit_s1_so": is_s1_m and is_so_m and line_fit_ok_m})
        session_candidates.append((m, pre_pred))
        if pre_pred["is_line_fit_s1_so"] if require_line_fit_s1_so else pre_pred["is_s1_and_so"]:
            s1_so_candidates.append((m, pre_pred))

    active_pairs = s1_so_candidates if only_s1_so else session_candidates
    if not active_pairs:
        st.info("ရွေးချယ်ထားသော Filter အတွင်း ပွဲစဉ်များ မတွေ့ရှိပါ။")
        return

    fixture_labels, fixture_map = [], {}
    for m, pr in active_pairs:
        h_n, a_n = m.get("homeTeam", {}).get("name", "Home"), m.get("awayTeam", {}).get("name", "Away")
        sigs = detect_match_signals(pr["probabilities"], min_strong_prob, active_mod_1x2, active_mod_ou)
        sig_txt = ""
        if sigs:
            sig_txt = " | " + " , ".join(f"{s} [{format_signal_badge(signal_stats, s)}]" for s in sigs)
        lbl = f"{h_n} vs {a_n} ({local_datetime(m.get('utcDate'))}){sig_txt}"
        fixture_labels.append(lbl)
        fixture_map[lbl] = m

    selected_label = st.selectbox("Select Match", fixture_labels)
    match = fixture_map[selected_label]
    home_name, away_name = match.get("homeTeam", {}).get("name", "Home"), match.get("awayTeam", {}).get("name", "Away")
    kickoff_dt = parse_datetime(match.get("utcDate"))
    utc_date_str = kickoff_dt.strftime("%Y-%m-%d") if kickoff_dt else utc_now().date().isoformat()
    local_date_str = kickoff_dt.astimezone(LOCAL_TZ).strftime("%Y-%m-%d") if kickoff_dt else utc_date_str

    odds_state_key = f"odds_fetched_{comp_code}"
    live_state_key = f"live_fetched_{comp_code}_{normalize_team(home_name)}_{normalize_team(away_name)}_{utc_date_str}"
    st.session_state.setdefault(odds_state_key, False)
    st.session_state.setdefault(live_state_key, False)

    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    with col_btn1:
        if st.button("💹 Fetch Odds API", use_container_width=True):
            st.session_state[odds_state_key] = True
    with col_btn2:
        if st.button("🩺 Fetch Live Football API", use_container_width=True):
            st.session_state[live_state_key] = True
    with col_btn3:
        st.caption(f"Kickoff: **{local_datetime(match.get('utcDate'))}** | Season {season_year}-{season_year+1}: **{len(finished_raw)}** finished")

    odds_parsed = {"h2h_best": {}, "h2h_market_probability": {}, "totals25_best": {}, "totals25_market_probability": {}, "spread_samples": [], "total_samples": [], "bookmakers": 0, "last_update": None}
    odds_fetched = bool(st.session_state.get(odds_state_key))
    if odds_fetched:
        odds_events, odds_err, _ = fetch_global_odds(sport_key, odds_key, odds_regions)
        if not odds_err:
            odds_parsed = parse_global_odds(match_odds_event(home_name, away_name, odds_events), home_name, away_name)

    live_fetched = bool(st.session_state.get(live_state_key))
    team_news_raw = {"injuries": [], "lineups": [], "statistics": [], "errors": []}
    team_news_summary = {"has_data": False, "auto_inj_pen_h": 0.0, "auto_inj_pen_a": 0.0}
    if live_fetched:
        team_news_raw = fetch_live_football_team_news(lfa_key, lfa_slug, utc_date_str, local_date_str, home_name, away_name)
        team_news_summary = summarize_team_news(team_news_raw, home_name, away_name)

    model = predict_match(
        home_name, away_name, kickoff_dt, ratings_data,
        home_tactical_adj=home_tac, away_tactical_adj=away_tac,
        odds_blend_weight=odds_blend, odds_parsed=odds_parsed if odds_fetched else None,
        injury_penalty_home=clamp(inj_pen_h + (team_news_summary.get("auto_inj_pen_h") or 0.0), 0.0, 0.35),
        injury_penalty_away=clamp(inj_pen_a + (team_news_summary.get("auto_inj_pen_a") or 0.0), 0.0, 0.35),
        calibration_shrink=calibration_shrink, elo_exp=elo_exp, dixon_coles_rho=dixon_coles_rho, calibrator=backtest.get("calibrator"),
    )
    myanmar_bundle = resolve_myanmar_odds_bundle(odds_parsed, model, home_name, away_name, odds_fetched, min_strong_prob)
    value_bets = build_value_bets(model, odds_parsed) if odds_fetched else []
    p = model["probabilities"]

    # Instant Signal Backtest & ကြေးကိုက်% Card Strip
    active_signals = detect_match_signals(p, min_strong_prob, active_mod_1x2, active_mod_ou)
    st.subheader(f"⚡ {comp_code} Signal Backtest & ကြေးကိုက်% (တစ်ချက်တည်း)")
    if active_signals:
        cols = st.columns(len(active_signals))
        for col, sig in zip(cols, active_signals):
            row = signal_stats.get(sig) or {}
            win_txt = f"{row['win_pct']:.1f}%" if row.get("win_pct") is not None else "—"
            lf_txt = f"ကြေးကိုက် {row['lf_pct']:.1f}% ({row['lf_hits']}/{row['lf_n']})" if row.get("lf_n", 0) > 0 else "ကြေးကိုက် —"
            col.metric(label=f"{comp_code} • {sig}", value=win_txt, delta=lf_txt)
    else:
        st.caption("ဤပွဲတွင် Strong / Moderate (1/2/O/U) signal မကျသေးပါ။")

    with st.expander(f"📊 {comp_code} All Signals Backtest & ကြေးကိုက်% Quick Table", expanded=False):
        quick_rows = []
        for k in SIGNAL_ORDER:
            r = signal_stats.get(k) or {}
            win_s = f"{r['win_pct']:.1f}% ({r['hits']}/{r['n']})" if r.get("n", 0) > 0 else "— (0/0)"
            lf_s = f"{r['lf_pct']:.1f}% ({r['lf_hits']}/{r['lf_n']})" if r.get("lf_n", 0) > 0 else "— (0/0)"
            quick_rows.append([k, win_s, lf_s])
        render_html_table(["Signal", "Backtest Win %", "ကြေးကိုက် % (Linefit)"], quick_rows)

    # Dedicated Signal × Linefit (Skip / Moderate / Strong) Table
    _render_signal_linefit_table(comp_code, signal_linefit_breakdown)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"{home_name} Win", f"{p['home_win']*100:.1f}%", f"2+ Margin: {p['home_win_by_2plus']*100:.1f}%")
    m2.metric("Draw", f"{p['draw']*100:.1f}%", f"Tight: {model['tight_score_prob']*100:.0f}%")
    m3.metric(f"{away_name} Win", f"{p['away_win']*100:.1f}%", f"2+ Margin: {p['away_win_by_2plus']*100:.1f}%")
    m4.metric("Over 2.5 Goals", f"{p['over25']*100:.1f}%", f"xG {model['expected_total_goals']:.2f}")
    m5.metric("Under 2.5 Goals", f"{p['under25']*100:.1f}%", f"Exp GD {model['expected_gd']:+.2f}")

    body_fit, body_filter = myanmar_bundle["body_fit"], myanmar_bundle["body_filter"]
    goal_fit, goal_filter = myanmar_bundle["goal_fit"], myanmar_bundle["goal_filter"]
    ou_side_label = "Over (ဂိုးပေါ်)" if myanmar_bundle["ou_side"] == "over" else "Under (ဂိုးအောက်)"
    render_html_table(
        ["ဈေးကွက်", "မြန်မာကြေး", "ရင်းမြစ်", "ကြေးကိုက်နိုင်ခြေ", "Line Filter"],
        [
            ["ဘော်ဒီကြေး", myanmar_bundle["body_display"], myanmar_bundle["body_source"], f"အမြတ် {body_fit['profit_prob']*100:.1f}% (Exp {body_fit['expected_payout']:+.1f}%)", body_filter["status"]],
            [f"ဂိုးပေါင်း ({ou_side_label})", myanmar_bundle["goal_display"], myanmar_bundle["goal_source"], f"အမြတ် {goal_fit['profit_prob']*100:.1f}% (Exp {goal_fit['expected_payout']:+.1f}%)", goal_filter["status"]],
        ],
    )

    render_colored_markdown(build_detailed_burmese_analysis(home_name, away_name, model, odds_parsed, value_bets, myanmar_bundle, team_news_summary, odds_fetched, live_fetched, active_mod_1x2, active_mod_ou, min_strong_prob))

    st.divider()
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("🎯 Value Bet Finder")
        if odds_fetched and value_bets:
            df_vb = pd.DataFrame(value_bets).drop(columns=["key"])
            for col in ("Model probability", "No-vig market probability", "Edge", "Expected value"):
                df_vb[col] = df_vb[col].apply(lambda v: f"{v*100:+.1f}%" if pd.notna(v) else "—")
            df_vb["Best odds"] = df_vb["Best odds"].apply(lambda v: f"{v:.2f}")
            st.dataframe(df_vb, use_container_width=True, hide_index=True)
        else:
            st.info("Value Bet table ကြည့်ရန် **Fetch Odds API** ကို နှိပ်ပါ။")

        st.subheader("🔢 Top Exact Scores")
        st.dataframe(pd.DataFrame([{"Score": sc, "Probability": f"{pr*100:.1f}%"} for sc, pr in model["top_scores"]]), use_container_width=True, hide_index=True)

    with c_right:
        st.subheader("🩺 Lineups & Injury List")
        if live_fetched and team_news_summary.get("has_data"):
            st.markdown(f"**{home_name} Injuries:** {', '.join(team_news_summary['home_injuries']) or 'None'}")
            st.markdown(f"**{away_name} Injuries:** {', '.join(team_news_summary['away_injuries']) or 'None'}")
        else:
            st.info("Lineup နှင့် Injury စာရင်း ကြည့်ရန် **Fetch Live Football API** ကို နှိပ်ပါ။")

    st.divider()
    st.subheader(f"📈 LEAGUE PERFORMANCE ANALYTICS ({season_year}-{season_year+1} Season MD 1+)")
    if backtest.get("evaluated", 0) > 0:
        ana = backtest["analytics"]
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown("**1×2 Accuracy Analysis**")
            render_html_table(["Metric", "Result"], [[k, v] for k, v in ana["1x2"].items()])
        with a2:
            st.markdown("**O/U Accuracy Analysis**")
            render_html_table(["Metric", "Result"], [[k, v] for k, v in ana["ou"].items()])
        with a3:
            st.markdown("**Model Quality**")
            render_html_table(["Metric", "Result"], [[k, v] for k, v in ana["quality"].items()])

        _render_signal_linefit_table(comp_code, signal_linefit_breakdown)

        if backtest.get("drift"):
            drift_df = pd.DataFrame(backtest["drift"])
            st.line_chart(drift_df.set_index("Period")[["1X2", "O/U"]])

        # Rolling 50 / 20 Accuracy Table + Limit Adjustment Advisor (right below 1X2 & O/U graph)
        rs = backtest.get("rolling_summary") or {}
        if rs.get("1x2") and rs.get("ou"):
            st.markdown("#### 🧭 Rolling Accuracy (Last 50 / Last 20) & Limit Adjustment Advisor")
            r_1x2 = rs["1x2"]
            r_ou = rs["ou"]
            adv_1x2 = r_1x2["advice"]
            adv_ou = r_ou["advice"]
            render_html_table(
                ["Market", "Historical (Overall)", "Last 50", "Last 20", "Recommended Limit Action"],
                [
                    ["1×2", r_1x2["overall_txt"], r_1x2["last50_txt"], r_1x2["last20_txt"], f"{adv_1x2['status']} — {adv_1x2['action']}"],
                    ["O/U", r_ou["overall_txt"], r_ou["last50_txt"], r_ou["last20_txt"], f"{adv_ou['status']} — {adv_ou['action']}"],
                ],
            )
            render_colored_markdown(
                "\n".join([
                    f"* **1×2 အကြံပြုချက်:** {adv_1x2['reason']}",
                    f"* **O/U အကြံပြုချက်:** {adv_ou['reason']}",
                    "* **မှတ်ချက်:** Last 50 ကို အဓိက Form အဖြစ် သတ်မှတ်ပြီး Last 20 ကို Early Warning အနေနဲ့ ကြည့်ထားပါသည်။",
                ])
            )

        if backtest["rows"]:
            bt_cols = list(backtest["rows"][0].keys())
            render_html_table(bt_cols, [[str(r.get(col, "")) for col in bt_cols] for r in backtest["rows"]])
    else:
        st.info(f"Backtest ပွဲအရေအတွက် မလုံလောက်သေးပါ (လက်ရှိ {len(finished_raw)} ပွဲ)။")


if __name__ == "__main__":
    main()
