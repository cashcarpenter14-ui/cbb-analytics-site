
import pandas as pd
import requests
from datetime import date

ESPN_URL = (
    "https://site.api.espn.com/apis/site/v2/"
    "sports/basketball/mens-college-basketball/scoreboard"
)


def get_daily_schedule(selected_date=None):
    if selected_date is None:
        selected_date = date.today()

    date_str = selected_date.strftime("%Y%m%d")

    response = requests.get(
        ESPN_URL,
        params={
            "dates": date_str,
            "groups": "50",
            "limit": "500",
        },
        timeout=30,
    )
    response.raise_for_status()

    events = response.json().get("events", [])
    games = []

    for event in events:
        competitions = event.get("competitions", [])

        if not competitions:
            continue

        competition = competitions[0]
        competitors = competition.get("competitors", [])

        home = next(
            (t for t in competitors
             if t.get("homeAway") == "home"),
            None,
        )
        away = next(
            (t for t in competitors
             if t.get("homeAway") == "away"),
            None,
        )

        if home is None or away is None:
            continue

        status = event.get("status", {}).get("type", {})

        games.append({
            "game_id": str(event.get("id")),
            "date": event.get("date"),
            "away_team": away.get("team", {}).get(
                "displayName", ""
            ),
            "home_team": home.get("team", {}).get(
                "displayName", ""
            ),
            "away_score": away.get("score"),
            "home_score": home.get("score"),
            "status": status.get("name", ""),
            "status_detail": status.get(
                "shortDetail", ""
            ),
            "neutral_site": competition.get(
                "neutralSite", False
            ),
        })

    df = pd.DataFrame(games)

    if not df.empty:
        df["date"] = pd.to_datetime(
            df["date"], utc=True
        )
        df = df.sort_values("date")
        df = df.drop_duplicates(subset=["game_id"])

    return df
