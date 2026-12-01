
"""
FronEdge Metrics — Comparison App

Runs the original app.py with an additional
Daily Slate 2.0 page.

Original app.py remains unchanged.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ORIGINAL_APP = BASE_DIR / "app.py"

if not ORIGINAL_APP.exists():
    raise FileNotFoundError(
        "app.py must be in the same folder as app2.py."
    )

# Read the original application.
source = ORIGINAL_APP.read_text(encoding="utf-8")

import os

SEASON = os.environ.get("FRONEDGE_SEASON", "2026-27")

if SEASON == "2026-27":
    replacements = {
        'predictions_path = DATA_DIR / "model_predictions.csv"':
            'predictions_path = DATA_DIR / "2026_27_candidate" / "model_predictions.csv"',
        'team_stats_path = DATA_DIR / "team_stats_current.csv"':
            'team_stats_path = DATA_DIR / "2026_27_candidate" / "team_stats_current.csv"',

        'team_rankings_path = DATA_DIR / "team_rankings.csv"':
            'team_rankings_path = DATA_DIR / "2026_27_candidate" / "team_rankings.csv"',

        'metadata_path = DATA_DIR / "model_metadata.json"':
            'metadata_path = DATA_DIR / "2026_27_candidate" / "model_metadata.json"',
    }

    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError(
                f"Could not safely locate: {old}"
            )

        source = source.replace(old, new, 1)

# Add Daily Slate 2.0 to the existing sidebar navigation.
navigation_entry = '            "Daily Slate 2.0",\n'

if '"Daily Slate 2.0"' not in source:
    old_entry = '            "Daily Slate",\n'

    if old_entry not in source:
        raise RuntimeError(
            "Could not locate Daily Slate in the navigation."
        )

    source = source.replace(
        old_entry,
        old_entry + navigation_entry,
        1,
    )

# Remove any previous standalone original-slate import
# if it was added to app.py during earlier experiments.
source = source.replace(
    """    from daily_slate_o import render_original_daily_slate

    render_original_daily_slate(
        team_stats_df=team_stats_df,
        simulate_matchup=simulate_matchup,
        get_team_logo=get_team_logo,
    )
""",
    "",
)

# Add the new page without touching the original Daily Slate.
if 'elif page == "Daily Slate 2.0":' not in source:
    new_page = '''
elif page == "Daily Slate 2.0":
    from daily_slate_fun import render_fun_daily_slate

    render_fun_daily_slate(
        team_stats_df=team_stats_df,
        simulate_matchup=simulate_matchup,
        get_team_logo=get_team_logo,
    )

'''

    teams_marker = 'elif page == "Teams":'

    if teams_marker not in source:
        raise RuntimeError(
            "Could not locate the Teams page."
        )

    source = source.replace(
        teams_marker,
        new_page + teams_marker,
        1,
    )


# Use the redesigned Daily Slate as the public version.
import re

source = source.replace(
    '            "Daily Slate 2.0",\n',
    "",
)

source, count = re.subn(
    r'^elif page == "Daily Slate":\s*\n.*?(?=^elif page == )',
    "",
    source,
    count=1,
    flags=re.MULTILINE | re.DOTALL,
)

if count != 1:
    raise RuntimeError("Could not locate original Daily Slate.")

source = source.replace(
    'elif page == "Daily Slate 2.0":',
    'elif page == "Daily Slate":',
    1,
)


# LIVE MODEL ACCURACY DASHBOARD
if SEASON == "2026-27":

    accuracy_marker = '    st.title("Model Accuracy Dashboard")'

    live_accuracy = """
    st.title("Model Accuracy Dashboard")

    st.subheader("2026–27 Live Model Performance")
    st.caption(
        "Based exclusively on verified predictions "
        "saved before tipoff."
    )

    live = predictions_df.copy()

    required = {
        "game_id",
        "game_date",
        "pregame_verified",
        "prediction_timestamp_utc",
        "tipoff_utc",
        "model_score1",
        "model_score2",
        "actual_score1",
        "actual_score2",
    }

    if live.empty:
        st.info("No live predictions available.")

    elif not required.issubset(live.columns):
        st.warning("Live prediction data is missing required fields.")

    else:
        live["prediction_timestamp_utc"] = pd.to_datetime(
            live["prediction_timestamp_utc"],
            errors="coerce",
            utc=True,
        )

        live["tipoff_utc"] = pd.to_datetime(
            live["tipoff_utc"],
            errors="coerce",
            utc=True,
        )

        verified = (
            live["pregame_verified"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        )

        live = live.loc[
            verified
            & (
                live["prediction_timestamp_utc"]
                < live["tipoff_utc"]
            )
            & live["game_id"].notna()
        ].copy()

        duplicate_count = live["game_id"].duplicated().sum()

        # Preserve the earliest verified prediction per game.
        live = live.sort_values(
            "prediction_timestamp_utc"
        ).drop_duplicates(
            subset="game_id",
            keep="first",
        )

        score_columns = [
            "model_score1",
            "model_score2",
            "actual_score1",
            "actual_score2",
        ]

        for col in score_columns:
            live[col] = pd.to_numeric(
                live[col],
                errors="coerce",
            )

        completed = live.dropna(
            subset=score_columns
        ).copy()

        completed = completed.loc[
            completed["actual_score1"]
            != completed["actual_score2"]
        ].copy()

        t1, t2, t3 = st.columns(3)

        t1.metric(
            "Saved Pregame Predictions",
            f"{len(live):,}",
        )

        t2.metric(
            "Completed Predictions",
            f"{len(completed):,}",
        )

        t3.metric(
            "Awaiting Results / Validation",
            f"{len(live) - len(completed):,}",
        )

        if duplicate_count:
            st.caption(
                f"{duplicate_count} duplicate prediction "
                "records excluded from live metrics."
            )

        if not completed.empty:

            completed["pred_margin"] = (
                completed["model_score1"]
                - completed["model_score2"]
            )

            completed["actual_margin"] = (
                completed["actual_score1"]
                - completed["actual_score2"]
            )

            completed["pred_total"] = (
                completed["model_score1"]
                + completed["model_score2"]
            )

            completed["actual_total"] = (
                completed["actual_score1"]
                + completed["actual_score2"]
            )

            completed["winner_correct"] = (
                completed["pred_margin"]
                * completed["actual_margin"]
            ) > 0

            completed["margin_bias"] = (
                completed["pred_margin"]
                - completed["actual_margin"]
            )

            completed["total_bias"] = (
                completed["pred_total"]
                - completed["actual_total"]
            )

            completed["margin_error"] = (
                completed["margin_bias"].abs()
            )

            completed["total_error"] = (
                completed["total_bias"].abs()
            )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Winner Accuracy",
                f"{completed['winner_correct'].mean():.1%}",
            )

            m2.metric(
                "Avg Spread Error",
                f"{completed['margin_error'].mean():.2f}",
            )

            m3.metric(
                "Avg Total Error",
                f"{completed['total_error'].mean():.2f}",
            )

            b1, b2 = st.columns(2)

            b1.metric(
                "Margin Bias",
                f"{completed['margin_bias'].mean():+.2f}",
            )

            b2.metric(
                "Total Bias",
                f"{completed['total_bias'].mean():+.2f}",
            )

            st.caption(
                "Latest completed prediction: "
                f"{completed['game_date'].max()}"
            )


            st.markdown("### Detailed Prediction Accuracy")

            d1, d2, d3 = st.columns(3)

            d1.metric(
                "Median Spread Error",
                f"{completed['margin_error'].median():.2f}",
            )

            d2.metric(
                "Median Total Error",
                f"{completed['total_error'].median():.2f}",
            )

            team_score_mae = (
                (completed["model_score1"] -
                 completed["actual_score1"]).abs()
                +
                (completed["model_score2"] -
                 completed["actual_score2"]).abs()
            ).mean() / 2

            d3.metric(
                "Team Score MAE",
                f"{team_score_mae:.2f}",
            )

            left, right = st.columns(2)

            with left:
                st.markdown("#### Spread Error Distribution")

                spread_accuracy = pd.DataFrame({
                    "Within Points": [3, 5, 7, 10, 15],
                    "Percentage": [
                        (completed["margin_error"] <= x).mean() * 100
                        for x in [3, 5, 7, 10, 15]
                    ],
                })

                st.bar_chart(
                    spread_accuracy.set_index("Within Points")
                )

            with right:
                st.markdown("#### Total Error Distribution")

                total_accuracy = pd.DataFrame({
                    "Within Points": [5, 10, 15, 20, 25],
                    "Percentage": [
                        (completed["total_error"] <= x).mean() * 100
                        for x in [5, 10, 15, 20, 25]
                    ],
                })

                st.bar_chart(
                    total_accuracy.set_index("Within Points")
                )

            if "model_win_prob1" in completed.columns:
                probabilities = pd.to_numeric(
                    completed["model_win_prob1"],
                    errors="coerce",
                )

                valid_prob = probabilities.between(0, 1)

                if valid_prob.any():
                    outcomes = (
                        completed["actual_margin"] > 0
                    ).astype(int)

                    brier = (
                        probabilities[valid_prob]
                        - outcomes[valid_prob]
                    ).pow(2).mean()

                    st.metric(
                        "Brier Score",
                        f"{brier:.4f}",
                        help="Lower is better. Measures win probability accuracy.",
                    )

            st.markdown("### Daily Model Performance")

            daily = (
                completed.groupby("game_date")
                .agg(
                    Games=("game_id", "size"),
                    Winner_Accuracy=("winner_correct", "mean"),
                    Margin_MAE=("margin_error", "mean"),
                    Total_MAE=("total_error", "mean"),
                )
                .sort_index()
            )

            daily["Winner Accuracy (%)"] = (
                daily["Winner_Accuracy"] * 100
            )

            st.line_chart(
                daily[["Winner Accuracy (%)"]]
            )

            st.line_chart(
                daily[["Margin_MAE", "Total_MAE"]]
            )

            display_daily = daily.drop(
                columns=["Winner_Accuracy"]
            ).round(2)

            st.dataframe(
                display_daily.sort_index(ascending=False),
                use_container_width=True,
            )

            with st.expander("View Live Prediction Results"):
                columns = [
                    "game_date",
                    "team1",
                    "team2",
                    "site",
                    "model_score1",
                    "model_score2",
                    "actual_score1",
                    "actual_score2",
                    "winner_correct",
                    "margin_error",
                    "total_error",
                ]

                st.dataframe(
                    completed[
                        [c for c in columns if c in completed.columns]
                    ].sort_values(
                        "game_date",
                        ascending=False,
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        else:
            st.info("No verified completed predictions yet.")

    st.divider()
    st.header("Historical Backtest Performance")
"""

    if source.count(accuracy_marker) != 1:
        raise RuntimeError("Could not locate Model Accuracy page.")

    source = source.replace(
        accuracy_marker,
        live_accuracy,
        1,
    )


# Refresh production data caches.
for loader in ("load_csv", "load_json"):
    old = "@st.cache_data\ndef " + loader + "(path):"
    new = "@st.cache_data(ttl=300)\ndef " + loader + "(path):"

    if source.count(old) != 1:
        raise RuntimeError(
            f"Could not locate cached loader: {loader}"
        )

    source = source.replace(old, new, 1)

# Execute the complete application in this Streamlit session.
exec(
    compile(source, str(ORIGINAL_APP), "exec"),
    {
        "__name__": "__main__",
        "__file__": str(ORIGINAL_APP),
    },
)
