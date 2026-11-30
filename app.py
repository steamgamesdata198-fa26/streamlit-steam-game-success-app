
"""
Steam Game Suggester - Streamlit app

Describe a game (name optional) with tags, a description, and a price
range to discover 10 similar Steam games.
"""

import ast
import re
import json
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# =====================================================
# 1. CONFIGURATION
# =====================================================

from pathlib import Path

COL_ID = "AppID"
COL_NAME = "Name_x"
COL_TAGS = "tags"
COL_DESC = "short_description"
COL_PRICE = "price_usd"
COL_EMB = "description embeddings"
COL_OWNERS = "Estimated owners"

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_DATA_PATH = BASE_DIR / "data" / "merged.csv"
MODEL_PARAMS_PATH = BASE_DIR / "data" / "model_params.json"

st.set_page_config(
    page_title="Steam Game Suggester",
    page_icon="🎮",
    layout="wide"
)


# =====================================================
# 2. DATA LOADING AND CLEANING
# =====================================================

def parse_tags(value) -> list[str]:
    """
    Handles:
    'Action, Adventure, RPG'
    ['Action', 'Adventure', 'RPG']
    {'Action': 12, 'Adventure': 5}
    """

    if isinstance(value, dict):
        return [
            str(t).strip()
            for t in value.keys()
            if str(t).strip()
        ]

    if isinstance(value, (list, tuple, set)):
        return [
            str(t).strip()
            for t in value
            if str(t).strip()
        ]

    if pd.isna(value):
        return []

    s = str(value).strip()

    if s.startswith(("{", "[")):
        try:
            parsed = ast.literal_eval(s)

            items = (
                parsed.keys()
                if isinstance(parsed, dict)
                else parsed
            )

            return [
                str(t).strip()
                for t in items
                if str(t).strip()
            ]

        except (ValueError, SyntaxError):
            pass

    return [
        t.strip()
        for t in re.split(r"[,;|]", s)
        if t.strip()
    ]


@st.cache_data(show_spinner="Cleaning data...")
def clean(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # Accommodate the column name used in Leila's model
    if COL_NAME not in df.columns and "name" in df.columns:
        df[COL_NAME] = df["name"]

    missing = [
        c for c in [
            COL_NAME, COL_TAGS, COL_DESC, COL_PRICE
        ]
        if c not in df.columns
    ]

    if missing:
        raise KeyError(f"Missing columns: {missing}")

    if COL_ID not in df.columns:
        df[COL_ID] = np.arange(len(df))

    df[COL_NAME] = df[COL_NAME].fillna("").astype(str)

    df[COL_DESC] = df[COL_DESC].fillna("").astype(str)

    df[COL_PRICE] = pd.to_numeric(
        df[COL_PRICE],
        errors="coerce"
    ).fillna(0.0).clip(lower=0)

    df["tag_list"] = df[COL_TAGS].apply(parse_tags)

    df["tag_text"] = df["tag_list"].apply(
        lambda tags: "|".join(t.lower() for t in tags)
    )

    df = df[df[COL_NAME].str.strip() != ""]

    df = df.drop_duplicates(
        subset=COL_NAME
    ).reset_index(drop=True)

    keep = [
        COL_ID,
        COL_NAME,
        COL_TAGS,
        COL_DESC,
        COL_PRICE,
        "tag_list",
        "tag_text"
    ]

    keep += [
        c for c in (COL_EMB, COL_OWNERS)
        if c in df.columns
    ]

    return df[keep]


def parse_embeddings(series: pd.Series):
    """
    Converts saved embedding strings into a normalized
    matrix of shape (n_games, embedding_dimension).
    """

    try:
        E = np.vstack([
            np.array(
                str(v).strip().strip("[]")
                .replace(",", " ").split(),
                dtype=float
            )
            for v in series
        ])

    except (ValueError, TypeError):
        return None

    if not np.isfinite(E).all():
        return None

    norms = np.linalg.norm(E, axis=1, keepdims=True)

    return E / np.where(norms == 0, 1, norms)


@st.cache_data(show_spinner="Loading Steam games...")
def load_data():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    return clean(df)


@st.cache_data
def load_model_params():
    with open(MODEL_PARAMS_PATH, "r") as f:
        return json.load(f)


# =====================================================
# 3. PREPARE THE RECOMMENDATION MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading MiniLM model...")
def load_sentence_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Preparing game features...")
def prepare_features(df):

    # ---------- Tags ----------

    tag_lists = [
        [t.lower() for t in tags]
        for tags in df["tag_list"]
    ]

    tag_encoder = MultiLabelBinarizer(
        sparse_output=True
    )

    tag_matrix = tag_encoder.fit_transform(tag_lists)


    # ---------- Name ----------

    name_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4)
    )

    name_matrix = name_vectorizer.fit_transform(
        df[COL_NAME]
    )


    # ---------- Description ----------

    sentence_model = load_sentence_model()

    desc_matrix = None

    if COL_EMB in df.columns:
        desc_matrix = parse_embeddings(df[COL_EMB])

    # Generate embeddings if saved embeddings are missing
    # or could not be parsed.

    if (
        desc_matrix is None
        or desc_matrix.shape[1]
        != sentence_model.get_sentence_embedding_dimension()
    ):
        desc_matrix = sentence_model.encode(
            df[COL_DESC].tolist(),
            normalize_embeddings=True,
            show_progress_bar=False
        )


    # ---------- Price ----------

    raw_price = df[COL_PRICE].to_numpy()

    log_price = np.log1p(raw_price)


    return {
        "tag_encoder": tag_encoder,
        "tag_matrix": tag_matrix,
        "name_vectorizer": name_vectorizer,
        "name_matrix": name_matrix,
        "desc_matrix": desc_matrix,
        "log_price": log_price
    }


# =====================================================
# 4. RECOMMENDATION FUNCTION
# =====================================================

def recommend_games(
    game_name,
    price_range,
    game_description,
    game_tags,
    df,
    features,
    params,
    k=10
):
    """
    game_name is optional (users may not have played a game yet).
    price_range is a [min, max) tuple in USD; only games inside it
    are recommended, so price is used as a filter, not a score.
    """

    game_name = (game_name or "").strip()
    min_price, max_price = price_range

    # ---------- Tag similarity ----------

    user_tags = [
        t.lower()
        for t in parse_tags(game_tags)
    ]

    # Only use tags that exist in the dataset's vocabulary
    known_tags = set(features["tag_encoder"].classes_)

    user_tags = [
        t for t in user_tags
        if t in known_tags
    ]

    user_tag_vector = features["tag_encoder"].transform(
        [user_tags]
    )

    tag_scores = cosine_similarity(
        user_tag_vector,
        features["tag_matrix"]
    ).flatten()


    # ---------- Name similarity ----------

    user_name_vector = features["name_vectorizer"].transform(
        [game_name]
    )

    name_scores = cosine_similarity(
        user_name_vector,
        features["name_matrix"]
    ).flatten()


    # ---------- Description similarity ----------

    sentence_model = load_sentence_model()

    user_desc_vector = sentence_model.encode(
        [game_description],
        normalize_embeddings=True
    )

    desc_scores = cosine_similarity(
        user_desc_vector,
        features["desc_matrix"]
    ).flatten()


    # ---------- Combine similarities ----------
    # Price is handled by the range filter below. Name is only
    # scored when the user entered one.

    S = {
        "Tags": tag_scores,
        "Desc": desc_scores,
    }

    if game_name:
        S["Name"] = name_scores


    # ---------- Standardize similarities ----------

    # Use the same means and standard deviations
    # from Leila's original model.

    Z = {}

    for feature in S:

        mean = params["means"][feature]

        std = max(
            params["stds"][feature],
            1e-8
        )

        Z[feature] = (S[feature] - mean) / std


    # ---------- Weighted hybrid ----------

    weights = params["weights"]

    final_scores = sum(
        weights[feature] * Z[feature]
        for feature in Z
    )


    # ---------- Create recommendation table ----------

    results = df.copy()

    results["similarity_score"] = final_scores

    results["tag_similarity"] = tag_scores

    results["description_similarity"] = desc_scores

    results["name_similarity"] = name_scores


    # Keep only games inside the user's price range.

    results = results[
        results[COL_PRICE].between(
            min_price, max_price, inclusive="left"
        )
    ]


    # Do not recommend the game the user already played.

    if game_name:
        results = results[
            results[COL_NAME].str.strip().str.casefold()
            != game_name.casefold()
        ]


    # Return the 10 highest-scoring games.

    results = results.sort_values(
        "similarity_score",
        ascending=False
    ).head(k).reset_index(drop=True)

    return results


# =====================================================
# 5. LOAD DATA AND MODEL
# =====================================================

try:
    df = load_data()
    params = load_model_params()
    features = prepare_features(df)

except Exception as e:
    st.error(f"Unable to load the recommendation model: {e}")
    st.stop()


# Tag vocabulary for the form: the 20 most common tags are shown
# as quick picks, every other tag is available in a dropdown.

tag_counts = df["tag_list"].explode().dropna().value_counts()
TOP_TAGS = tag_counts.head(20).index.tolist()
OTHER_TAGS = sorted(tag_counts.index[20:].tolist())

# Price buckets chosen from our data's price distribution
# (quintiles sit near $0, $5, $13, $20). Each is [low, high).

PRICE_BUCKETS = {
    "Any price": (0.0, np.inf),
    "Free": (0.0, 0.01),
    "Under $5": (0.01, 5.0),
    "$5 – $15": (5.0, 15.0),
    "$15 – $30": (15.0, 30.0),
    "$30+": (30.0, np.inf),
}

PRICE_COUNTS = {
    label: int(df[COL_PRICE].between(lo, hi, inclusive="left").sum())
    for label, (lo, hi) in PRICE_BUCKETS.items()
}


# =====================================================
# 6. STREAMLIT USER INTERFACE
# =====================================================

def format_owners(value) -> str:
    """500000 -> '500K+', 20000000 -> '20M+'."""
    try:
        n = float(value)
    except (TypeError, ValueError):
        return "Unknown"
    if not np.isfinite(n) or n <= 0:
        return "Unknown"
    for size, unit in ((1e6, "M"), (1e3, "K")):
        if n >= size:
            return f"{n / size:g}{unit}+"
    return f"{n:,.0f}+"


def tag_badges(tags, highlight, limit=8) -> str:
    """Markdown badges; tags the user picked are shown in violet first."""
    highlight = {t.lower() for t in highlight}
    matched = [t for t in tags if t.lower() in highlight]
    rest = [t for t in tags if t.lower() not in highlight]
    shown = (matched + rest)[:limit]
    return " ".join(
        f":{'violet' if t.lower() in highlight else 'gray'}-badge[{t.replace(']', '')}]"
        for t in shown
    )


# Pixel ("mosaic") font + neon glow for the two main headings,
# and a soft glow on the primary button.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Silkscreen:wght@400;700&display=swap');

    .pixel-title, .pixel-sub {
        font-family: 'Silkscreen', monospace !important;
        color: #f5ecff;
        letter-spacing: 0.03em;
        line-height: 1.5;
    }
    .pixel-title {
        font-size: clamp(1.4rem, 3.4vw, 2rem) !important;
        font-weight: 700 !important;
        padding: 0.4rem 0 0.8rem;
        text-shadow: 0 0 4px #d58cff, 0 0 14px #b44cff, 0 0 30px #8a2be2;
    }
    .pixel-sub {
        font-size: clamp(0.95rem, 1.8vw, 1.15rem) !important;
        font-weight: 400 !important;
        padding: 0.6rem 0 0.4rem;
        text-shadow: 0 0 4px #d58cff, 0 0 12px #b44cff;
    }
    [data-testid="stBaseButton-primaryFormSubmit"] {
        transition: box-shadow 0.15s ease, transform 0.15s ease;
        box-shadow: 0 0 12px rgba(180, 76, 255, 0.55);
    }
    [data-testid="stBaseButton-primaryFormSubmit"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 0 22px rgba(180, 76, 255, 0.9);
    }

    /* Tag + price buttons: lift and glow on hover */
    [data-testid="stBaseButton-pills"],
    [data-testid="stBaseButton-pillsActive"],
    [data-testid="stBaseLinkButton-secondary"] {
        transition: transform 0.15s ease, box-shadow 0.15s ease,
                    border-color 0.15s ease, color 0.15s ease;
    }
    [data-testid="stBaseButton-pills"]:hover,
    [data-testid="stBaseLinkButton-secondary"]:hover {
        transform: translateY(-2px);
        color: #ffffff;
        border-color: #b44cff;
        text-shadow: 0 0 6px #d58cff;
        box-shadow: 0 0 10px rgba(180, 76, 255, 0.7),
                    inset 0 0 6px rgba(180, 76, 255, 0.3);
    }
    /* Selected pills keep a steady glow */
    [data-testid="stBaseButton-pillsActive"] {
        box-shadow: 0 0 10px rgba(180, 76, 255, 0.6);
    }
    [data-testid="stBaseButton-pillsActive"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 16px rgba(180, 76, 255, 0.9);
    }

    /* Bigger, easier-to-read tag and price buttons */
    [data-testid="stBaseButton-pills"],
    [data-testid="stBaseButton-pillsActive"] {
        min-height: 2.5rem;
        padding: 0.4rem 1.05rem;
    }
    [data-testid="stBaseButton-pills"] p,
    [data-testid="stBaseButton-pillsActive"] p {
        font-size: 1.02rem;
        font-weight: 500;
    }

    /* Result cards: glow and lift on hover */
    [class*="st-key-result_card_"] {
        transition: transform 0.18s ease, box-shadow 0.18s ease,
                    border-color 0.18s ease;
    }
    [class*="st-key-result_card_"]:hover {
        transform: translateY(-3px);
        border-color: #b44cff !important;
        box-shadow: 0 0 18px rgba(180, 76, 255, 0.45),
                    0 0 40px rgba(138, 43, 226, 0.2);
    }

    /* Bigger tag badges inside result cards */
    [class*="st-key-result_card_"] .stMarkdownBadge {
        font-size: 0.95rem !important;
        padding: 0.2rem 0.6rem !important;
        margin: 0.12rem 0.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<h1 class="pixel-title">🎮 Steam Game Suggester</h1>',
    unsafe_allow_html=True,
)

st.markdown(
    "Looking for your next favorite game? Describe a game you've "
    "enjoyed, or the kind of game you'd like to try, and we'll find "
    "**10 similar games** from Steam."
)

m1, m2, m3 = st.columns(3)
m1.metric("Games in dataset", f"{len(df):,}")
m2.metric("Unique tags", f"{len(tag_counts):,}")
m3.metric("Free to play", f"{PRICE_COUNTS['Free']:,}")

st.space("small")

st.markdown(
    '<h3 class="pixel-sub">Tell us what you like to play</h3>',
    unsafe_allow_html=True,
)


# ---------- User input form ----------
# The form lives in an expander that folds away after a successful
# search, so the results are visible without scrolling.

def collapse_form_if_valid():
    """Runs on submit, before the rerun: fold the form if inputs are OK."""
    has_desc = st.session_state.get("game_desc", "").strip()
    has_tags = (
        st.session_state.get("top_tags")
        or st.session_state.get("more_tags")
    )
    if has_desc and has_tags:
        # A new key makes Streamlit build a fresh, collapsed expander.
        st.session_state["search_count"] = (
            st.session_state.get("search_count", 0) + 1
        )

        # Summary shown on the folded form, e.g. "$5 – $15 · Action, RPG"
        tags = list(st.session_state.get("top_tags") or []) + list(
            st.session_state.get("more_tags") or []
        )
        summary = ", ".join(tags[:4]) + (", …" if len(tags) > 4 else "")
        price = st.session_state.get("price_bucket") or "Any price"
        st.session_state["form_summary"] = f"{price} · {summary}"


if "form_summary" in st.session_state:
    form_label = (
        f"Search: {st.session_state['form_summary']}  —  click to edit"
    ).replace("$", r"\$")
else:
    form_label = "Search filters"

search_count = st.session_state.get("search_count", 0)

search_box = st.expander(
    form_label,
    expanded=search_count == 0,
    key=f"search_box_{search_count}",
    icon=":material/tune:",
)

with search_box, st.form("game_input", border=False):

    game_name = st.text_input(
        "Game Name (optional)",
        key="game_name",
        placeholder="Stardew Valley",
        help=(
            "A game you've played and enjoyed. "
            "Leave blank if you haven't played one yet."
        )
    )

    st.caption("Haven't played a game yet? Leave this blank.")

    top_tag_picks = st.pills(
        "Game Tags: Top 20 in our dataset",
        options=TOP_TAGS,
        selection_mode="multi",
        key="top_tags",
        help="Click to select. You can pick more than one."
    )

    other_tag_picks = st.multiselect(
        "More tags",
        options=OTHER_TAGS,
        key="more_tags",
        placeholder=f"Search {len(OTHER_TAGS)} more tags...",
    )

    game_tags = list(top_tag_picks or []) + list(other_tag_picks)


    price_label = st.pills(
        "How much do you want to spend?",
        options=list(PRICE_BUCKETS),
        default="Any price",
        selection_mode="single",
        key="price_bucket",
        format_func=lambda label: (
            # escape "$" so "$5 – $15" is not read as LaTeX
            f"{label} ({PRICE_COUNTS[label]:,})".replace("$", r"\$")
        ),
        help="Number of games in our dataset is shown in brackets."
    ) or "Any price"


    game_description = st.text_area(
        "Short Description",
        key="game_desc",
        placeholder=(
            "A relaxing farming simulation game where "
            "players grow crops, raise animals, explore "
            "caves, and build relationships with villagers."
        ),
        height=130,
        help="Describe the gameplay, setting, and objectives."
    )

    st.caption(
        "Example: A farming simulation game where players "
        "grow crops, explore caves, and build relationships "
        "with villagers."
    )


    submitted = st.form_submit_button(
        "🔍 Find Similar Games",
        width="stretch",
        type="primary",
        on_click=collapse_form_if_valid,
    )


# =====================================================
# 7. GENERATE RECOMMENDATIONS
# =====================================================

if submitted:

    if not (game_description.strip() and game_tags):

        st.warning(
            "Please enter a description and select "
            "at least one tag."
        )

        st.session_state.pop("recommendations", None)

    else:

        with st.spinner("Finding similar Steam games..."):

            recommendations = recommend_games(
                game_name=game_name,
                price_range=PRICE_BUCKETS[price_label],
                game_description=game_description,
                game_tags=game_tags,
                df=df,
                features=features,
                params=params,
                k=10
            )

        st.session_state["recommendations"] = recommendations
        st.session_state["query_name"] = game_name.strip()
        st.session_state["query_price"] = price_label
        st.session_state["query_tags"] = game_tags


# =====================================================
# 8. DISPLAY RECOMMENDATIONS
# =====================================================

if "recommendations" in st.session_state:

    recommendations = st.session_state["recommendations"]
    query_name = st.session_state["query_name"]
    query_price = st.session_state["query_price"]

    st.divider()

    if query_name:
        st.subheader(
            f"Top {len(recommendations)} Games Similar to "
            f"{query_name}"
        )
    else:
        st.subheader(
            f"Top {len(recommendations)} Games For You"
        )

    st.write(
        "Recommendations are ranked using our weighted "
        "hybrid similarity model, which considers game "
        "tags, description, and name (if given). "
        "Price: **" + query_price.replace("$", r"\$") + "**."
    )

    if recommendations.empty:
        st.info(
            "No games match that price range. "
            "Try widening it."
        )
    elif len(recommendations) < 10:
        st.info(
            f"Only {len(recommendations)} games fall in "
            "that price range."
        )

    query_tags = st.session_state.get("query_tags", [])

    for i, game in recommendations.iterrows():

        # key -> CSS class "st-key-result_card_<i>" for the hover glow
        with st.container(border=True, key=f"result_card_{i}"):

            thumb, info, stats = st.columns([2, 5, 1.4])

            with thumb:
                if str(game[COL_ID]).isdigit():
                    st.image(
                        "https://shared.cloudflare.steamstatic.com/"
                        f"store_item_assets/steam/apps/{game[COL_ID]}/"
                        "header.jpg",
                        width="stretch",
                    )

            with info:

                st.markdown(f"#### {i + 1}. {game[COL_NAME]}")

                st.markdown(tag_badges(game["tag_list"], query_tags))

                st.caption(
                    game[COL_DESC] or "No description available."
                )

            with stats:

                price = game[COL_PRICE]

                st.metric(
                    "Price",
                    "Free" if price == 0 else f"${price:.2f}"
                )

                if COL_OWNERS in game.index:
                    st.metric(
                        "Owners",
                        format_owners(game[COL_OWNERS])
                    )

            details, link = st.columns([5, 1.4])

            with details.expander("Why was this game recommended?"):

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Hybrid Score",
                    f"{game['similarity_score']:.2f}"
                )

                c2.metric(
                    "Tag Match",
                    f"{game['tag_similarity']:.0%}"
                )

                c3.metric(
                    "Description Match",
                    f"{game['description_similarity']:.0%}"
                )

                c4.metric(
                    "Name Match",
                    f"{game['name_similarity']:.0%}"
                    if query_name else "n/a"
                )

            if str(game[COL_ID]).isdigit():

                link.link_button(
                    "View on Steam ↗",
                    f"https://store.steampowered.com/app/"
                    f"{game[COL_ID]}/",
                    width="stretch",
                )


# =====================================================
# 9. ABOUT THE MODEL
# =====================================================

with st.sidebar:

    st.header("About Our Model")

    st.write(
        "Our recommendation system combines four "
        "different measures of game similarity."
    )

    st.markdown("""
    - **Tags:** Cosine similarity between game tags.
    - **Description:** Semantic similarity using MiniLM.
    - **Name:** Character-level TF-IDF cosine similarity.
    - **Price:** Your price range filters the results.
    """)

    st.subheader("Optimized Model Weights")

    weights_df = pd.DataFrame({
        "Feature": list(params["weights"].keys()),
        "Weight": list(params["weights"].values())
    })

    st.bar_chart(
        weights_df.set_index("Feature")
    )

    st.caption(
        "Weights were optimized using validation games "
        "based on hidden-tag recall and same-developer "
        "hit rate."
    )

    st.caption(
        "The hybrid score is a standardized ranking score, "
        "not a probability or percentage match."
    )
