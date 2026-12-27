"""Sentiment Checker: a web page that labels a text as positive, neutral or negative.

Open Ollama, then run this from the Group Project folder:

    python -m streamlit run app.py

The page sends each text to Ollama on the same computer, with the same prompt and
settings as our tests. Texts are never saved.
"""
import streamlit as st

from evaluate_ollama import LABELS, PROMPT, call

MAX_CHARACTERS = 1000

# The models people can choose, best first. The scores are the share of correct answers in
# our final test (results/test_20261219_150702_summary.csv, 400 texts per language).
MODELS = {
    "qwen2.5-nusax:1.5b": {
        "name": "Fine-tuned Qwen 1.5B", "note": "Most accurate. Trained for this task.",
        "english": 91.50, "indonesian": 90.75,
    },
    "qwen2.5:3b": {
        "name": "Qwen 3B", "note": "Original model, larger and slower.",
        "english": 84.25, "indonesian": 83.25,
    },
    "qwen2.5:1.5b": {
        "name": "Qwen 1.5B", "note": "Original model, smaller.",
        "english": 78.25, "indonesian": 77.25,
    },
}

RESULTS = {
    "positive": ("🙂", "Positive", "The writer sounds happy or satisfied."),
    "neutral": ("😐", "Neutral", "No clear opinion, such as a fact or a question."),
    "negative": ("🙁", "Negative", "The writer sounds unhappy or dissatisfied."),
}

EXAMPLES = {
    "Happy review": "The food was delicious and the staff were so friendly!",
    "Plain fact": "The bus leaves from the main station at 8 a.m.",
    "Complaint (Indonesian)": "Pelayanannya lambat sekali dan makanannya sudah dingin.",
}

STYLE = """
<style>
[data-testid="stMainBlockContainer"] {padding-top: 2.5rem; padding-bottom: 2.5rem;}
.result {border-radius: 14px; padding: 1.1rem 1.25rem; margin-bottom: 1rem;}
.result .model {font-size: 0.9rem; margin: 0;}
.result .label {font-size: 1.7rem; font-weight: 700; line-height: 1.3; margin: 0.15rem 0;}
.result .meaning {margin: 0;}
.result .time {font-size: 0.85rem; margin: 0.5rem 0 0;}
.positive {background: #E2F3E7; color: #14452A;}
.neutral {background: #E7ECF2; color: #2B3A4A;}
.negative {background: #FBE6E3; color: #75201A;}
</style>
"""


class OllamaEngine:
    """Runs the models through Ollama on this computer."""

    place = "the computer running this app"
    first_wait = "The first check can take a few seconds."
    unavailable = ("The app can't reach its language models right now. "
                   "If you run this app, open Ollama on this computer, then try again.")

    def models(self):
        """Our models that are available in Ollama, best first."""
        names = {model["name"] for model in call("/api/tags")["models"]}
        return [model for model in MODELS if model in names]

    def ask(self, model, text):
        """The model's raw answer to one text, and the time it took in milliseconds."""
        answer = call("/api/chat", {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT.format(text)}],
            "stream": False,
            # Same settings as our tests. num_predict stops a model from writing long answers.
            "options": {"temperature": 0, "seed": 42, "num_predict": 8},
            "keep_alive": "10m",  # keep the model ready, so the next text is fast
        })
        # Loading a model only happens on first use, so it is not counted.
        milliseconds = (answer["total_duration"] - answer.get("load_duration", 0)) / 1e6
        return answer["message"]["content"], milliseconds


def check(engine, model, text):
    """The sentiment of one text (None if the model gives no clear label) and the time in ms."""
    answer, milliseconds = engine.ask(model, text)
    label = answer.strip().lower()
    return (label if label in LABELS else None), milliseconds


def show_result(model, label, milliseconds, show_time):
    """One coloured card. It never contains the visitor's own text."""
    name = MODELS[model]["name"]
    if label is None:
        st.warning(f"{name} did not give a clear answer. Try rewording the text or choosing another model.")
        return
    face, title, meaning = RESULTS[label]
    time = f'<p class="time">Answered in {milliseconds:.0f} ms</p>' if show_time else ""
    st.markdown(
        f'<div class="result {label}"><p class="model">{name}</p>'
        f'<p class="label"><span aria-hidden="true">{face}</span> {title}</p>'
        f'<p class="meaning">{meaning}</p>{time}</div>',
        unsafe_allow_html=True,
    )


def use_example(text):
    st.session_state.text = text


def about(engine, available):
    """Accuracy, limits and privacy, in plain words."""
    with st.expander("About this app"):
        rows = "\n".join(f"| {m['name']} | {m['english']:.0f}% | {m['indonesian']:.0f}% |" for m in map(MODELS.get, available))
        st.markdown(
            "**How accurate is it?** We tested each model on 400 texts per language. "
            "This is how often it gave the right answer:\n\n"
            f"| Model | English | Indonesian |\n|---|---:|---:|\n{rows}\n\n"
            "**What are its limits?** It can be wrong: even the best model mislabels about 9 in 100 texts. "
            "We only tested English and Indonesian, so other languages, including Malay, may be less reliable.\n\n"
            f"**What happens to my text?** It goes only to {engine.place}, and we do not save it.\n\n"
            "**Credits.** A student project for KD04403 Natural Language Processing, Universiti Malaysia Sabah. "
            "Built with Qwen. Fine-tuned on [NusaX-Senti](https://github.com/IndoNLP/nusax) (CC BY-SA)."
        )


def main(engine):
    st.set_page_config(page_title="Sentiment Checker", page_icon="💬", layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("Sentiment Checker")
    st.write("Find out if a review or comment sounds positive, neutral or negative. Works in **English and Indonesian**.")

    try:
        available = engine.models()
    except (OSError, ValueError, KeyError):
        st.error(engine.unavailable)
        st.button("Try again")
        return
    if not available:
        st.error("No language model is installed yet. "
                 "If you run this app, use `ollama pull qwen2.5:3b` on this computer, then reload the page.")
        return

    text = st.text_area("Your text", key="text", height=130, max_chars=MAX_CHARACTERS,
                        placeholder="Type or paste a review or comment here").strip()
    st.caption("No text ready? Try an example:")
    for column, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        column.button(name, on_click=use_example, args=(example,), width="stretch")

    # The switch sits below the model list but turns it off, so its value is read first.
    compare = st.session_state.get("compare", False)
    chosen = st.radio("Choose a model", available, format_func=lambda model: MODELS[model]["name"],
                      captions=[MODELS[model]["note"] for model in available], horizontal=True, disabled=compare)
    st.toggle("Compare all models", key="compare", disabled=len(available) < 2)
    models = available if compare else [chosen]

    if st.button("Check sentiment", type="primary", width="stretch"):
        st.session_state.pop("answer", None)
        if not text:
            st.warning("Please type or paste a text first.")
        elif len(text) > MAX_CHARACTERS:
            st.warning(f"Please use a shorter text, up to {MAX_CHARACTERS} characters.")
        else:
            try:
                with st.spinner(f"Reading your text. {engine.first_wait}"):
                    results = [(model, *check(engine, model, text)) for model in models]
                st.session_state.answer = {"text": text, "models": models, "results": results}
            except (OSError, ValueError, KeyError, RuntimeError):
                st.error("Something went wrong while checking your text. Please try again in a moment.")

    # Only show an answer while it still belongs to the text and model on the page.
    answer = st.session_state.get("answer")
    if answer and answer["text"] == text and answer["models"] == models:
        for column, result in zip(st.columns(len(models)), answer["results"]):
            with column:
                # One check is not a fair speed test, so times are hidden when comparing.
                show_result(*result, show_time=len(models) == 1)
        if len({label for _, label, _ in answer["results"]}) > 1:
            st.caption("The models disagree on this text, so read the results with care.")

    about(engine, available)


if __name__ == "__main__":
    main(OllamaEngine())
