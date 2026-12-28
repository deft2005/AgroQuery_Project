import json
import re
import sys
import locale
from pathlib import Path
from functools import lru_cache
from threading import RLock

import pandas as pd
import torch

from flask import Flask, render_template_string, request, jsonify, send_from_directory
from langdetect import detect_langs, DetectorFactory
from sklearn.feature_extraction.text import TfidfVectorizer

from model import QueryNet, encode
from prepare import clean


ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

TRANSLATOR_ID = "facebook/m2m100_418M"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

torch.set_num_threads(2)
DetectorFactory.seed = 0

translation_lock = RLock()


LABELS_ID = {
    "Plant Protection": "Perlindungan Tanaman",
    "Weather": "Cuaca",
    "Government Schemes": "Program Pemerintah",
    "Cultural Practices": "Teknik Budidaya",
    "Fertilizer Use And Availability": "Penggunaan dan Ketersediaan Pupuk",
    "Nutrient Management": "Pengelolaan Nutrisi",
    "Market Information": "Informasi Pasar",
    "Varieties": "Varietas Tanaman"
}


LANGUAGES = {
    "id": "Bahasa Indonesia",
    "en": "English",
    "ms": "Bahasa Melayu",
    "zh": "Mandarin",
    "ja": "Jepang",
    "ko": "Korea",
    "hi": "Hindi",
    "ar": "Arab",
    "es": "Spanyol",
    "fr": "Prancis",
    "de": "Jerman",
    "ru": "Rusia",
    "th": "Thailand",
    "vi": "Vietnam",
    "tl": "Filipino",
    "it": "Italia",
    "pt": "Portugis",
    "nl": "Belanda",
    "tr": "Turki",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
    "fa": "Persia",
    "uk": "Ukraina",
    "pl": "Polandia"
}


def read_json(path):
    encodings = (
        "utf-8-sig",
        locale.getpreferredencoding(False),
        "cp1252"
    )

    for encoding in dict.fromkeys(encodings):
        try:
            return json.loads(
                path.read_text(encoding=encoding)
            )
        except UnicodeDecodeError:
            continue

    raise ValueError(
        f"Encoding tidak dapat dibaca: {path.name}"
    )


def detect_language(text):

    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"

    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"

    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"

    try:
        result = detect_langs(text)[0]

    except Exception:
        raise ValueError(
            "Bahasa belum terdeteksi. Masukkan pertanyaan lebih lengkap."
        )

    return {
        "zh-cn": "zh",
        "zh-tw": "zh"
    }.get(result.lang, result.lang)


@lru_cache(maxsize=1)
def load_translator():

    from huggingface_hub import hf_hub_download
    from transformers import (
        M2M100Tokenizer,
        M2M100ForConditionalGeneration
    )

    def get_asset(filename):

        try:
            return hf_hub_download(
                TRANSLATOR_ID,
                filename,
                local_files_only=True
            )

        except Exception:
            return hf_hub_download(
                TRANSLATOR_ID,
                filename
            )

    vocab_path = get_asset("vocab.json")
    spm_path = get_asset("sentencepiece.bpe.model")

    tokenizer = M2M100Tokenizer(
        vocab_file=vocab_path,
        spm_file=spm_path,
        src_lang="en"
    )

    try:
        translator = M2M100ForConditionalGeneration.from_pretrained(
            TRANSLATOR_ID,
            local_files_only=True
        )

    except OSError:
        translator = M2M100ForConditionalGeneration.from_pretrained(
            TRANSLATOR_ID
        )

    translator.eval()

    return tokenizer, translator


@lru_cache(maxsize=256)
def translate_text(text, target, source=None):

    text = text.strip()

    if not text:
        return text

    source = source or detect_language(text)

    if source == target:
        return text

    with translation_lock:

        tokenizer, translator = load_translator()

        if (
            source not in tokenizer.lang_code_to_id
            or target not in tokenizer.lang_code_to_id
        ):
            raise ValueError(
                f"Bahasa {source} atau {target} belum didukung."
            )

        tokenizer.src_lang = source

        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.inference_mode():

            output = translator.generate(
                **encoded,
                forced_bos_token_id=tokenizer.get_lang_id(target),
                max_new_tokens=512,
                num_beams=2
            )

        translated = tokenizer.batch_decode(
            output,
            skip_special_tokens=True
        )[0].strip()

    if not translated:
        raise ValueError("Hasil penerjemahan kosong.")

    return translated


def build_answers():

    raw = pd.read_parquet(
        DATASET / "raw.parquet",
        columns=["QueryText", "QueryType", "KccAns"]
    ).dropna()

    train = pd.read_csv(DATASET / "train.csv")

    raw = raw.rename(columns={
        "QueryText": "text",
        "QueryType": "label",
        "KccAns": "answer"
    })

    raw["label"] = (
        raw["label"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    raw = raw[
        raw["label"].isin(train["label"].unique())
    ].copy()

    raw["text"] = raw["text"].map(clean)

    answers = raw.merge(
        train[["text", "label"]],
        on=["text", "label"],
        how="inner"
    )

    answers["answer"] = (
        answers["answer"]
        .astype(str)
        .str.strip()
    )

    answers["answer"] = answers["answer"].map(
        lambda text: re.sub(
            r"\+?\d[\d\s-]{8,}\d",
            "[nomor disembunyikan]",
            text
        )
    )

    answers["answer"] = answers["answer"].map(
        lambda text: re.sub(
            r"[\w.+-]+@[\w.-]+\.[\w]+",
            "[email disembunyikan]",
            text
        )
    )

    answers = answers[
        answers["answer"].str.len() >= 10
    ].drop_duplicates("text")

    answers[["text", "label", "answer"]].to_csv(
        DATASET / "answers.csv",
        index=False,
        encoding="utf-8"
    )

    print("Jumlah jawaban:", len(answers))
    print("answers.csv berhasil dibuat.")


@lru_cache(maxsize=1)
def load_answers():

    path = DATASET / "answers.csv"

    if not path.exists():
        return None

    df = pd.read_csv(path).dropna()

    if df.empty:
        return None

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000
    )

    vectors = vectorizer.fit_transform(df["text"])

    return df, vectorizer, vectors


def search_answer(question, category, language):

    loaded = load_answers()

    if loaded is None:
        return None

    df, vectorizer, vectors = loaded

    query = vectorizer.transform([clean(question)])

    similarities = (
        vectors @ query.T
    ).toarray().ravel()

    similarities[
        df["label"].values != category
    ] = -1

    index = int(similarities.argmax())
    score = float(similarities[index])

    if score < 0.35:
        return None

    original = str(df.iloc[index]["answer"])[:1500]

    result = {
        "question": str(df.iloc[index]["text"]),
        "similarity": score,
        "original": original,
        "answer_en": None,
        "answer_id": None,
        "answer_local": None,
        "translation_error": False
    }

    try:

        source = detect_language(original)

        result["answer_en"] = translate_text(
            original,
            "en",
            source
        )

        result["answer_id"] = translate_text(
            result["answer_en"],
            "id",
            "en"
        )

        if language not in ("id", "en"):

            result["answer_local"] = translate_text(
                result["answer_en"],
                language,
                "en"
            )

    except Exception:

        app.logger.exception(
            "Terjemahan jawaban dataset gagal"
        )

        result["translation_error"] = True

    return result


@lru_cache(maxsize=1)
def load_models():

    metadata = read_json(
        MODELS / "metadata.json"
    )

    models = {}

    for kind in ("LSTM", "GRU"):

        checkpoint = torch.load(
            MODELS / f"{kind.lower()}.pt",
            map_location="cpu",
            weights_only=True
        )

        model = QueryNet(
            kind,
            len(metadata["vocab"]) + 2,
            len(metadata["labels"]),
            dropout=checkpoint["dropout"]
        )

        model.load_state_dict(
            checkpoint["state_dict"]
        )

        model.eval()

        models[kind] = model

    report = read_json(
        RESULTS / "metrics.json"
    )

    return metadata, models, report


def predict(text, kind):

    metadata, models, _ = load_models()

    words = clean(text).split()[:metadata["max_len"]]

    if not words:
        raise ValueError("Pertanyaan tidak valid.")

    sentences = [" ".join(words)]

    sentences += [
        " ".join(words[:i] + words[i + 1:])
        for i in range(len(words))
    ]

    encoded = torch.tensor([
        encode(
            sentence,
            metadata["vocab"],
            metadata["max_len"]
        )
        for sentence in sentences
    ])

    with torch.inference_mode():

        probabilities = torch.softmax(
            models[kind](encoded),
            dim=1
        )

    top = int(probabilities[0].argmax())

    category = metadata["labels"][top]
    confidence = float(probabilities[0, top])

    scores = []

    for label, score in zip(
        metadata["labels"],
        probabilities[0]
    ):

        scores.append({
            "label": label,
            "category_en": label,
            "category_id": LABELS_ID.get(label, label),
            "score": float(score)
        })

    scores.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    influence = []

    for i, word in enumerate(words):

        influence.append({
            "word": word,
            "delta": confidence - float(
                probabilities[i + 1, top]
            )
        })

    influence.sort(
        key=lambda item: abs(item["delta"]),
        reverse=True
    )

    return {
        "model": kind,
        "prediction": category,
        "category_en": category,
        "category_id": LABELS_ID.get(category, category),
        "confidence": confidence,
        "scores": scores,
        "influence": influence[:8],
        "known_tokens": sum(
            word in metadata["vocab"]
            for word in words
        ),
        "token_count": len(words)
    }


HTML = """
<!DOCTYPE html>
<html lang="id">

<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>AgroQuery</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Arial, sans-serif;
    font-size: 14px;
    background: #f1f3f5;
    color: #263238;
    line-height: 1.6;
}

.sidebar {
    position: fixed;
    width: 230px;
    height: 100vh;
    background: #233238;
    color: white;
    padding: 25px 15px;
}

.brand {
    padding: 0 9px 22px;
    border-bottom: 1px solid #526068;
}

.brand h2 {
    font-size: 27px;
    margin: 0;
}

.brand p {
    color: #b4bfc5;
    font-size: 12px;
    margin: 5px 0;
}

.navigation {
    margin-top: 20px;
}

.navigation button {
    width: 100%;
    display: block;
    background: transparent;
    border: none;
    color: white;
    padding: 14px 17px;
    margin-bottom: 7px;
    text-align: left;
    font-size: 14px;
    cursor: pointer;
    border-radius: 3px;
}

.navigation button.active,
.navigation button:hover {
    background: #40594d;
}

.main {
    margin-left: 230px;
}

.topbar {
    background: white;
    padding: 17px 28px;
    border-bottom: 1px solid #ddd;
    color: #777;
}

.content {
    max-width: 1200px;
    margin: auto;
    padding: 28px;
}

h1 {
    font-size: 25px;
    margin: 0 0 20px;
}

h2 {
    font-size: 18px;
    margin: 0 0 15px;
}

h3 {
    font-size: 15px;
}

.panel {
    background: white;
    border: 1px solid #d6dcdf;
    padding: 22px;
    margin-bottom: 20px;
}

.page[hidden] {
    display: none;
}

label {
    display: block;
    font-weight: bold;
    margin-bottom: 8px;
}

textarea,
select {
    width: 100%;
    padding: 12px;
    border: 1px solid #bec7cc;
    border-radius: 3px;
    font: inherit;
    background: white;
}

textarea {
    min-height: 120px;
    resize: vertical;
}

.model-row {
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    align-items: end;
    gap: 15px;
    margin-top: 18px;
}

.submit {
    background: #32624b;
    color: white;
    border: none;
    padding: 13px;
    cursor: pointer;
    border-radius: 3px;
}

.submit:hover {
    background: #244b38;
}

.submit:disabled {
    opacity: 0.6;
    cursor: wait;
}

.result {
    margin-top: 25px;
    padding-top: 18px;
    border-top: 1px solid #ddd;
}

.muted {
    font-size: 13px;
    color: #777;
}

.translation {
    background: #edf1f3;
    padding: 14px;
}

.table-container {
    overflow-x: auto;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 15px 0;
}

th, td {
    border: 1px solid #d9dfe2;
    padding: 11px;
    text-align: left;
    vertical-align: top;
}

th {
    background: #e6ebed;
}

.charts {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
}

.charts img {
    width: 100%;
    height: auto;
}

.bar-label {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 12px;
    margin-top: 10px;
}

.track {
    height: 7px;
    background: #e3e8e5;
    margin-bottom: 8px;
}

.fill {
    background: #50785f;
    height: 100%;
}

details {
    margin: 16px 0;
}

summary {
    cursor: pointer;
    font-weight: bold;
}

.notice {
    padding: 12px;
    color: #806338;
    background: #faf4e5;
}

.answer {
    border-bottom: 1px solid #ddd;
    padding-bottom: 15px;
}

#error {
    color: #b52d2d;
}

@media(max-width: 768px) {

    .sidebar {
        position: static;
        width: 100%;
        height: auto;
    }

    .navigation {
        display: flex;
        flex-wrap: wrap;
    }

    .navigation button {
        width: auto;
    }

    .main {
        margin-left: 0;
    }

    .content {
        padding: 18px;
    }

    .charts,
    .model-row {
        grid-template-columns: 1fr;
    }
}

</style>
</head>

<body>

<aside class="sidebar">

    <div class="brand">
        <h2>AgroQuery</h2>
        <p>Machine Learning Project</p>
    </div>

    <div class="navigation">

        <button class="active"
                onclick="showPage('classification', this)">
            Klasifikasi
        </button>

        <button onclick="showPage('dataset', this)">
            Informasi Dataset
        </button>

        <button onclick="showPage('evaluation', this)">
            Evaluasi Model
        </button>

    </div>

</aside>


<div class="main">

    <div class="topbar" id="breadcrumb">
        AgroQuery / Klasifikasi
    </div>

    <main class="content">

        <section class="page" id="classification">

            <h1>Klasifikasi Pertanyaan</h1>

            <div class="panel">

                <form id="predictionForm">

                    <label for="question">
                        Input pertanyaan petani
                    </label>

                    <textarea
                        id="question"
                        maxlength="1200"
                        placeholder="Masukkan pertanyaan pertanian..."
                        required
                    ></textarea>

                    <p class="muted">
                        Bahasa dideteksi secara otomatis.
                    </p>

                    <div class="model-row">

                        <div>

                            <label for="model">
                                Model klasifikasi
                            </label>

                            <select id="model">

                                <option value="both">
                                    LSTM dan GRU
                                </option>

                                <option value="LSTM">
                                    LSTM
                                </option>

                                <option value="GRU">
                                    GRU
                                </option>

                            </select>

                        </div>

                        <button class="submit"
                                id="submit"
                                type="submit">
                            Jalankan Prediksi
                        </button>

                    </div>

                    <p id="error" role="alert"></p>

                </form>

                <div class="result">

                    <h2>Hasil Prediksi</h2>

                    <div id="output" aria-live="polite">
                        <p class="muted">
                            Belum ada hasil prediksi.
                        </p>
                    </div>

                </div>

            </div>

        </section>


        <section class="page" id="dataset" hidden>

            <h1>Informasi Dataset</h1>

            <div class="panel">

                <h2>Kisan Call Centre Transcripts</h2>

                <p>
                    Dataset konsultasi dan pertanyaan petani
                    mengenai permasalahan pertanian.
                </p>

                <table>

                    <tr>
                        <th>Informasi Dataset</th>
                        <th>Jumlah</th>
                    </tr>

                    <tr>
                        <td>Dataset awal</td>
                        <td>{{ summary.raw_rows }}</td>
                    </tr>

                    <tr>
                        <td>Data valid</td>
                        <td>{{ summary.unique_valid_rows }}</td>
                    </tr>

                    <tr>
                        <td>Data penelitian</td>
                        <td>{{ summary.rows_used }}</td>
                    </tr>

                    <tr>
                        <td>Training</td>
                        <td>{{ summary.split.train }}</td>
                    </tr>

                    <tr>
                        <td>Validation</td>
                        <td>{{ summary.split.valid }}</td>
                    </tr>

                    <tr>
                        <td>Testing</td>
                        <td>{{ summary.split.test }}</td>
                    </tr>

                </table>

                <h2>Distribusi Kategori</h2>

                <table>

                    <tr>
                        <th>No.</th>
                        <th>Kategori</th>
                        <th>Jumlah Data</th>
                    </tr>

                    {% for label, count in summary.class_counts.items() %}

                    <tr>
                        <td>{{ loop.index }}</td>
                        <td>{{ label }}</td>
                        <td>{{ count }}</td>
                    </tr>

                    {% endfor %}

                </table>

                <a href="https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts"
                   target="_blank"
                   rel="noopener">
                    Sumber Dataset
                </a>

            </div>

        </section>


        <section class="page" id="evaluation" hidden>

            <h1>Evaluasi Model</h1>

            <div class="panel">

                <h2>Perbandingan Performa Model</h2>

                <p class="muted">
                    Pengujian menggunakan {{ report.test_rows }} data testing.
                </p>

                <div class="table-container">

                    <table>

                        <tr>
                            <th>Model</th>
                            <th>Accuracy</th>
                            <th>Macro-F1</th>
                            <th>Weighted-F1</th>
                        </tr>

                        {% for name, m in report.models.items() %}

                        <tr>

                            <td>{{ name }}</td>

                            <td>
                                {{ "%.2f"|format(m.accuracy * 100) }}%
                            </td>

                            <td>
                                {{ "%.2f"|format(m.macro_f1 * 100) }}%
                            </td>

                            <td>
                                {{ "%.2f"|format(m.weighted_f1 * 100) }}%
                            </td>

                        </tr>

                        {% endfor %}

                    </table>

                </div>

                <p>
                    Model terpilih berdasarkan validasi:
                    <strong>{{ report.recommended_model }}</strong>
                </p>

            </div>

            <div class="charts">

                <div class="panel">

                    <h2>Model Comparison</h2>

                    <img src="/charts/comparison.png"
                         alt="Perbandingan model">

                </div>

                <div class="panel">

                    <h2>Kurva Validasi</h2>

                    <img src="/charts/learning_curves.png"
                         alt="Kurva validasi">

                </div>

                <div class="panel">

                    <h2>Confusion Matrix LSTM</h2>

                    <img src="/charts/confusion_lstm.png"
                         alt="Confusion matrix LSTM">

                </div>

                <div class="panel">

                    <h2>Confusion Matrix GRU</h2>

                    <img src="/charts/confusion_gru.png"
                         alt="Confusion matrix GRU">

                </div>

            </div>

        </section>

    </main>

</div>


<script>

function showPage(id, button) {

    document.querySelectorAll(".page").forEach(page => {
        page.hidden = true;
    });

    document.getElementById(id).hidden = false;

    document.querySelectorAll(".navigation button")
        .forEach(item => {
            item.classList.remove("active");
        });

    button.classList.add("active");

    document.getElementById("breadcrumb").textContent =
        "AgroQuery / " + button.textContent.trim();
}


function element(tag, text, className) {

    const node = document.createElement(tag);

    if (text !== undefined) {
        node.textContent = text;
    }

    if (className) {
        node.className = className;
    }

    return node;
}


function percentage(value) {
    return (value * 100).toFixed(2) + "%";
}


function displayResult(data) {

    const output = document.getElementById("output");

    output.replaceChildren();

    output.append(

        element(
            "p",
            "Bahasa terdeteksi: " + data.detected_language
        ),

        element(
            "p",
            "English: " + data.translated_question,
            "translation"
        )

    );

    const table = element("table");
    const header = element("tr");

    [
        "Model",
        "Indonesia",
        "English",
        "Confidence"
    ].forEach(text => {
        header.append(element("th", text));
    });

    table.append(header);

    data.results.forEach(result => {

        const row = element("tr");

        [
            result.model,
            result.category_id,
            result.category_en,
            percentage(result.confidence)
        ].forEach(value => {
            row.append(element("td", value));
        });

        table.append(row);

    });

    const wrapper = element(
        "div",
        undefined,
        "table-container"
    );

    wrapper.append(table);
    output.append(wrapper);

    data.results.forEach(result => {

        output.append(
            element(
                "h3",
                "Distribusi Prediksi " + result.model
            )
        );

        if (result.category_local) {

            output.append(
                element(
                    "p",
                    "Kategori dalam bahasa input: " +
                    result.category_local
                )
            );

        }

        result.scores.forEach(score => {

            const label = element(
                "div",
                undefined,
                "bar-label"
            );

            label.append(
                element("span", score.category_id),
                element("span", percentage(score.score))
            );

            const track = element(
                "div",
                undefined,
                "track"
            );

            const fill = element(
                "div",
                undefined,
                "fill"
            );

            fill.style.width =
                (score.score * 100) + "%";

            track.append(fill);
            output.append(label, track);

        });

        if (result.known_tokens / result.token_count < 0.5) {

            output.append(
                element(
                    "p",
                    "Banyak kata tidak dikenal model. Prediksi mungkin kurang akurat.",
                    "notice"
                )
            );

        }

        const details = element("details");

        details.append(
            element("summary", "Pengaruh Kata")
        );

        result.influence.forEach(item => {

            details.append(
                element(
                    "p",
                    item.word + ": " +
                    (item.delta >= 0 ? "+" : "") +
                    (item.delta * 100).toFixed(2) +
                    " poin persentase"
                )
            );

        });

        details.append(
            element(
                "p",
                "Perubahan skor ketika satu kata dihapus.",
                "muted"
            )
        );

        output.append(details);

    });

    output.append(
        element("h2", "Jawaban dari Dataset")
    );

    if (data.answer) {

        output.append(

            element(
                "p",
                "Pertanyaan serupa: " +
                data.answer.question
            ),

            element(
                "p",
                "Kemiripan: " +
                percentage(data.answer.similarity),
                "muted"
            )

        );

        if (data.answer.answer_id) {

            output.append(
                element("h3", "Bahasa Indonesia"),
                element("p", data.answer.answer_id, "answer")
            );

        }

        if (data.answer.answer_en) {

            output.append(
                element("h3", "English"),
                element("p", data.answer.answer_en, "answer")
            );

        }

        if (data.answer.answer_local) {

            output.append(
                element("h3", data.detected_language),
                element("p", data.answer.answer_local, "answer")
            );

        }

        if (data.answer.translation_error) {

            output.append(
                element("h3", "Jawaban asli dataset"),
                element("p", data.answer.original),
                element(
                    "p",
                    "Sebagian terjemahan tidak tersedia.",
                    "notice"
                )
            );

        }

        output.append(
            element(
                "p",
                "Sumber: Kisan Call Centre Transcripts. Jawaban berdasarkan kemiripan pertanyaan historis, bukan diagnosis langsung.",
                "notice"
            )
        );

    } else {

        output.append(
            element(
                "p",
                "Tidak ditemukan jawaban yang cukup relevan dari dataset.",
                "notice"
            )
        );

    }

}


document.getElementById("predictionForm")
    .addEventListener("submit", async function(event) {

        event.preventDefault();

        const question =
            document.getElementById("question").value;

        const model =
            document.getElementById("model").value;

        const button =
            document.getElementById("submit");

        const error =
            document.getElementById("error");

        button.disabled = true;
        button.textContent = "Memproses...";

        error.textContent = "";

        document.getElementById("output").replaceChildren(
            element("p", "Memproses pertanyaan...", "muted")
        );

        try {

            const response = await fetch("/predict", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    question: question,
                    model: model
                })

            });

            const data = await response.json();

            if (!response.ok) {
                throw Error(
                    data.error || "Prediksi gagal."
                );
            }

            displayResult(data);

        } catch (err) {

            error.textContent = err.message;

            document.getElementById("output").replaceChildren(
                element("p", "Belum ada hasil prediksi.", "muted")
            );

        } finally {

            button.disabled = false;
            button.textContent = "Jalankan Prediksi";

        }

    });

</script>

</body>
</html>
"""


@app.route("/")
def index():

    summary = read_json(
        DATASET / "summary.json"
    )

    report = read_json(
        RESULTS / "metrics.json"
    )

    return render_template_string(
        HTML,
        summary=summary,
        report=report
    )


@app.route("/predict", methods=["POST"])
def prediction():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify(error="Input tidak valid."), 400

    question = data.get(
        "question",
        data.get("text", "")
    )

    selected_model = data.get("model", "both")

    if not isinstance(question, str):
        return jsonify(error="Input tidak valid."), 400

    question = question.strip()

    if (
        len(question) > 1200
        or sum(c.isalpha() for c in question) < 4
    ):
        return jsonify(
            error="Masukkan pertanyaan yang valid (4–1200 karakter)."
        ), 400

    if selected_model not in ("LSTM", "GRU", "both"):
        return jsonify(
            error="Model tidak tersedia."
        ), 400

    try:

        language = detect_language(question)

    except ValueError as exc:

        return jsonify(error=str(exc)), 400

    try:

        translated_question = translate_text(
            question,
            "en",
            language
        )

    except ValueError as exc:

        return jsonify(error=str(exc)), 400

    except Exception:

        app.logger.exception(
            "Penerjemahan pertanyaan gagal"
        )

        return jsonify(
            error="Penerjemahan gagal. Pastikan model penerjemah sudah terunduh. Lihat detail di terminal."
        ), 503

    if not clean(translated_question):

        return jsonify(
            error="Pertanyaan gagal diterjemahkan."
        ), 400

    selected = (
        ["LSTM", "GRU"]
        if selected_model == "both"
        else [selected_model]
    )

    try:

        predictions = [
            predict(translated_question, kind)
            for kind in selected
        ]

        _, _, report = load_models()

    except Exception:

        app.logger.exception(
            "Model klasifikasi gagal"
        )

        return jsonify(
            error="Model klasifikasi gagal dimuat. Lihat terminal."
        ), 500

    if language not in ("id", "en"):

        for result in predictions:

            try:

                result["category_local"] = translate_text(
                    result["category_en"],
                    language,
                    "en"
                )

            except Exception:

                app.logger.exception(
                    "Terjemahan kategori gagal"
                )

                result["category_local"] = None

    preferred = next(

        (
            result
            for result in predictions
            if result["model"] == report["recommended_model"]
        ),

        predictions[0]

    )

    try:

        answer = search_answer(
            translated_question,
            preferred["category_en"],
            language
        )

    except Exception:

        app.logger.exception(
            "Pencarian jawaban dataset gagal"
        )

        answer = None

    return jsonify({
        "original_question": question,
        "detected_language": LANGUAGES.get(language, language),
        "translated_question": translated_question,
        "results": predictions,
        "answer": answer
    })


@app.route("/charts/<filename>")
def charts(filename):

    allowed = {
        "comparison.png",
        "learning_curves.png",
        "confusion_lstm.png",
        "confusion_gru.png"
    }

    if filename not in allowed:
        return "", 404

    return send_from_directory(
        RESULTS,
        filename
    )


if __name__ == "__main__":

    if "--build-answers" in sys.argv:

        build_answers()

    elif "--download-translator" in sys.argv:

        load_translator()

        print("Model penerjemah siap digunakan.")

        print(
            translate_text(
                "Bagaimana prakiraan cuaca hari ini?",
                "en",
                "id"
            )
        )

    else:

        app.run(
            host="127.0.0.1",
            port=8000,
            debug=False
        )