# Sentiment Checker

A web app that tells you if a short English or Indonesian text sounds positive, neutral or negative. It uses Qwen2.5 1.5B, which we fine-tuned for this task. Student project for KD04403 Natural Language Processing, Universiti Malaysia Sabah.

## Results

Share of correct answers and macro-F1 on the official NusaX-Senti test set (400 texts per language):

| Model | English | Indonesian |
|---|---|---|
| Qwen2.5 1.5B | 78.25% (0.689) | 77.25% (0.651) |
| Qwen2.5 3B | 84.25% (0.818) | 83.25% (0.798) |
| **Qwen2.5 1.5B, fine-tuned** | **91.50% (0.908)** | **90.75% (0.900)** |

All three models were tested in Ollama on one laptop, with the same prompt and 4-bit compression.

## Files

| File | Purpose |
|---|---|
| `app.py` | The app: a web page that sends each text to Ollama |
| `evaluate_ollama.py` | Scores models on the validation or test set |
| `finetune_qlora.py` | Fine-tunes Qwen2.5 1.5B with QLoRA |
| `export_to_ollama.py` | Loads the fine-tuned model into Ollama |
| `start.py` | Sets up and opens the app with Ollama in one step |
| `show_results.py` | Prints the saved results of the final test |
| `make_charts.py` | Draws the charts in the report |
| `data/` | The NusaX-Senti dataset, English and Indonesian |
| `results/` | Every answer and score from our tests (see `ABOUT.md` there) |
| `finetuned/` | Settings and scores of our training runs |
| `figures/` | The charts and pictures in the report |

The fine-tuned model file is 986 MB, so it is not in this folder. It is in our app package, `Sentiment-Checker-Ollama.zip`, in the `models` folder. That package also starts the app with one double-click.

## Run the app

The app runs all three models in Ollama. It works without a GPU, but it is faster with an NVIDIA one.

**Quick way:** install Ollama and Python 3.13, put the fine-tuned model file and its `Modelfile` in the `models` folder next to this folder, and run `python start.py`. It adds all three models, installs the library and opens the app at http://localhost:8502.

Or do it step by step:

1. Install [Ollama](https://ollama.com) and Python 3.13.
2. Put `qwen2.5-nusax-1.5b-q4_k_m.gguf` and its `Modelfile` in one folder. In that folder, run:
   ```
   ollama create qwen2.5-nusax:1.5b -f Modelfile
   ```
3. Optional: add the original models with `ollama pull qwen2.5:3b` and `ollama pull qwen2.5:1.5b`.
4. In this folder, run:
   ```
   python -m pip install -r requirements.txt
   python -m streamlit run app.py --server.address localhost
   ```

## Dataset

The English and Indonesian files of NusaX-Senti are already in `data/nusax/sentiment/`, unchanged. We downloaded them from [IndoNLP/nusax](https://github.com/IndoNLP/nusax/tree/75b0be5d982348332509f296e10d9bf9cb66d60f/datasets/sentiment). Each language has 500 training, 100 validation and 400 test texts, with the columns `id`, `text` and `label`. `finetune_qlora.py` leaves out seven faulty English training rows, listed at the top of that script.

## Repeat our experiments

See the saved results of our final test, without running any model:

```
python show_results.py
```

Run the final test again (Ollama must be open, with all three models):

```
python evaluate_ollama.py --split test --models qwen2.5:1.5b qwen2.5-nusax:1.5b qwen2.5:3b
```

Draw the charts again from the saved results. This needs one more library:

```
python -m pip install matplotlib==3.10.8
python make_charts.py
```

Fine-tuning needs an NVIDIA GPU (it used 1.8 GB of GPU memory) and its own Python environment, described in `requirements-finetune.txt`:

```
python finetune_qlora.py
```

To load your newly trained model into Ollama, first get [llama.cpp release b13494](https://github.com/ggml-org/llama.cpp/releases/tag/b13494). Make a folder named `nlp_llama_cpp` in your user folder, with the Windows program files (`llama-b13494-bin-win-cpu-x64.zip`) unpacked in `bin` and the source code in `src`. Then, with Ollama open and `qwen2.5:1.5b` downloaded, run:

```
python export_to_ollama.py --name my-sentiment-model
```

Without `--name`, it replaces our fine-tuned model in Ollama.

## Limits

- Even the fine-tuned model mislabels about 9 in 100 test texts.
- It was only tested on English and Indonesian. Other languages, including Malay, may be less reliable.

## Credits and licences

- Base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) by the Qwen Team, Apache 2.0. We use a compressed copy of it and our fine-tuned version.
- Data: [NusaX-Senti](https://github.com/IndoNLP/nusax) by Winata et al. (2023), CC BY-SA.
- Compression: [llama.cpp](https://github.com/ggml-org/llama.cpp).
