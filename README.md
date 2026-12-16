
# TinyLlama Chatbot

A lightweight chatbot with a web interface, built with Streamlit, LangChain and [TinyLlama-1.1B-Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0). It runs entirely on your own machine, with no API keys and no paid services.


<img width="692" height="918" alt="Screenshot (8)" src="https://github.com/user-attachments/assets/c07c4b7b-1818-4111-b1cb-1edac1f919f4" />

## Features

- Chat interface with message history on screen
- Runs a local open-source language model (about 1.1 billion parameters)
- Works on CPU, and uses an NVIDIA GPU if PyTorch with CUDA is installed
- The model downloads automatically on first run
- Model is loaded once and reused, so replies stay fast after startup

## Tech stack

| Part | Used for |
| --- | --- |
| [Streamlit](https://streamlit.io) | Web interface |
| [LangChain](https://www.langchain.com) (`langchain-huggingface`) | Model wrapper and chat interface |
| [Transformers](https://huggingface.co/docs/transformers) | Loading and running the model |
| [PyTorch](https://pytorch.org) | Model backend |
| [uv](https://docs.astral.sh/uv/) | Dependency management |

## Requirements

- Python 3.10 or newer
- About 5 GB of free disk space (the model is about 2.2 GB)
- At least 8 GB of RAM recommended
- Internet connection for the first run, to download the model
- Optional: an NVIDIA GPU with at least 4 GB of VRAM

## Installation

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it:

   ```bash
   pip install uv
   ```

2. Clone the repository:

   ```bash
   git clone https://github.com/YOUR-USERNAME/tinyllama-chatbot.git
   cd tinyllama-chatbot
   ```

3. Install the dependencies:

   ```bash
   uv sync
   ```

## Usage

Start the app:

```bash
uv run streamlit run app.py
```

Then open <http://localhost:8501> in your browser if it doesn't open automatically.

The first launch downloads the model from Hugging Face (about 2.2 GB), so it may take a few minutes. Later launches start much faster because the model is cached on your machine.

> Always start the app with `streamlit run`. Running `python app.py` directly will not open the interface.

## Project structure

```
.
├── app.py            # Streamlit app: model loading, chat logic and styling
├── pyproject.toml    # Project dependencies
├── uv.lock           # Locked dependency versions
├── README.md
└── .gitignore
```

## How it works

1. `app.py` loads TinyLlama through a Hugging Face `pipeline`, wrapped by LangChain's `HuggingFacePipeline` and `ChatHuggingFace`.
2. `st.cache_resource` keeps the model in memory so it isn't reloaded after every message.
3. Each message you send is passed to the model, and only the newly generated text is shown (`return_full_text=False`).
4. Messages are stored in `st.session_state` so the conversation stays visible on screen.

## Configuration

Generation settings are in `load_model()` inside `app.py`:

| Setting | Default | What it does |
| --- | --- | --- |
| `max_new_tokens` | 400 | Maximum length of each reply |
| `temperature` | 0.7 | Higher is more creative, lower is more predictable |
| `do_sample` | `True` | Needed for `temperature` to take effect |
| `return_full_text` | `False` | Returns only the reply, not your prompt |

### Using a GPU

Install the CUDA build of PyTorch (see [pytorch.org](https://pytorch.org/get-started/locally/) for the right command for your system), then add `device=0` to `HuggingFacePipeline.from_model_id(...)`. Check that PyTorch sees your GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Troubleshooting

**`PyTorch was not found` or `requires PyTorch >= 2.6`**
PyTorch is missing from the environment you are running in. Run `uv add torch` and start the app with `uv run streamlit run app.py`.

**`missing ScriptRunContext` warnings and no page in the browser**
The app was started with `python app.py`. Use `uv run streamlit run app.py` instead.

**The reply shows `<|user|>` and `<|assistant|>` tags**
Make sure `return_full_text` is set to `False` in `pipeline_kwargs`.

**Replies are slow**
TinyLlama is running on CPU. This is normal on laptops. Lower `max_new_tokens` or use a GPU.

**Symlink warning on Windows**
Harmless. Hide it by setting the environment variable `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.

## Limitations

- TinyLlama is a very small model. It can give wrong or nonsensical answers, so don't rely on it for facts, medical, legal or financial advice.
- The bot does not remember earlier messages. Each reply is based only on your latest message.

## Acknowledgements

- [TinyLlama](https://github.com/jzhang38/TinyLlama) by the TinyLlama team
- [Streamlit](https://streamlit.io), [LangChain](https://www.langchain.com) and [Hugging Face](https://huggingface.co)

## License

This project is released under the MIT License. Add a `LICENSE` file to the repository to make it official.

## Author

Daksh Manav
