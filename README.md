# Joi

An end-to-end, speech-to-speech voice assistant running entirely on Apple Silicon.

## Demo

[![Joi Demo](https://img.youtube.com/vi/k3ugs4qSwPM/maxresdefault.jpg)](https://youtu.be/k3ugs4qSwPM)

## Installation

```bash
pip install git+https://github.com/hellopahe/mlx-vlm.git@main
git clone https://github.com/hellopahe/joi.git
cd joi
```

## Usage

```bash
python client.py
```

Or specify a local checkpoint:

```bash
python client.py --model /path/to/checkpoint
```

When you see the following output:

```
[CLIENT] WebUI started at http://127.0.0.1:5001
[CLIENT] Started. Listening...
```

Keep quiet and open http://localhost:5001 to start conversation.
