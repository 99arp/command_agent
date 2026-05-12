# Python chat client

Request settings live in [config.yaml](/home/pj/Desktop/command_agent/config.yaml:1) and are
validated by the `pydantic` models in
[config.py](/home/pj/Desktop/command_agent/config.py:1).

Run:

```bash
python main.py "Say hello"
```

Run with a specific model profile:

```bash
python main.py "Say hello" qwen3_14b_precise
```

The config is split into:

- `api`: shared endpoint and token
- `default_model`: the model profile used when no alias is passed
- `models`: named model-specific request profiles

Each entry under `models` can define its own:

- `model`
- `max_tokens`
- `temperature`
- `top_p`

Any extra fields added to a model profile are passed through into the request payload.
