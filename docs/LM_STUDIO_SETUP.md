# LM Studio setup

Start LM Studio and open the Developer area.

Start the local server.

Default endpoint:

```text
http://127.0.0.1:1234/v1/chat/completions
```

Recommended model:

```text
https://huggingface.co/HauhauCS/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive
```

NVIDIA RTX 5090 class GPU recommended for the recommended model. If your GPU is smaller, choose a different vision model or a smaller/more heavily quantized GGUF vision model.

Recommended settings:

```text
Context length: 8192 or 16384
Node max_tokens: 4096
Temperature: 0.3
```

If the generated prompt is incomplete or not cleanly written for FLUX, increase both the node `max_tokens` and the LM Studio context length.
