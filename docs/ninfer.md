# Run NInfer

Use the existing Docker container named `ninfer` to serve Qwen4-35B-A3B with
text/image input and tool support. The container name is independent of the
client: Pi, RikkaHub, and other OpenAI-compatible clients use the same service.

This guide operates an already provisioned container. The installers in this
repository still install the separate llama.cpp profiles; they do not create
NInfer. `docker start` reuses the container's saved arguments and mounts, so you
don't need to run `ninfer serve` separately on the host.

## Start, monitor, and stop

Before starting NInfer:

- Stop any other large model server on the GPU. The `qwen36`, `qwen36-multi`, and
  `qwen38` systemd units only coordinate with each other; they do not stop this
  Docker container. Likewise, stop NInfer before starting a llama.cpp profile.

### Start

Start the retained container:

```sh
docker start ninfer
```

### Start automatically

Keep the container's restart policy at `no`. Instead, use a user systemd service
that waits until Docker responds, then runs `docker start ninfer`. Give the
service no stop command, so logging out does not stop the model.

A user service starts when you log in. To start it at boot without logging in,
enable lingering once:

```sh
sudo loginctl enable-linger "$USER"
```

The container publishes port 13838 on every host IPv4 address, so a changed LAN
or Tailscale address doesn't stop it from starting. LAN clients still connect to
the current LAN address; reserve it on the router to keep their base URL stable.

### Monitor

Follow its logs:

```sh
docker logs -f ninfer
```

Press Ctrl+C to leave the log viewer. This does not stop the server.

### Stop

When you want to stop serving, stop the container. This interrupts active requests:

```sh
docker stop ninfer
```

## Connect and check readiness

1. Inspect the container state and its published addresses:

   ```sh
   docker inspect ninfer --format '{{.State.Status}}'
   docker port ninfer 8080/tcp
   ```

2. On the host, use `127.0.0.1` as `SERVER_HOST` in the following commands.
   From another device, use the host's LAN address or its Tailscale DNS name.
   After startup, check the service and model metadata:

   ```sh
   curl -fsS "http://SERVER_HOST:13838/health"
   curl -fsS "http://SERVER_HOST:13838/v1/models"
   ```

3. Configure your OpenAI Chat Completions client with base URL
   `http://SERVER_HOST:13838/v1` and the model ID in the profile below.

The deployment publishes port 13838 on all host IPv4 addresses (`0.0.0.0`), but
not on IPv6. Besides LAN and Tailscale clients, local virtual machines, other
containers, and any network the host joins later can reach it. Docker-published
ports bypass host firewall rules such as ufw. When you recreate the container,
keep the explicit `0.0.0.0` host IP in `-p 0.0.0.0:13838:8080`: without it,
Docker also publishes the port on IPv6, and the host has global IPv6 addresses.

The service does not validate API keys; a client that requires a value can use
the nonsecret placeholder `local`. Any device that can reach the port can invoke
the model. Tailscale encrypts traffic on its route; ordinary LAN HTTP does not.
Do not expose this unauthenticated service publicly.

### Ready state

The service is ready when the container is `running`, `/health` returns HTTP 200
with status `ok`, and `/v1/models` matches the profile's model ID, context limit,
and vision capability. A running container alone does not prove the model has
finished loading.

## Saved RTX 4090 profile

The validated profile uses these settings:

| Setting | Value |
| --- | --- |
| Model | Qwen4-35B-A3B GSQ-RCO IQ3_S, NInfer v3 artifact (`WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-v3`) |
| n-gram table | BF16 table (`WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3`), read from its file |
| Image | `ghcr.io/iamwavecut/ninfer-all:cuda13.4-b6d5ef5d8b90` |
| Model ID | `qwen4-35b-a3b` |
| Per-request context | `229376` tokens (224K) |
| KV capacity | `458752` tokens: two full 224K windows, allocated at startup |
| Active generation requests | `2`; further requests wait |
| Vision | `--vision --vision-residency overlay` |
| Default reasoning effort | `medium`, which the Qwen4 template renders as `high`; overridable per request |
| Speculative decoding | DFlash2, `--draft-tokens 6 --draft-min-p 0.6` |
| KV format / Gated DeltaNet state | `rk4v4` / FP16 |
| Prefill | Concurrent prefill, 512-token chunks |
| Host cache | `2048` MiB |

The Qwen4 template accepts the reasoning efforts `xhigh`, `high`, `low`, and `off`.
The server maps `minimal` to `low`, `medium` to `high`, `max` to `xhigh`, and
`none` to `off`.

Qwen4 uses NInfer's checkpoint catalog, not the hybrid prefix cache, so
`--use-alt-prefix-caching` and `--kv-capacity auto` don't apply. The engine
allocates the KV for both 224K windows when it starts, and GPU memory stays flat
under load. About 1.4 GiB remains free with a light desktop, compared with about
2.0 GiB in the previous Qwen3.8 profile.

Input, image tokens, reasoning, and generated text share the context window.
224K is not an additional output allowance. The server has no fixed 16K output
cap; clients can impose their own limits. The configured Pi client reserves
4096 tokens beyond its estimated input when calculating the output allowance.

### Concurrent requests

Pi sets its output allowance to the remaining window, so each Pi request needs a
full 224K window regardless of prompt length. The server holds a full window for
each of its two generation slots, so two Pi requests generate concurrently. A
third request waits for a free slot.

The retained container is the source of truth for its image and launch arguments:

```sh
docker inspect ninfer --format '{{.Config.Image}}'
docker inspect ninfer --format '{{json .Config.Cmd}}'
```

## Validation scope

On 2026-12-08, the same settings passed these checks on a test port before they
became the production profile:

- **Two full windows:** two concurrent requests of about 212K input tokens each,
  with Pi-style full-window output allowances, found 4 of 4 planted facts each and
  decoded together. Each wrote about 10,000 tokens.
- **Vision:** two image questions were answered correctly, one of them while a
  212K request was prefilling.
- **Continuation:** a follow-up to a 212K conversation reused 212,049 cached
  tokens and returned its first token in 0.08 seconds.
- **Pi agent tasks:** 22 of 24 small coding and data tasks passed at `xhigh`,
  compared with 21 of 24 for the Qwen3.8 profile on the same tasks.
- **Memory:** the minimum sampled free GPU memory was **1411 MiB**.

Measured speeds, in tokens per second:

| Measurement | Qwen4 profile | Previous Qwen3.8 profile |
| --- | ---: | ---: |
| Decode, one request (prose / code / math with thinking) | 265 / 452 / 590 | 117 / 183 / 155 |
| Decode, two requests combined (prose / code / math) | 376 / 567 / 708 | 192 / 296 / 260 |
| Decode after a 64K prompt | 414 | 163 |
| Prefill, 64K prompt | 6,529 | 2,751 |
| Prefill, 212K prompt | about 6,100 | about 2,100 (221K, 2026-10-23) |

The high-load checks ran for about 20 minutes per configuration without errors
or restarts. They do not establish multi-hour reliability, video, or arbitrary
image resolutions. No permanent guard enforces the 1 GiB desktop reserve, so
GPU-heavy desktop applications can fail to allocate memory. Changes to context,
concurrency, speculative decoding, or vision residency need a new fit check.

## Return to the Qwen3.8 profile

The previous profile serves Qwen3.8-27B GSQ-RCO IQ3_S as `qwen3.8-27b` with a
fixed 474,560-token KV pool and MTP. Its container is kept, stopped. When you
replace a profile, rename the old container instead of removing it. To switch
back, replace `PREVIOUS_CONTAINER` with the retained container's name:

```sh
docker stop ninfer
docker rename ninfer ninfer-qwen4
docker rename PREVIOUS_CONTAINER ninfer
docker start ninfer
```

Clients must then use the model ID `qwen3.8-27b` again.

See the [upstream serving documentation for the deployed source revision](https://github.com/iamwavecut/ninfer-all/blob/8d8aa48411f618d92806bca6641bc1429ca80089/docs/serving.md)
for argument semantics.
